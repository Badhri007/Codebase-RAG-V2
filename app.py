"""Streamlit UI for Codebase RAG."""
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Codebase RAG", page_icon="🔍", layout="wide")

st.markdown("""
<style>
    h1 { text-align: center; color: #4F46E5; }
    .stChatMessage { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


def render_mermaid(code: str, height: int = 500):
    """Render Mermaid diagram."""
    html = f"""
    <html><head>
    <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
    </head><body style="background:#f8fafc;padding:20px;">
    <pre class="mermaid">{code}</pre>
    <script>mermaid.initialize({{startOnLoad:true,theme:'default'}});</script>
    </body></html>
    """
    components.html(html, height=height, scrolling=True)


LLM_OPTIONS = {
    "Claude Sonnet 4": ("claude", "claude-sonnet-4-20250514"),
    "GPT-4o": ("openai", "gpt-4o"),
    "GPT-4o Mini": ("openai", "gpt-4o-mini"),
    "Gemini Flash": ("gemini", "gemini-2.0-flash-exp"),
    "DeepSeek V3": ("deepseek", "deepseek-chat"),
}

# Session state
for key, default in [('rag', None), ('messages', []), ('llm', "Claude Sonnet 4")]:
    if key not in st.session_state:
        st.session_state[key] = default


def init_rag(provider, model):
    try:
        from rag import RAGPipeline
        st.session_state.rag = RAGPipeline(provider, model)
        return True
    except Exception as e:
        st.error(f"Init error: {e}")
        return False


# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")

    # LLM selection
    llm_choice = st.selectbox("LLM Provider", list(LLM_OPTIONS.keys()),
                               index=list(LLM_OPTIONS.keys()).index(st.session_state.llm))
    provider, model = LLM_OPTIONS[llm_choice]

    # Initialize
    if st.session_state.rag is None:
        with st.spinner("Loading..."):
            init_rag(provider, model)

    # Switch LLM
    if llm_choice != st.session_state.llm:
        if st.button("🔄 Switch LLM"):
            if st.session_state.rag:
                st.session_state.rag.switch_llm(provider, model)
                st.session_state.llm = llm_choice
                st.rerun()

    st.divider()

    # Repositories
    st.subheader("📚 Repositories")

    if st.session_state.rag:
        repos = st.session_state.rag.list_repos()

        if repos:
            for repo in repos:
                col1, col2 = st.columns([4, 1])
                with col1:
                    current = st.session_state.rag.current_repo == repo
                    label = f"{'✓ ' if current else ''}{repo[:25]}"
                    if st.button(label, key=f"l_{repo}", disabled=current, use_container_width=True):
                        st.session_state.rag.load(repo)
                        st.session_state.messages = []
                        st.rerun()
                with col2:
                    if st.button("🗑️", key=f"d_{repo}"):
                        st.session_state.rag.delete_repo(repo)
                        st.rerun()
        else:
            st.info("No repos indexed")

        # Stats
        if st.session_state.rag.current_repo:
            st.divider()
            stats = st.session_state.rag.get_stats()
            st.caption(f"**Repo:** {stats.get('repo', 'N/A')}")
            st.caption(f"**Chunks:** {stats.get('chunks', 0)}")
            st.caption(f"**Graph:** {stats.get('graph_nodes', 0)} nodes, {stats.get('graph_edges', 0)} edges")

    # Advanced
    with st.expander("⚙️ Advanced"):
        use_multi_query = st.sidebar.checkbox("Multi-Query Retrieval", value=True)
        n_chunks = st.slider("Chunks to retrieve", 5, 30, 15)
        diagram_height = st.slider("Diagram height", 300, 800, 500)


# Main content
st.title("🔍 Codebase RAG")

# Index section
col1, col2, col3 = st.columns([4, 1, 1])
with col1:
    url = st.text_input("GitHub URL", placeholder="https://github.com/owner/repo", label_visibility="collapsed")
with col2:
    index_btn = st.button("🚀 Index", type="primary")
with col3:
    force = st.checkbox("Force")

if index_btn and url and st.session_state.rag:
    with st.spinner("Indexing... (this may take a few minutes)"):
        try:
            st.session_state.rag.index(url, force)
            st.session_state.messages = []
            st.success("✅ Indexed!")
            st.rerun()
        except Exception as e:
            st.error(str(e))

st.divider()

# Chat
if not st.session_state.rag:
    st.warning("⚠️ Initializing...")
elif not st.session_state.rag.current_repo:
    st.info("👆 Index or select a repository to start asking questions")
else:
    # Display messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("diagram"):
                with st.expander("📊 Diagram", expanded=True):
                    render_mermaid(msg["diagram"], diagram_height)

    # Input
    if prompt := st.chat_input("Ask about the code..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                try:
                    result = st.session_state.rag.retrieve(prompt, n_chunks, use_multi_query=use_multi_query)
                    st.markdown(result['answer'])

                    if result.get('diagram'):
                        with st.expander("📊 Diagram", expanded=True):
                            render_mermaid(result['diagram'], diagram_height)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result['answer'],
                        "diagram": result.get('diagram')
                    })
                except Exception as e:
                    st.error(str(e))

    # Clear
    if st.session_state.messages:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.session_state.rag.clear_history()
            st.rerun()
