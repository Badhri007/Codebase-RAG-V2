"""Main RAG pipeline."""
import re
from pathlib import Path
from typing import List, Dict, Optional
from dotenv import load_dotenv

from config import REPOS_DIR, MAX_CONTEXT_TOKENS, DIAGRAM_KEYWORDS
from core import GitManager, read_file, get_language
from chunk import Chunk
from parsers import parse_file
from graph import DependencyGraph
from vectordb import VectorDB
from llm import get_llm, LLMProvider

load_dotenv()


class RAGPipeline:
    """
    Complete RAG pipeline for code Q&A.

    Flow:
    1. Index: Clone → Parse (AST) → Build graph → Embed → Store
    2. Query: Search → Graph traverse → Build context → LLM → Response
    """

    def __init__(self, llm_provider: str = "claude", llm_model: str = None):
        print(f"Initializing RAG with {llm_provider}...")

        self.git = GitManager()
        self.db = VectorDB()
        self.graph = DependencyGraph()
        self.llm = get_llm(llm_provider, llm_model)
        self.llm_name = llm_provider

        self.current_repo: Optional[str] = None
        self.history: List[Dict] = []

        print(f"✓ Ready ({self.llm.name})")

    def index(self, repo_url: str, force: bool = False):
        """Index a GitHub repository."""
        repo_name = self.git.extract_repo_name(repo_url)
        print(f"\n{'='*50}")
        print(f"Indexing: {repo_name}")
        print(f"{'='*50}")

        # Check if already indexed
        if not force and self.db.has_repo(repo_name):
            stats = self.db.get_stats(repo_name)
            print(f"✓ Already indexed ({stats['chunks']} chunks)")
            print("  Use force=True to re-index")
            self.current_repo = repo_name
            self.graph.load(repo_name)
            return

        # Clone/pull
        print("\n📥 Cloning repository...")
        repo_path = self.git.clone_or_pull(repo_url, REPOS_DIR, force)

        # Get files
        print("\n📂 Scanning files...")
        files = self.git.get_files(repo_path)
        print(f"  Found {len(files)} files")

        # Parse all files
        print("\n🔍 Parsing with AST...")
        all_chunks: List[Chunk] = []

        for f in files:
            content = read_file(str(Path(repo_path) / f))
            if not content:
                continue

            language = get_language(f)
            chunks = parse_file(content, f, language)
            all_chunks.extend(chunks)

        print(f"  Parsed {len(all_chunks)} chunks")

        if not all_chunks:
            print("⚠️ No chunks found!")
            return

        # Build dependency graph
        print("\n🕸️ Building dependency graph...")
        self.graph.build(all_chunks)
        self.graph.save(repo_name)

        # Index in vector DB
        print("\n💾 Indexing embeddings...")
        self.db.index(repo_name, all_chunks)

        self.current_repo = repo_name
        print(f"\n✅ Done! {len(all_chunks)} chunks indexed")

    def load(self, repo_name: str) -> bool:
        """Load a previously indexed repository."""
        if not self.db.has_repo(repo_name):
            print(f"Repository not found: {repo_name}")
            return False

        self.current_repo = repo_name
        self.graph.load(repo_name)
        print(f"✓ Loaded: {repo_name}")
        return True

    def ask(self, question: str, n_chunks: int = 15) -> Dict:
        """
        Answer a question about the codebase.

        Args:
            question: User question
            n_chunks: Number of chunks to retrieve

        Returns:
            Dict with 'answer' and optional 'diagram'
        """
        if not self.current_repo:
            raise ValueError("No repository loaded. Call index() or load() first.")

        # 1. Vector search for seed chunks
        search_results = self.db.search(self.current_repo, question, n=n_chunks)

        if not search_results:
            return {'answer': "No relevant code found for your question.", 'diagram': None}

        # 2. Map search results to graph and traverse
        seed_ids = [r['id'] for r in search_results if r['id'] in self.graph.chunks]

        if seed_ids and self.graph.chunks:
            # Graph traversal for related chunks
            traversed = self.graph.traverse(
                seed_ids[:5],  # Top 5 seeds
                max_chunks=n_chunks,
                max_tokens=MAX_CONTEXT_TOKENS // 2
            )

            # Merge: traversed chunks + remaining search results
            seen_ids = {c.id for c in traversed}
            chunks = traversed

            # Add search results not in traversal
            for r in search_results:
                if r['id'] not in seen_ids and r['id'] in self.graph.chunks:
                    chunks.append(self.graph.chunks[r['id']])
                    if len(chunks) >= n_chunks:
                        break
        else:
            # Fallback: use search results directly
            chunks = []
            for r in search_results:
                if r['id'] in self.graph.chunks:
                    chunks.append(self.graph.chunks[r['id']])

        # 3. Build context
        context = self._build_context(chunks)

        # 4. Create prompt
        needs_diagram = any(re.search(p, question.lower()) for p in DIAGRAM_KEYWORDS)
        prompt = self._build_prompt(context, question, needs_diagram)

        # 5. Query LLM
        messages = self.history[-6:] + [{"role": "user", "content": prompt}]
        answer = self.llm.chat(messages)

        # 6. Update history (with short version)
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer[:500] + "..." if len(answer) > 500 else answer})
        if len(self.history) > 10:
            self.history = self.history[-10:]

        # 7. Extract diagram
        return self._parse_response(answer)

    def _build_context(self, chunks: List[Chunk]) -> str:
        """Build context string from chunks."""
        parts = []
        tokens = 0

        for c in chunks:
            chunk_context = c.llm_context()
            chunk_tokens = len(chunk_context) // 4

            if tokens + chunk_tokens > MAX_CONTEXT_TOKENS:
                break

            parts.append(chunk_context)
            tokens += chunk_tokens

        return "\n\n".join(parts)

    def _build_prompt(self, context: str, question: str, needs_diagram: bool) -> str:
        """Build prompt for LLM."""
        diagram_instruction = ""
        if needs_diagram:
            diagram_instruction = """

**Create a Mermaid diagram** to visualize the answer:
- Use appropriate type: flowchart TD, sequenceDiagram, classDiagram
- Put in ```mermaid code block
- Include clear, descriptive labels
- Show key relationships and flow"""

        return f"""Based on this code from the repository, answer the question.

## Code Context
{context}

## Question
{question}

## Instructions
- Answer based on the provided code
- Reference specific files and line numbers
- Explain the approach/flow clearly
- If information is missing, say so{diagram_instruction}"""

    def _parse_response(self, answer: str) -> Dict:
        """Extract diagram from response."""
        pattern = r'```mermaid\n(.*?)```'
        matches = re.findall(pattern, answer, re.DOTALL)

        if matches:
            diagram = matches[0].strip()
            clean_answer = re.sub(pattern, '', answer, flags=re.DOTALL).strip()
            return {'answer': clean_answer, 'diagram': diagram}

        return {'answer': answer, 'diagram': None}

    def switch_llm(self, provider: str, model: str = None):
        """Switch to a different LLM provider."""
        self.llm = get_llm(provider, model)
        self.llm_name = provider
        print(f"✓ Switched to {self.llm.name}")

    def clear_history(self):
        """Clear conversation history."""
        self.history = []

    def list_repos(self) -> List[str]:
        """List indexed repositories."""
        return self.db.list_repos()

    def delete_repo(self, name: str):
        """Delete a repository."""
        self.db.delete_repo(name)
        self.graph.delete(name)
        if self.current_repo == name:
            self.current_repo = None

    def get_stats(self) -> Dict:
        """Get current stats."""
        stats = {'repo': self.current_repo, 'llm': self.llm.name}
        if self.current_repo:
            stats.update(self.db.get_stats(self.current_repo))
            stats['graph_nodes'] = self.graph.graph.number_of_nodes()
            stats['graph_edges'] = self.graph.graph.number_of_edges()
        return stats
