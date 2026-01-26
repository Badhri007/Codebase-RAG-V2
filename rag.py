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
from bm25 import BM25Retriever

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
        self.bm25 = BM25Retriever()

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
        relative_paths_for_all_files = self.git.get_files(repo_path)
        print(f"  Found {len(relative_paths_for_all_files)} files")

        # Parse all files
        print("\n🔍 Parsing with AST...")
        all_chunks: List[Chunk] = []

        for f in relative_paths_for_all_files:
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
        print("\n💾 Indexing embeddings in vector db...")
        self.db.index(repo_name, all_chunks)

        self.bm25.index(all_chunks)
        self.bm25.save(repo_name)
        print("Indexing using BM25 as well for keyword based search..")

        self.current_repo = repo_name
        print(f"\n✅ Done! {len(all_chunks)} chunks indexed")

    def load(self, repo_name: str) -> bool:
        """Load a previously indexed repository."""
        if not self.db.has_repo(repo_name):
            print(f"Repository not found: {repo_name}")
            return False

        self.current_repo = repo_name
        self.graph.load(repo_name)
        self.bm25.load(repo_name)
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
        search_results = self.hybrid_search(self.current_repo, question, k=n_chunks)

        if not search_results:
            return {'answer': "No relevant code found for your question.", 'diagram': None}

        print(f"{len(search_results)} chunks retreived..")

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
        self.bm25.delete(name)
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

    def hybrid_search(self, repo_name: str, query: str,
                  k: int = 15, alpha: float = 0.5):
      """
      Combine vector and BM25 search results.

      Args:
          alpha: Weight for vector search (0-1). BM25 weight = 1-alpha
      """
      # Get vector search results
      vector_results = self.db.search(repo_name, query, n=k*2)

      # Get BM25 scores
      bm25_scores = self.bm25.get_scores_only(query, k=k*2)

      # Normalize scores to [0, 1]
      def normalize_scores(scores_dict):
          if not scores_dict:
              return {}
          max_score = max(scores_dict.values())
          if max_score == 0:
              return scores_dict
          return {k: v/max_score for k, v in scores_dict.items()}

      vector_scores = {r['id']: r['score'] for r in vector_results}
      vector_scores = normalize_scores(vector_scores)
      bm25_scores = normalize_scores(bm25_scores)

      # Combine scores
      all_ids = set(vector_scores.keys()) | set(bm25_scores.keys())
      combined = {}

      for chunk_id in all_ids:
          v_score = vector_scores.get(chunk_id, 0)
          b_score = bm25_scores.get(chunk_id, 0)
          combined[chunk_id] = alpha * v_score + (1 - alpha) * b_score

      # Sort and return top-k
      ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]

      # Get full chunk info from vector_results
      chunk_map = {r['id']: r for r in vector_results}

      results = []
      for chunk_id, score in ranked:
          if chunk_id in chunk_map:
              result = chunk_map[chunk_id].copy()
              result['score'] = score
              result['vector_score'] = vector_scores.get(chunk_id, 0)
              result['bm25_score'] = bm25_scores.get(chunk_id, 0)
              results.append(result)

      return results

    def retrieve_multi_query(self, query: str, k: int = 15) -> List[Dict]:
      """Retrieve using multiple query variations."""

      # Generate queries
      queries = self.llm.expand_query(query)
      print(f"Queries: {queries}")

      # Search with each query
      all_chunks = {}

      for q in queries:
          # Vector search
          vector_results = self.db.search(self.current_repo, q, n=k*2)
          for r in vector_results:
              chunk_id = r['id']
              if chunk_id not in all_chunks:
                  all_chunks[chunk_id] = {'chunk': r, 'scores': []}
              all_chunks[chunk_id]['scores'].append(r['score'])

          # BM25 search
          bm25_results = self.bm25.search(q, k=k*2)
          for r in bm25_results:
              chunk_id = r['id']
              if chunk_id not in all_chunks:
                  all_chunks[chunk_id] = {'chunk': r, 'scores': []}
              all_chunks[chunk_id]['scores'].append(r['score'])

      # Average scores and sort
      for data in all_chunks.values():
          data['final_score'] = sum(data['scores']) / len(data['scores'])

      ranked = sorted(all_chunks.values(), key=lambda x: x['final_score'], reverse=True)

      return [item['chunk'] for item in ranked[:k]]

    def retrieve(self, query: str, k: int = 15, use_multi_query: bool = True):
      """Main retrieve - choose simple or multi-query."""

      if use_multi_query:
          return self.retrieve_multi_query(query, k)
      else:
          # Your existing simple retrieval code
          return self.ask(query, k)
