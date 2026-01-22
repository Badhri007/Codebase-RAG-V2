"""Dependency graph with traversal."""
import json
from pathlib import Path
from collections import deque
from typing import List, Dict, Set, Optional
import networkx as nx
from config import GRAPH_DIR
from chunk import Chunk


class DependencyGraph:
    """
    Code dependency graph for traversal-based retrieval.
    Stores chunks and their call relationships.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self.chunks: Dict[str, Chunk] = {}
        self.name_index: Dict[str, List[str]] = {}  # name -> [chunk_ids]
        self.file_index: Dict[str, List[str]] = {}  # file -> [chunk_ids]

    def build(self, chunks: List[Chunk]):
        """Build graph from chunks."""
        self.graph.clear()
        self.chunks.clear()
        self.name_index.clear()
        self.file_index.clear()

        # Index all chunks
        for c in chunks:
            self.chunks[c.id] = c
            self.graph.add_node(c.id)

            # Name index
            self.name_index.setdefault(c.name, []).append(c.id)

            # File index
            self.file_index.setdefault(c.file, []).append(c.id)

        # Build edges from calls
        for c in chunks:
            for call_name in c.calls:
                target = self._resolve_call(c, call_name)
                if target and target != c.id:
                    self.graph.add_edge(c.id, target, type='calls')

            # Parent-child edges
            if c.parent and c.parent in self.chunks:
                self.graph.add_edge(c.parent, c.id, type='contains')

        print(f"  Graph: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")

    def _resolve_call(self, caller: Chunk, call_name: str) -> Optional[str]:
        """Resolve function call to chunk ID."""
        candidates = self.name_index.get(call_name, [])

        if not candidates:
            return None

        if len(candidates) == 1:
            return candidates[0]

        # Prefer same file
        same_file = [c for c in candidates if self.chunks[c].file == caller.file]
        if same_file:
            return same_file[0]

        # Prefer same parent (sibling methods)
        if caller.parent:
            siblings = [c for c in candidates if self.chunks[c].parent == caller.parent]
            if siblings:
                return siblings[0]

        return candidates[0]

    def traverse(self, seed_ids: List[str], max_chunks: int = 50,
                 max_tokens: int = 8000, bidirectional: bool = True) -> List[Chunk]:
        """
        BFS traversal from seeds, collecting related chunks.

        Args:
            seed_ids: Starting chunk IDs
            max_chunks: Maximum chunks to collect
            max_tokens: Token budget
            bidirectional: Also traverse callers (what calls this?)

        Returns:
            List of chunks in traversal order
        """
        visited = set()
        result = []
        tokens = 0

        # Queue: (chunk_id, depth)
        queue = deque()

        # Add seeds
        for sid in seed_ids:
            if sid in self.chunks:
                queue.append((sid, 0))
                visited.add(sid)

        while queue:
            cid, depth = queue.popleft()
            chunk = self.chunks.get(cid)

            if not chunk:
                continue

            # Token budget
            chunk_tokens = len(chunk.code) // 4
            if tokens + chunk_tokens > max_tokens:
                continue

            # Chunk limit
            if len(result) >= max_chunks:
                break

            result.append(chunk)
            tokens += chunk_tokens

            # Forward: what does this call?
            for callee in self.graph.successors(cid):
                edge_data = self.graph.get_edge_data(cid, callee)
                if edge_data and edge_data.get('type') == 'calls':
                    if callee not in visited:
                        visited.add(callee)
                        queue.append((callee, depth + 1))

            # Backward: what calls this? (limited depth)
            if bidirectional and depth < 2:
                for caller in self.graph.predecessors(cid):
                    edge_data = self.graph.get_edge_data(caller, cid)
                    if edge_data and edge_data.get('type') == 'calls':
                        if caller not in visited:
                            visited.add(caller)
                            queue.append((caller, depth + 1))

            # Get parent class/struct for methods
            if chunk.parent and chunk.parent not in visited:
                visited.add(chunk.parent)
                queue.append((chunk.parent, depth))

        return result

    def get_related(self, chunk_id: str) -> List[Chunk]:
        """Get directly related chunks (parent, siblings, callees)."""
        related = []
        chunk = self.chunks.get(chunk_id)

        if not chunk:
            return []

        # Parent
        if chunk.parent and chunk.parent in self.chunks:
            related.append(self.chunks[chunk.parent])

        # Siblings (other methods in same class)
        if chunk.parent:
            for nid in self.graph.successors(chunk.parent):
                if nid != chunk_id and nid in self.chunks:
                    edge = self.graph.get_edge_data(chunk.parent, nid)
                    if edge and edge.get('type') == 'contains':
                        related.append(self.chunks[nid])

        # Direct callees
        for callee in self.graph.successors(chunk_id):
            if callee in self.chunks:
                related.append(self.chunks[callee])

        return related

    def save(self, repo_name: str):
        """Save graph to disk."""
        data = {
            'chunks': {cid: c.to_dict() for cid, c in self.chunks.items()},
            'edges': [(u, v, d) for u, v, d in self.graph.edges(data=True)]
        }

        path = Path(GRAPH_DIR) / f"{repo_name}.json"
        path.write_text(json.dumps(data, indent=2))

    def load(self, repo_name: str) -> bool:
        """Load graph from disk."""
        path = Path(GRAPH_DIR) / f"{repo_name}.json"

        if not path.exists():
            return False

        try:
            data = json.loads(path.read_text())

            self.graph.clear()
            self.chunks.clear()
            self.name_index.clear()
            self.file_index.clear()

            for cid, cdata in data['chunks'].items():
                chunk = Chunk.from_dict(cdata)
                self.chunks[cid] = chunk
                self.graph.add_node(cid)
                self.name_index.setdefault(chunk.name, []).append(cid)
                self.file_index.setdefault(chunk.file, []).append(cid)

            for u, v, d in data['edges']:
                self.graph.add_edge(u, v, **d)

            return True

        except Exception as e:
            print(f"  Error loading graph: {e}")
            return False

    def delete(self, repo_name: str):
        """Delete saved graph."""
        path = Path(GRAPH_DIR) / f"{repo_name}.json"
        if path.exists():
            path.unlink()
