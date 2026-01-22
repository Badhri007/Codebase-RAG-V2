"""Single Chunk dataclass - the core data structure."""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class Chunk:
    """
    A code chunk - used everywhere: parsing, graph, retrieval, LLM context.
    Contains all context needed for understanding and retrieval.
    """
    # Identity
    id: str                          # unique: file::type::name or file::line
    name: str                        # function/class/method name
    type: str                        # function, method, class, interface, struct, block

    # Location
    file: str                        # relative file path
    start: int                       # start line (1-indexed)
    end: int                         # end line (1-indexed)
    language: str                    # python, javascript, java, go, etc.

    # Code
    code: str                        # actual source code

    # Relationships (for graph building)
    calls: List[str] = field(default_factory=list)      # function/method names called
    imports: List[str] = field(default_factory=list)    # imported modules/packages
    parent: Optional[str] = None                         # parent class/struct id

    # Context (for better retrieval)
    docstring: Optional[str] = None                      # docstring/javadoc/jsdoc
    signature: Optional[str] = None                      # function signature
    decorators: List[str] = field(default_factory=list) # @decorator, annotations
    params: List[Dict[str, str]] = field(default_factory=list)  # [{name, type}]
    returns: Optional[str] = None                        # return type

    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id, 'name': self.name, 'type': self.type,
            'file': self.file, 'start': self.start, 'end': self.end,
            'language': self.language, 'code': self.code,
            'calls': self.calls, 'imports': self.imports, 'parent': self.parent,
            'docstring': self.docstring, 'signature': self.signature,
            'decorators': self.decorators, 'params': self.params, 'returns': self.returns
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Chunk':
        return cls(**d)

    def context_string(self) -> str:
        """Rich context for embedding - improves retrieval quality."""
        parts = [f"{self.type}: {self.name}", f"File: {self.file}"]

        if self.signature:
            parts.append(f"Signature: {self.signature}")
        if self.docstring:
            doc = self.docstring[:300] + "..." if len(self.docstring) > 300 else self.docstring
            parts.append(f"Description: {doc}")
        if self.decorators:
            parts.append(f"Decorators: {', '.join(self.decorators)}")
        if self.params:
            params_str = ', '.join(f"{p['name']}: {p.get('type', 'any')}" for p in self.params)
            parts.append(f"Parameters: {params_str}")
        if self.returns:
            parts.append(f"Returns: {self.returns}")
        if self.calls:
            parts.append(f"Calls: {', '.join(self.calls[:10])}")
        if self.parent:
            parts.append(f"In: {self.parent.split('::')[-1]}")

        return '\n'.join(parts)

    def embedding_text(self) -> str:
        """Full text for embedding."""
        return f"{self.context_string()}\n\n{self.code}"

    def llm_context(self) -> str:
        """Format for LLM context window."""
        header = f"File: {self.file} (lines {self.start}-{self.end}) [{self.language}]"
        if self.signature:
            header += f"\n{self.type}: {self.signature}"
        if self.docstring:
            header += f"\nDoc: {self.docstring[:200]}"
        return f"{header}\n```{self.language}\n{self.code}\n```"
