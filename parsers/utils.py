"""Shared utilities for all parsers."""

from typing import List, Dict, Optional, Set, Callable
from chunk import Chunk


class ParserUtils:
    """Shared utilities for parsing."""

    @staticmethod
    def make_id_generator() -> Callable[[str], str]:
        """Create a unique ID generator with closure."""
        seen_ids = set()

        def make_unique_id(base_id: str) -> str:
            if base_id not in seen_ids:
                seen_ids.add(base_id)
                return base_id
            counter = 1
            while f"{base_id}_{counter}" in seen_ids:
                counter += 1
            unique_id = f"{base_id}_{counter}"
            seen_ids.add(unique_id)
            return unique_id

        return make_unique_id

    @staticmethod
    def extract_comment_backward(lines: List[str], start_line: int,
                                single_prefix: str = '//',
                                multi_start: str = '/*',
                                multi_end: str = '*/') -> Optional[str]:
        """
        Extract documentation comment before a node.

        Works for:
        - Single-line: // comment
        - Multi-line: /* comment */
        - Python: # comment or '''docstring'''
        """
        comments = []

        for i in range(start_line - 1, max(0, start_line - 10), -1):
            line = lines[i].strip()

            # Single-line comment
            if line.startswith(single_prefix):
                comments.insert(0, line[len(single_prefix):].strip())

            # End of multi-line comment
            elif multi_end and line.endswith(multi_end):
                for j in range(i, max(0, i - 20), -1):
                    if multi_start in lines[j]:
                        block = '\n'.join(lines[j:i+1])
                        block = block.replace(multi_start, '').replace(multi_end, '').strip()
                        # Clean leading * from each line
                        block = '\n'.join(l.strip().lstrip('* ') for l in block.split('\n'))
                        return block.strip()
                break

            # Stop at non-comment code
            elif line and not line.startswith(single_prefix) and not line.startswith('*'):
                break

        return '\n'.join(comments) if comments else None

    @staticmethod
    def is_valid_name(name: str, skip_names: Set[str], min_length: int = 2) -> bool:
        """Check if name is a valid identifier."""
        if not name or name in skip_names:
            return False
        if len(name) < min_length:
            return False
        if not name[0].isalpha() and name[0] != '_':
            return False
        return True

    @staticmethod
    def split_lines(content: str) -> List[str]:
        """Split content into lines."""
        return content.split('\n')

    @staticmethod
    def get_code_range(lines: List[str], start: int, end: int) -> str:
        """Get code from line range."""
        return '\n'.join(lines[start:end + 1])


class TreeSitterBase:
    """Base class for tree-sitter parsers."""

    def __init__(self, content: str, file_path: str, language: str, skip_names: Set[str]):
        self.content = content
        self.file_path = file_path
        self.language = language
        self.skip_names = skip_names
        self.lines = ParserUtils.split_lines(content)
        self.chunks = []
        self.make_unique_id = ParserUtils.make_id_generator()

    def get_text(self, node) -> str:
        """Extract text from node."""
        return self.content[node.start_byte:node.end_byte]

    def get_code(self, start: int, end: int) -> str:
        """Get code from line range."""
        return ParserUtils.get_code_range(self.lines, start, end)

    def extract_comment(self, start_line: int, **kwargs) -> Optional[str]:
        """Extract comment before node."""
        return ParserUtils.extract_comment_backward(self.lines, start_line, **kwargs)

    def is_valid_name(self, name: str) -> bool:
        """Check if name is valid."""
        return ParserUtils.is_valid_name(name, self.skip_names)

    def extract_calls_generic(self, node, call_type: str,
                              func_field: str, prop_field: str = None) -> List[str]:
        """
        Generic call extraction for any language.

        Args:
            node: AST node to search
            call_type: Node type for calls (e.g., 'call_expression')
            func_field: Field name for function (e.g., 'function')
            prop_field: Field name for property in selector (e.g., 'field', 'property')
        """
        calls = set()

        def walk(n):
            if n.type == call_type:
                func = n.child_by_field_name(func_field)
                if func:
                    if func.type == 'identifier':
                        name = self.get_text(func)
                        if self.is_valid_name(name):
                            calls.add(name)
                    elif prop_field and func.type in ('selector_expression', 'member_expression', 'field_access'):
                        prop = func.child_by_field_name(prop_field)
                        if prop:
                            name = self.get_text(prop)
                            if self.is_valid_name(name):
                                calls.add(name)

            for child in n.children:
                walk(child)

        walk(node)
        return list(calls)

    def extract_params_generic(self, node, params_field: str = 'parameters') -> List[Dict[str, str]]:
        """Generic parameter extraction."""
        params = []
        params_node = node.child_by_field_name(params_field)

        if params_node:
            for child in params_node.children:
                param_info = self._extract_single_param(child)
                if param_info:
                    params.extend(param_info)

        return params

    def _extract_single_param(self, node) -> List[Dict[str, str]]:
        """Override in subclass for language-specific param extraction."""
        raise NotImplementedError

    def create_chunk(self, node, chunk_id: str, name: str, chunk_type: str,
                    parent_id: Optional[str] = None, **kwargs) -> Chunk:
        """Create a chunk with common fields."""
        return Chunk(
            id=chunk_id,
            name=name,
            type=chunk_type,
            file=self.file_path,
            start=node.start_point[0] + 1,
            end=node.end_point[0] + 1,
            language=self.language,
            code=self.get_code(node.start_point[0], node.end_point[0]),
            parent=parent_id,
            docstring=self.extract_comment(node.start_point[0]),
            **kwargs
        )


class RegexParserBase:
    """Base class for regex fallback parsers."""

    def __init__(self, content: str, file_path: str, language: str, skip_names: Set[str]):
        self.content = content
        self.file_path = file_path
        self.language = language
        self.skip_names = skip_names
        self.lines = ParserUtils.split_lines(content)
        self.chunks = []
        self.make_unique_id = ParserUtils.make_id_generator()

    def is_valid_name(self, name: str) -> bool:
        """Check if name is valid."""
        return ParserUtils.is_valid_name(name, self.skip_names)

    def find_matching_brace(self, start_pos: int) -> int:
        """Find matching closing brace."""
        brace_pos = self.content.find('{', start_pos)
        if brace_pos == -1:
            return -1

        count, pos = 1, brace_pos + 1
        in_string, string_char = False, None

        while pos < len(self.content) and count > 0:
            c = self.content[pos]

            # Handle strings
            if c in '"\'`' and (pos == 0 or self.content[pos-1] != '\\'):
                if not in_string:
                    in_string, string_char = True, c
                elif c == string_char:
                    in_string = False

            # Count braces outside strings
            if not in_string:
                if c == '{':
                    count += 1
                elif c == '}':
                    count -= 1

            pos += 1

        return pos if count == 0 else -1

    def extract_calls_from_code(self, code: str, exclude_name: str = None) -> List[str]:
        """Extract function calls using regex."""
        import re
        pattern = r'([a-zA-Z_]\w*)\s*\('
        matches = re.findall(pattern, code)
        calls = [m for m in set(matches) if self.is_valid_name(m) and m != exclude_name]
        return calls
