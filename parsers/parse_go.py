"""Go parser using tree-sitter with regex fallback."""

import re
from typing import List, Dict, Optional
from chunk import Chunk
from .utils import TreeSitterBase, RegexParserBase

try:
    from tree_sitter import Language, Parser
    import tree_sitter_go as ts_go
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

SKIP_NAMES = {
    'if', 'else', 'for', 'range', 'switch', 'case', 'select', 'default',
    'break', 'continue', 'goto', 'fallthrough', 'return', 'defer', 'go',
    'func', 'type', 'struct', 'interface', 'map', 'chan', 'const', 'var',
    'package', 'import', 'true', 'false', 'nil', 'iota',
    'make', 'new', 'len', 'cap', 'append', 'copy', 'delete', 'close', 'panic', 'recover',
}

BUILTIN_CALLS = {'Sprintf', 'Printf', 'Println', 'Print', 'Errorf', 'Error', 'String',
                'Write', 'Read', 'Close', 'Open', 'New', 'Get', 'Set', 'Add'}


def parse_go(content: str, file_path: str) -> List[Chunk]:
    """Parse Go file with smart fallback."""
    if TREE_SITTER_AVAILABLE:
        try:
            chunks = _parse_with_tree_sitter(content, file_path)
            if len(chunks) == 0 and len(content.strip()) > 100:
                print(f"  ⚠️ Tree-sitter found 0 chunks, trying regex...")
                return _parse_with_regex(content, file_path)
            return chunks
        except Exception as e:
            print(f"  ❌ Tree-sitter error: {e}, falling back to regex")
            return _parse_with_regex(content, file_path)
    return _parse_with_regex(content, file_path)


class GoTreeSitterParser(TreeSitterBase):
    """Go tree-sitter parser."""

    def __init__(self, content: str, file_path: str):
        super().__init__(content, file_path, 'go', SKIP_NAMES)
        self.parser = Parser(Language(ts_go.language()))

    def parse(self) -> List[Chunk]:
        """Parse Go code."""
        tree = self.parser.parse(bytes(self.content, 'utf8'))
        self._visit(tree.root_node)
        return self.chunks

    def _extract_single_param(self, node) -> List[Dict[str, str]]:
        """Extract Go parameters (handles a, b, c int syntax)."""
        if node.type != 'parameter_declaration':
            return []

        names = []
        type_str = ''

        for sub in node.children:
            if sub.type == 'identifier':
                name = self.get_text(sub)
                if self.is_valid_name(name):
                    names.append(name)
            elif sub.type in ('type_identifier', 'pointer_type', 'slice_type',
                            'array_type', 'map_type', 'interface_type',
                            'qualified_type', 'struct_type', 'function_type', 'channel_type'):
                type_str = self.get_text(sub)

        return [{'name': name, 'type': type_str} for name in names]

    def _extract_calls(self, node) -> List[str]:
        """Extract function calls."""
        calls = self.extract_calls_generic(node, 'call_expression', 'function', 'field')
        return [c for c in calls if c not in BUILTIN_CALLS]

    def _extract_returns(self, node) -> Optional[str]:
        """Extract return type."""
        result = node.child_by_field_name('result')
        return self.get_text(result) if result else None

    def _visit(self, node, parent_id: Optional[str] = None):
        """Visit AST node."""
        node_type = node.type

        if node_type == 'function_declaration':
            self._handle_function(node, parent_id)
        elif node_type == 'method_declaration':
            self._handle_method(node, parent_id)
        elif node_type == 'type_declaration':
            self._handle_type(node, parent_id)
        else:
            for child in node.children:
                self._visit(child, parent_id)

    def _handle_function(self, node, parent_id):
        """Handle function declaration."""
        name_node = node.child_by_field_name('name')
        if not name_node:
            return

        name = self.get_text(name_node)
        if not self.is_valid_name(name):
            return

        fid = self.make_unique_id(f"{self.file_path}::function::{name}")
        params = self.extract_params_generic(node)
        returns = self._extract_returns(node)

        params_str = ', '.join(f"{p['name']} {p.get('type', '')}".strip() for p in params)
        sig = f"func {name}({params_str})"
        if returns:
            sig += f" {returns}"

        chunk = self.create_chunk(
            node, fid, name, 'function', parent_id,
            calls=self._extract_calls(node),
            signature=sig,
            params=params,
            returns=returns
        )
        self.chunks.append(chunk)

    def _handle_method(self, node, parent_id):
        """Handle method declaration."""
        name_node = node.child_by_field_name('name')
        receiver = node.child_by_field_name('receiver')

        if not name_node:
            return

        name = self.get_text(name_node)
        if not self.is_valid_name(name):
            return

        # Extract receiver type
        receiver_type = None
        if receiver:
            for child in receiver.children:
                if child.type == 'parameter_declaration':
                    for sub in child.children:
                        if sub.type in ('type_identifier', 'pointer_type'):
                            receiver_type = self.get_text(sub).lstrip('*')

        mid = self.make_unique_id(f"{self.file_path}::method::{name}")
        params = self.extract_params_generic(node)
        returns = self._extract_returns(node)

        receiver_str = self.get_text(receiver) if receiver else ""
        params_str = ', '.join(f"{p['name']} {p.get('type', '')}".strip() for p in params)
        sig = f"func {receiver_str} {name}({params_str})"
        if returns:
            sig += f" {returns}"

        parent = f"{self.file_path}::struct::{receiver_type}" if receiver_type else None

        chunk = self.create_chunk(
            node, mid, name, 'method', parent,
            calls=self._extract_calls(node),
            signature=sig,
            params=params,
            returns=returns
        )
        self.chunks.append(chunk)

    def _handle_type(self, node, parent_id):
        """Handle type declaration."""
        for child in node.children:
            if child.type == 'type_spec':
                name_node = child.child_by_field_name('name')
                type_node = child.child_by_field_name('type')

                if not (name_node and type_node):
                    continue

                name = self.get_text(name_node)
                if not self.is_valid_name(name):
                    continue

                if type_node.type == 'struct_type':
                    typ = 'struct'
                elif type_node.type == 'interface_type':
                    typ = 'interface'
                else:
                    typ = 'type'

                tid = self.make_unique_id(f"{self.file_path}::{typ}::{name}")

                chunk = self.create_chunk(
                    node, tid, name, typ, parent_id,
                    calls=[],
                    signature=f"type {name} {typ}"
                )
                self.chunks.append(chunk)


class GoRegexParser(RegexParserBase):
    """Go regex fallback parser."""

    def __init__(self, content: str, file_path: str):
        super().__init__(content, file_path, 'go', SKIP_NAMES)

    def parse(self) -> List[Chunk]:
        """Parse Go code with regex."""
        self._parse_functions()
        self._parse_methods()
        self._parse_types()
        return self.chunks

    def _parse_functions(self):
        """Parse function declarations."""
        pattern = r'func\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:(\([^)]*\)|[^{]+))?\s*\{'

        for match in re.finditer(pattern, self.content):
            name = match.group(1)
            if not self.is_valid_name(name):
                continue

            params_str = match.group(2)
            returns = match.group(3)

            code, start_line, end_line = self._extract_block(match)
            if not code:
                continue

            calls = self.extract_calls_from_code(code, name)
            calls = [c for c in calls if c not in BUILTIN_CALLS]

            sig = f"func {name}({params_str})"
            if returns:
                sig += f" {returns.strip()}"

            fid = self.make_unique_id(f"{self.file_path}::function::{name}")

            self.chunks.append(Chunk(
                id=fid, name=name, type='function',
                file=self.file_path, start=start_line, end=end_line,
                language='go', code=code, calls=calls, signature=sig
            ))

    def _parse_methods(self):
        """Parse method declarations."""
        pattern = r'func\s+\((\w+)\s+\*?(\w+)\)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:(\([^)]*\)|[^{]+))?\s*\{'

        for match in re.finditer(pattern, self.content):
            _, receiver_type, name, params_str, returns = match.groups()

            if not self.is_valid_name(name):
                continue

            code, start_line, end_line = self._extract_block(match)
            if not code:
                continue

            calls = self.extract_calls_from_code(code, name)
            calls = [c for c in calls if c not in BUILTIN_CALLS]

            mid = self.make_unique_id(f"{self.file_path}::method::{name}")

            self.chunks.append(Chunk(
                id=mid, name=name, type='method',
                file=self.file_path, start=start_line, end=end_line,
                language='go', code=code, calls=calls,
                parent=f"{self.file_path}::struct::{receiver_type}"
            ))

    def _parse_types(self):
        """Parse type declarations."""
        pattern = r'type\s+([A-Za-z_]\w*)\s+(struct|interface)\s*\{'

        for match in re.finditer(pattern, self.content):
            name, typ = match.groups()

            if not self.is_valid_name(name):
                continue

            code, start_line, end_line = self._extract_block(match)
            if not code:
                continue

            tid = self.make_unique_id(f"{self.file_path}::{typ}::{name}")

            self.chunks.append(Chunk(
                id=tid, name=name, type=typ,
                file=self.file_path, start=start_line, end=end_line,
                language='go', code=code, calls=[],
                signature=f"type {name} {typ}"
            ))

    def _extract_block(self, match) -> tuple:
        """Extract code block from match."""
        start_pos = match.start()
        start_line = self.content[:start_pos].count('\n') + 1

        end_pos = self.find_matching_brace(match.end() - 1)
        if end_pos == -1:
            return None, None, None

        end_line = self.content[:end_pos].count('\n') + 1
        code = '\n'.join(self.lines[start_line - 1:end_line])

        return code, start_line, end_line


def _parse_with_tree_sitter(content: str, file_path: str) -> List[Chunk]:
    """Parse with tree-sitter."""
    parser = GoTreeSitterParser(content, file_path)
    return parser.parse()


def _parse_with_regex(content: str, file_path: str) -> List[Chunk]:
    """Parse with regex."""
    parser = GoRegexParser(content, file_path)
    return parser.parse()
