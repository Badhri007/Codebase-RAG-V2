"""JavaScript/TypeScript parser."""

import re
from typing import List, Dict, Optional
from chunk import Chunk
from .utils import TreeSitterBase, RegexParserBase

try:
    from tree_sitter import Language, Parser
    import tree_sitter_javascript as ts_js
    import tree_sitter_typescript as ts_ts
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

SKIP_NAMES = {
    'if', 'else', 'for', 'while', 'switch', 'case', 'catch', 'try', 'finally',
    'return', 'throw', 'new', 'delete', 'typeof', 'instanceof', 'void',
    'break', 'continue', 'default', 'do', 'in', 'of', 'with',
    'async', 'await', 'yield', 'import', 'export', 'from', 'as',
    'let', 'const', 'var', 'function', 'class', 'extends', 'super', 'this',
    'true', 'false', 'null', 'undefined', 'NaN', 'Infinity',
}

BUILTIN_CALLS = {'console', 'log', 'error', 'warn', 'require', 'parseInt', 'parseFloat',
                 'JSON', 'stringify', 'parse', 'Array', 'Object', 'String', 'Number',
                 'Boolean', 'Promise', 'setTimeout', 'setInterval', 'fetch', 'then', 'catch'}


def parse_javascript(content: str, file_path: str, language: str = 'javascript') -> List[Chunk]:
    """Parse JavaScript/JSX."""
    return _parse_js_ts(content, file_path, language)


def parse_typescript(content: str, file_path: str, language: str = 'typescript') -> List[Chunk]:
    """Parse TypeScript/TSX."""
    return _parse_js_ts(content, file_path, language)


def _parse_js_ts(content: str, file_path: str, language: str) -> List[Chunk]:
    """Parse JS/TS with smart fallback."""
    if TREE_SITTER_AVAILABLE:
        try:
            chunks = _parse_with_tree_sitter(content, file_path, language)
            if len(chunks) == 0 and len(content.strip()) > 100:
                return _parse_with_regex(content, file_path, language)
            return chunks
        except Exception as e:
            print(f"  ❌ Tree-sitter error: {e}, falling back to regex")
            return _parse_with_regex(content, file_path, language)
    return _parse_with_regex(content, file_path, language)


class JSTreeSitterParser(TreeSitterBase):
    """JavaScript/TypeScript tree-sitter parser."""

    def __init__(self, content: str, file_path: str, language: str):
        super().__init__(content, file_path, language, SKIP_NAMES)
        self.parser = Parser()

        if language in ('typescript', 'ts'):
            self.parser.language = Language(ts_ts.language_typescript())
        elif language in ('tsx', 'jsx'):
            self.parser.language = Language(ts_ts.language_tsx())
        else:
            self.parser.language = Language(ts_js.language())

    def parse(self) -> List[Chunk]:
        """Parse JS/TS code."""
        tree = self.parser.parse(bytes(self.content, 'utf8'))
        self._visit(tree.root_node)
        return self.chunks

    def extract_comment(self, start_line: int) -> Optional[str]:
        """Extract JSDoc comment."""
        return super().extract_comment(start_line, single_prefix='//',
                                      multi_start='/**', multi_end='*/')

    def _extract_single_param(self, node) -> List[Dict[str, str]]:
        """Extract JS/TS parameter."""
        if node.type not in ('required_parameter', 'optional_parameter', 'identifier', 'rest_parameter'):
            return []

        pattern = node.child_by_field_name('pattern')
        name = self.get_text(pattern) if pattern else self.get_text(node)

        if not self.is_valid_name(name) or name in '(),{}[]':
            return []

        type_node = node.child_by_field_name('type')
        p = {'name': name}
        if type_node:
            p['type'] = self.get_text(type_node).lstrip(': ')

        return [p]

    def _extract_calls(self, node) -> List[str]:
        """Extract function calls."""
        calls = self.extract_calls_generic(node, 'call_expression', 'function', 'property')
        return [c for c in calls if c not in BUILTIN_CALLS]

    def _get_return_type(self, node) -> Optional[str]:
        """Extract return type."""
        ret = node.child_by_field_name('return_type')
        return self.get_text(ret).lstrip(': ') if ret else None

    def _visit(self, node, parent_id: Optional[str] = None):
        """Visit AST node."""
        node_type = node.type

        if node_type in ('class_declaration', 'class'):
            self._handle_class(node, parent_id)
        elif node_type in ('function_declaration', 'function', 'generator_function_declaration'):
            self._handle_function(node, parent_id)
        elif node_type in ('lexical_declaration', 'variable_declaration'):
            self._handle_variable(node, parent_id)
        elif node_type in ('method_definition', 'public_field_definition'):
            self._handle_method(node, parent_id)
        elif node_type == 'interface_declaration':
            self._handle_interface(node, parent_id)
        elif node_type == 'type_alias_declaration':
            self._handle_type_alias(node, parent_id)
        elif node_type in ('export_statement', 'export_default_declaration'):
            for child in node.children:
                self._visit(child, parent_id)
        else:
            for child in node.children:
                self._visit(child, parent_id)

    def _handle_class(self, node, parent_id):
        """Handle class declaration."""
        name_node = node.child_by_field_name('name')
        if not name_node:
            return

        name = self.get_text(name_node)
        if not self.is_valid_name(name):
            return

        cid = self.make_unique_id(f"{self.file_path}::class::{name}")

        extends = []
        for child in node.children:
            if child.type in ('heritage_clause', 'class_heritage'):
                heritage_text = self.get_text(child)
                if 'extends' in heritage_text:
                    extends.append(heritage_text.replace('extends', '').strip())

        sig = f"class {name}"
        if extends:
            sig += f" extends {', '.join(extends)}"

        chunk = self.create_chunk(
            node, cid, name, 'class', parent_id,
            calls=self._extract_calls(node),
            imports=extends,
            signature=sig
        )
        self.chunks.append(chunk)

        body = node.child_by_field_name('body')
        if body:
            for child in body.children:
                self._visit(child, cid)

    def _handle_function(self, node, parent_id):
        """Handle function declaration."""
        name_node = node.child_by_field_name('name')
        if not name_node:
            for child in node.children:
                self._visit(child, parent_id)
            return

        name = self.get_text(name_node)
        if not self.is_valid_name(name):
            for child in node.children:
                self._visit(child, parent_id)
            return

        fid = self.make_unique_id(f"{self.file_path}::function::{name}")
        params = self.extract_params_generic(node)
        ret = self._get_return_type(node)

        params_str = ', '.join(f"{p['name']}: {p.get('type', 'any')}" for p in params)
        sig = f"function {name}({params_str})"
        if ret:
            sig += f": {ret}"

        chunk = self.create_chunk(
            node, fid, name, 'function', parent_id,
            calls=self._extract_calls(node),
            signature=sig,
            params=params,
            returns=ret
        )
        self.chunks.append(chunk)

    def _handle_variable(self, node, parent_id):
        """Handle variable declaration (arrow functions)."""
        for decl in node.children:
            if decl.type == 'variable_declarator':
                name_node = decl.child_by_field_name('name')
                value_node = decl.child_by_field_name('value')

                if name_node and value_node:
                    if value_node.type in ('arrow_function', 'function', 'function_expression'):
                        name = self.get_text(name_node)
                        if not self.is_valid_name(name):
                            continue

                        fid = self.make_unique_id(f"{self.file_path}::function::{name}")
                        params = self.extract_params_generic(value_node)
                        ret = self._get_return_type(value_node)

                        params_str = ', '.join(f"{p['name']}: {p.get('type', 'any')}" for p in params)
                        sig = f"const {name} = ({params_str}) =>"
                        if ret:
                            sig += f": {ret}"

                        chunk = self.create_chunk(
                            node, fid, name, 'function', parent_id,
                            calls=self._extract_calls(value_node),
                            signature=sig,
                            params=params,
                            returns=ret
                        )
                        self.chunks.append(chunk)

    def _handle_method(self, node, parent_id):
        """Handle method definition."""
        name_node = node.child_by_field_name('name')
        if not name_node:
            return

        name = self.get_text(name_node)
        if not self.is_valid_name(name):
            return

        mid = self.make_unique_id(f"{self.file_path}::method::{name}")
        params = self.extract_params_generic(node)
        ret = self._get_return_type(node)

        params_str = ', '.join(f"{p['name']}: {p.get('type', 'any')}" for p in params)
        sig = f"{name}({params_str})"
        if ret:
            sig += f": {ret}"

        chunk = self.create_chunk(
            node, mid, name, 'method', parent_id,
            calls=self._extract_calls(node),
            signature=sig,
            params=params,
            returns=ret
        )
        self.chunks.append(chunk)

    def _handle_interface(self, node, parent_id):
        """Handle interface declaration."""
        name_node = node.child_by_field_name('name')
        if not name_node:
            return

        name = self.get_text(name_node)
        if not self.is_valid_name(name):
            return

        iid = self.make_unique_id(f"{self.file_path}::interface::{name}")

        chunk = self.create_chunk(
            node, iid, name, 'interface', parent_id,
            calls=[],
            signature=f"interface {name}"
        )
        self.chunks.append(chunk)

    def _handle_type_alias(self, node, parent_id):
        """Handle type alias."""
        name_node = node.child_by_field_name('name')
        if not name_node:
            return

        name = self.get_text(name_node)
        if not self.is_valid_name(name):
            return

        tid = self.make_unique_id(f"{self.file_path}::type::{name}")

        chunk = self.create_chunk(
            node, tid, name, 'type', parent_id,
            calls=[],
            signature=f"type {name}"
        )
        self.chunks.append(chunk)


class JSRegexParser(RegexParserBase):
    """JavaScript/TypeScript regex fallback parser."""

    def __init__(self, content: str, file_path: str, language: str):
        super().__init__(content, file_path, language, SKIP_NAMES)

    def parse(self) -> List[Chunk]:
        """Parse with regex."""
        patterns = [
            (r'(?:export\s+)?(?:default\s+)?class\s+(\w+)(?:\s+extends\s+(\w+))?\s*\{', 'class'),
            (r'(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)', 'function'),
            (r'(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(([^)]*)\)\s*(?::\s*\w+)?\s*=>', 'function'),
            (r'^\s*(?:async\s+)?(\w+)\s*\(([^)]*)\)\s*\{', 'method'),
        ]

        for pattern, typ in patterns:
            for match in re.finditer(pattern, self.content, re.MULTILINE):
                name = match.group(1)
                if not self.is_valid_name(name):
                    continue

                code, start_line, end_line = self._extract_block(match)
                if not code:
                    continue

                calls = self.extract_calls_from_code(code, name)
                calls = [c for c in calls if c not in BUILTIN_CALLS]

                chunk_id = self.make_unique_id(f"{self.file_path}::{typ}::{name}")

                self.chunks.append(Chunk(
                    id=chunk_id, name=name, type=typ,
                    file=self.file_path, start=start_line, end=end_line,
                    language=self.language, code=code, calls=calls
                ))

        return self.chunks

    def _extract_block(self, match) -> tuple:
        """Extract code block."""
        start_pos = match.start()
        start_line = self.content[:start_pos].count('\n') + 1

        end_pos = self.find_matching_brace(match.end() - 1)
        if end_pos == -1:
            return None, None, None

        end_line = self.content[:end_pos].count('\n') + 1
        code = '\n'.join(self.lines[start_line - 1:end_line])

        return code, start_line, end_line


def _parse_with_tree_sitter(content: str, file_path: str, language: str) -> List[Chunk]:
    """Parse with tree-sitter."""
    parser = JSTreeSitterParser(content, file_path, language)
    return parser.parse()


def _parse_with_regex(content: str, file_path: str, language: str) -> List[Chunk]:
    """Parse with regex."""
    parser = JSRegexParser(content, file_path, language)
    return parser.parse()
