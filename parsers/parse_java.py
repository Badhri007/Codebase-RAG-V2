"""Java parser using tree-sitter with regex fallback."""

import re
from typing import List, Dict, Optional
from chunk import Chunk
from .utils import TreeSitterBase, RegexParserBase

try:
    from tree_sitter import Language, Parser
    import tree_sitter_java as ts_java
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

SKIP_NAMES = {
    'if', 'else', 'for', 'while', 'switch', 'case', 'catch', 'try', 'finally',
    'return', 'throw', 'new', 'break', 'continue', 'default', 'do',
    'instanceof', 'synchronized', 'assert', 'throws',
    'public', 'private', 'protected', 'static', 'final', 'abstract',
    'void', 'int', 'long', 'short', 'byte', 'float', 'double', 'boolean', 'char',
    'class', 'interface', 'enum', 'extends', 'implements', 'super', 'this',
    'package', 'import', 'native', 'transient', 'volatile', 'strictfp',
    'true', 'false', 'null',
}

BUILTIN_CALLS = {'println', 'print', 'toString', 'equals', 'hashCode', 'getClass',
                 'valueOf', 'format', 'append', 'length', 'size', 'get', 'set', 'add',
                 'remove', 'contains', 'isEmpty', 'clear', 'iterator', 'next', 'hasNext'}


def parse_java(content: str, file_path: str) -> List[Chunk]:
    """Parse Java file with smart fallback."""
    if TREE_SITTER_AVAILABLE:
        try:
            chunks = _parse_with_tree_sitter(content, file_path)
            if len(chunks) == 0 and len(content.strip()) > 100:
                return _parse_with_regex(content, file_path)
            return chunks
        except Exception as e:
            print(f"  ❌ Tree-sitter error: {e}, falling back to regex")
            return _parse_with_regex(content, file_path)
    return _parse_with_regex(content, file_path)


class JavaTreeSitterParser(TreeSitterBase):
    """Java tree-sitter parser."""

    def __init__(self, content: str, file_path: str):
        super().__init__(content, file_path, 'java', SKIP_NAMES)
        self.parser = Parser(Language(ts_java.language()))

    def parse(self) -> List[Chunk]:
        """Parse Java code."""
        tree = self.parser.parse(bytes(self.content, 'utf8'))
        self._visit(tree.root_node)
        return self.chunks

    def extract_comment(self, start_line: int) -> Optional[str]:
        """Extract JavaDoc comment."""
        for i in range(start_line - 1, max(0, start_line - 15), -1):
            line = self.lines[i].strip()
            if line.endswith('*/'):
                for j in range(i, max(0, i - 30), -1):
                    if self.lines[j].strip().startswith('/**'):
                        doc_lines = self.lines[j:i+1]
                        doc = '\n'.join(doc_lines)
                        doc = doc.replace('/**', '').replace('*/', '')
                        doc = '\n'.join(l.strip().lstrip('* ') for l in doc.split('\n'))
                        return doc.strip()
            elif line and not line.startswith('//') and not line.startswith('*') and not line.startswith('@'):
                break
        return None

    def _extract_single_param(self, node) -> List[Dict[str, str]]:
        """Extract Java parameter."""
        if node.type != 'formal_parameter':
            return []

        type_node = node.child_by_field_name('type')
        name_node = node.child_by_field_name('name')

        if name_node:
            name = self.get_text(name_node)
            if self.is_valid_name(name):
                p = {'name': name}
                if type_node:
                    p['type'] = self.get_text(type_node)
                return [p]

        return []

    def _extract_calls(self, node) -> List[str]:
        """Extract method calls."""
        calls = set()

        def walk(n):
            if n.type == 'method_invocation':
                name_node = n.child_by_field_name('name')
                if name_node:
                    name = self.get_text(name_node)
                    if self.is_valid_name(name):
                        calls.add(name)
            for child in n.children:
                walk(child)

        walk(node)
        return [c for c in calls if c not in BUILTIN_CALLS]

    def _get_modifiers(self, node) -> List[str]:
        """Extract modifiers."""
        mods = []
        for child in node.children:
            if child.type == 'modifiers':
                mods.extend(self.get_text(child).split())
        return mods

    def _extract_annotations(self, node) -> List[str]:
        """Extract annotations."""
        annotations = []
        parent = node.parent
        if parent:
            for child in parent.children:
                if child.id == node.id:
                    break
                if child.type in ('annotation', 'marker_annotation'):
                    annotations.append(self.get_text(child))
        return annotations

    def _visit(self, node, parent_id: Optional[str] = None):
        """Visit AST node."""
        node_type = node.type

        if node_type in ('class_declaration', 'interface_declaration', 'enum_declaration'):
            self._handle_class(node, parent_id)
        elif node_type in ('method_declaration', 'constructor_declaration'):
            self._handle_method(node, parent_id)
        else:
            for child in node.children:
                self._visit(child, parent_id)

    def _handle_class(self, node, parent_id):
        """Handle class/interface/enum."""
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

        typ = 'interface' if 'interface' in node.type else ('enum' if 'enum' in node.type else 'class')
        cid = self.make_unique_id(f"{self.file_path}::{typ}::{name}")

        imports = []
        superclass = node.child_by_field_name('superclass')
        if superclass:
            imports.append(self.get_text(superclass).replace('extends ', ''))
        interfaces = node.child_by_field_name('interfaces')
        if interfaces:
            imports.append(self.get_text(interfaces).replace('implements ', ''))

        mods = self._get_modifiers(node)
        sig = f"{' '.join(mods)} {typ} {name}".strip()

        chunk = self.create_chunk(
            node, cid, name, typ, parent_id,
            calls=self._extract_calls(node),
            imports=imports,
            signature=sig,
            decorators=self._extract_annotations(node)
        )
        self.chunks.append(chunk)

        body = node.child_by_field_name('body')
        if body:
            for child in body.children:
                self._visit(child, cid)

    def _handle_method(self, node, parent_id):
        """Handle method/constructor."""
        name_node = node.child_by_field_name('name')
        if not name_node:
            return

        name = self.get_text(name_node)
        if not self.is_valid_name(name):
            return

        mid = self.make_unique_id(f"{self.file_path}::method::{name}")
        params = self.extract_params_generic(node)

        ret_type = node.child_by_field_name('type')
        ret = self.get_text(ret_type) if ret_type else ('void' if node.type == 'method_declaration' else '')

        mods = self._get_modifiers(node)
        params_str = ', '.join(f"{p.get('type', '')} {p['name']}".strip() for p in params)
        sig = f"{' '.join(mods)} {ret} {name}({params_str})".strip()

        chunk = self.create_chunk(
            node, mid, name, 'method', parent_id,
            calls=self._extract_calls(node),
            signature=sig,
            params=params,
            returns=ret if ret else None,
            decorators=self._extract_annotations(node)
        )
        self.chunks.append(chunk)


class JavaRegexParser(RegexParserBase):
    """Java regex fallback parser."""

    def __init__(self, content: str, file_path: str):
        super().__init__(content, file_path, 'java', SKIP_NAMES)

    def parse(self) -> List[Chunk]:
        """Parse with regex."""
        self._parse_classes()
        self._parse_methods()
        return self.chunks

    def _parse_classes(self):
        """Parse class declarations."""
        pattern = r'(?:public|private|protected)?\s*(?:abstract|final)?\s*(?:class|interface|enum)\s+(\w+)(?:\s+extends\s+(\w+))?(?:\s+implements\s+([^{]+))?\s*\{'

        for match in re.finditer(pattern, self.content):
            name = match.group(1)
            if not self.is_valid_name(name):
                continue

            code, start_line, end_line = self._extract_block(match)
            if not code:
                continue

            cid = self.make_unique_id(f"{self.file_path}::class::{name}")

            self.chunks.append(Chunk(
                id=cid, name=name, type='class',
                file=self.file_path, start=start_line, end=end_line,
                language='java', code=code, calls=[]
            ))

    def _parse_methods(self):
        """Parse method declarations."""
        pattern = r'(?:public|private|protected)?\s*(?:static)?\s*(?:final)?\s*(\w+(?:<[^>]+>)?)\s+(\w+)\s*\(([^)]*)\)\s*(?:throws\s+[^{]+)?\s*\{'

        for match in re.finditer(pattern, self.content):
            ret_type, name, params_str = match.groups()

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
                language='java', code=code, calls=calls,
                signature=f"{ret_type} {name}({params_str})"
            ))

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


def _parse_with_tree_sitter(content: str, file_path: str) -> List[Chunk]:
    """Parse with tree-sitter."""
    parser = JavaTreeSitterParser(content, file_path)
    return parser.parse()


def _parse_with_regex(content: str, file_path: str) -> List[Chunk]:
    """Parse with regex."""
    parser = JavaRegexParser(content, file_path)
    return parser.parse()
