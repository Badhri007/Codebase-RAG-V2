"""Java AST parser using tree-sitter."""
from typing import List, Dict, Optional
from chunk import Chunk

# Keywords to skip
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

try:
    from tree_sitter import Language, Parser
    import tree_sitter_java as ts_java
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False


def _is_valid_name(name: str) -> bool:
    """Check if name is a valid identifier."""
    if not name or name in SKIP_NAMES:
        return False
    if len(name) < 2:
        return False
    if not name[0].isalpha() and name[0] != '_':
        return False
    return True


def parse_java(content: str, file_path: str) -> List[Chunk]:
    """Parse Java file into chunks."""
    if TREE_SITTER_AVAILABLE:
        return _parse_with_tree_sitter(content, file_path)
    return _parse_with_regex(content, file_path)


def _parse_with_tree_sitter(content: str, file_path: str) -> List[Chunk]:
    """Parse Java using tree-sitter."""
    chunks = []
    lines = content.split('\n')
    seen_ids = set()

    parser = Parser()
    parser.set_language(Language(ts_java.language(), 'java'))
    tree = parser.parse(bytes(content, 'utf8'))

    def get_text(node) -> str:
        return content[node.start_byte:node.end_byte]

    def get_code(start: int, end: int) -> str:
        return '\n'.join(lines[start:end + 1])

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

    def extract_javadoc(start_line: int) -> Optional[str]:
        for i in range(start_line - 1, max(0, start_line - 15), -1):
            line = lines[i].strip()
            if line.endswith('*/'):
                for j in range(i, max(0, i - 30), -1):
                    if lines[j].strip().startswith('/**'):
                        doc_lines = lines[j:i+1]
                        doc = '\n'.join(doc_lines)
                        doc = doc.replace('/**', '').replace('*/', '')
                        doc = '\n'.join(l.strip().lstrip('* ') for l in doc.split('\n'))
                        return doc.strip()
            elif line and not line.startswith('//') and not line.startswith('*') and not line.startswith('@'):
                break
        return None

    def extract_annotations(node) -> List[str]:
        annotations = []
        parent = node.parent
        if parent:
            for child in parent.children:
                if child.id == node.id:
                    break
                if child.type in ('annotation', 'marker_annotation'):
                    annotations.append(get_text(child))
        return annotations

    def extract_calls(node) -> List[str]:
        calls = set()
        def walk(n):
            if n.type == 'method_invocation':
                name_node = n.child_by_field_name('name')
                if name_node:
                    name = get_text(name_node)
                    if _is_valid_name(name):
                        calls.add(name)
            for child in n.children:
                walk(child)
        walk(node)
        builtins = {'println', 'print', 'toString', 'equals', 'hashCode', 'getClass',
                    'valueOf', 'format', 'append', 'length', 'size', 'get', 'set', 'add',
                    'remove', 'contains', 'isEmpty', 'clear', 'iterator', 'next', 'hasNext'}
        return [c for c in calls if c not in builtins]

    def extract_params(node) -> List[Dict[str, str]]:
        params = []
        params_node = node.child_by_field_name('parameters')
        if params_node:
            for child in params_node.children:
                if child.type == 'formal_parameter':
                    type_node = child.child_by_field_name('type')
                    name_node = child.child_by_field_name('name')
                    if name_node:
                        name = get_text(name_node)
                        if _is_valid_name(name):
                            p = {'name': name}
                            if type_node:
                                p['type'] = get_text(type_node)
                            params.append(p)
        return params

    def get_modifiers(node) -> List[str]:
        mods = []
        for child in node.children:
            if child.type == 'modifiers':
                mods.extend(get_text(child).split())
        return mods

    def visit(node, parent_id: Optional[str] = None):
        node_type = node.type

        # Class/Interface/Enum
        if node_type in ('class_declaration', 'interface_declaration', 'enum_declaration'):
            name_node = node.child_by_field_name('name')
            if name_node:
                name = get_text(name_node)
                if not _is_valid_name(name):
                    for child in node.children:
                        visit(child, parent_id)
                    return

                typ = 'interface' if 'interface' in node_type else ('enum' if 'enum' in node_type else 'class')
                cid = make_unique_id(f"{file_path}::{typ}::{name}")

                imports = []
                superclass = node.child_by_field_name('superclass')
                if superclass:
                    imports.append(get_text(superclass).replace('extends ', ''))
                interfaces = node.child_by_field_name('interfaces')
                if interfaces:
                    imports.append(get_text(interfaces).replace('implements ', ''))

                mods = get_modifiers(node)
                sig = f"{' '.join(mods)} {typ} {name}".strip()

                chunks.append(Chunk(
                    id=cid, name=name, type=typ,
                    file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                    language='java', code=get_code(node.start_point[0], node.end_point[0]),
                    calls=extract_calls(node), imports=imports,
                    parent=parent_id, docstring=extract_javadoc(node.start_point[0]),
                    signature=sig, decorators=extract_annotations(node)
                ))

                body = node.child_by_field_name('body')
                if body:
                    for child in body.children:
                        visit(child, cid)
                return

        # Method/Constructor
        elif node_type in ('method_declaration', 'constructor_declaration'):
            name_node = node.child_by_field_name('name')
            if name_node:
                name = get_text(name_node)
                if not _is_valid_name(name):
                    return

                mid = make_unique_id(f"{file_path}::method::{name}")

                params = extract_params(node)
                ret_type = node.child_by_field_name('type')
                ret = get_text(ret_type) if ret_type else ('void' if node_type == 'method_declaration' else '')

                mods = get_modifiers(node)
                params_str = ', '.join(f"{p.get('type', '')} {p['name']}".strip() for p in params)
                sig = f"{' '.join(mods)} {ret} {name}({params_str})".strip()

                chunks.append(Chunk(
                    id=mid, name=name, type='method',
                    file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                    language='java', code=get_code(node.start_point[0], node.end_point[0]),
                    calls=extract_calls(node), parent=parent_id,
                    docstring=extract_javadoc(node.start_point[0]),
                    signature=sig, params=params, returns=ret if ret else None,
                    decorators=extract_annotations(node)
                ))
                return

        # Recurse
        for child in node.children:
            visit(child, parent_id)

    visit(tree.root_node)
    return chunks


def _parse_with_regex(content: str, file_path: str) -> List[Chunk]:
    """Fallback regex parser for Java."""
    import re
    chunks = []
    lines = content.split('\n')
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

    # Class pattern
    class_pattern = r'(?:public|private|protected)?\s*(?:abstract|final)?\s*(?:class|interface|enum)\s+(\w+)(?:\s+extends\s+(\w+))?(?:\s+implements\s+([^{]+))?\s*\{'

    for match in re.finditer(class_pattern, content):
        name = match.group(1)
        if not _is_valid_name(name):
            continue

        start_pos = match.start()
        start_line = content[:start_pos].count('\n')

        brace_pos = content.find('{', match.end() - 1)
        count, pos = 1, brace_pos + 1
        while pos < len(content) and count > 0:
            if content[pos] == '{': count += 1
            elif content[pos] == '}': count -= 1
            pos += 1

        end_line = content[:pos].count('\n')
        code = '\n'.join(lines[start_line:end_line + 1])

        chunk_id = make_unique_id(f"{file_path}::class::{name}")
        chunks.append(Chunk(
            id=chunk_id, name=name, type='class', file=file_path,
            start=start_line + 1, end=end_line + 1,
            language='java', code=code, calls=[]
        ))

    # Method pattern
    method_pattern = r'(?:public|private|protected)?\s*(?:static)?\s*(?:final)?\s*(\w+(?:<[^>]+>)?)\s+(\w+)\s*\(([^)]*)\)\s*(?:throws\s+[^{]+)?\s*\{'

    for match in re.finditer(method_pattern, content):
        ret_type, name, params_str = match.groups()

        if not _is_valid_name(name):
            continue

        start_pos = match.start()
        start_line = content[:start_pos].count('\n')

        brace_pos = content.find('{', match.end() - 1)
        count, pos = 1, brace_pos + 1
        while pos < len(content) and count > 0:
            if content[pos] == '{': count += 1
            elif content[pos] == '}': count -= 1
            pos += 1

        end_line = content[:pos].count('\n')
        code = '\n'.join(lines[start_line:end_line + 1])

        params = []
        if params_str.strip():
            for p in params_str.split(','):
                parts = p.strip().split()
                if len(parts) >= 2:
                    pname = parts[-1]
                    if _is_valid_name(pname):
                        params.append({'type': ' '.join(parts[:-1]), 'name': pname})

        call_pattern = r'(\w+)\s*\('
        calls = list(set(re.findall(call_pattern, code)))
        calls = [c for c in calls if _is_valid_name(c) and c != name]

        chunk_id = make_unique_id(f"{file_path}::method::{name}")
        chunks.append(Chunk(
            id=chunk_id, name=name, type='method', file=file_path,
            start=start_line + 1, end=end_line + 1,
            language='java', code=code, calls=calls,
            params=params, returns=ret_type,
            signature=f"{ret_type} {name}({params_str})"
        ))

    return chunks
