"""Go AST parser using tree-sitter."""
from typing import List, Dict, Optional
from chunk import Chunk

# Keywords to skip
SKIP_NAMES = {
    'if', 'else', 'for', 'range', 'switch', 'case', 'select', 'default',
    'break', 'continue', 'goto', 'fallthrough', 'return', 'defer', 'go',
    'func', 'type', 'struct', 'interface', 'map', 'chan', 'const', 'var',
    'package', 'import', 'true', 'false', 'nil', 'iota',
    'int', 'int8', 'int16', 'int32', 'int64', 'uint', 'uint8', 'uint16', 'uint32', 'uint64',
    'float32', 'float64', 'complex64', 'complex128', 'byte', 'rune', 'string', 'bool', 'error',
    'make', 'new', 'len', 'cap', 'append', 'copy', 'delete', 'close', 'panic', 'recover',
    'print', 'println',
}

try:
    from tree_sitter import Language, Parser
    import tree_sitter_go as ts_go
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


def parse_go(content: str, file_path: str) -> List[Chunk]:
    """Parse Go file into chunks."""
    if TREE_SITTER_AVAILABLE:
        return _parse_with_tree_sitter(content, file_path)
    return _parse_with_regex(content, file_path)


def _parse_with_tree_sitter(content: str, file_path: str) -> List[Chunk]:
    """Parse Go using tree-sitter."""
    chunks = []
    lines = content.split('\n')
    seen_ids = set()

    parser = Parser()
    parser.set_language(Language(ts_go.language(), 'go'))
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

    def extract_comment(start_line: int) -> Optional[str]:
        comments = []
        for i in range(start_line - 1, max(0, start_line - 10), -1):
            line = lines[i].strip()
            if line.startswith('//'):
                comments.insert(0, line[2:].strip())
            elif line.endswith('*/'):
                for j in range(i, max(0, i - 20), -1):
                    if '/*' in lines[j]:
                        block = '\n'.join(lines[j:i+1])
                        block = block.replace('/*', '').replace('*/', '').strip()
                        return block
            elif line and not line.startswith('//'):
                break
        return '\n'.join(comments) if comments else None

    def extract_calls(node) -> List[str]:
        calls = set()
        def walk(n):
            if n.type == 'call_expression':
                func = n.child_by_field_name('function')
                if func:
                    if func.type == 'identifier':
                        name = get_text(func)
                        if _is_valid_name(name):
                            calls.add(name)
                    elif func.type == 'selector_expression':
                        field = func.child_by_field_name('field')
                        if field:
                            name = get_text(field)
                            if _is_valid_name(name):
                                calls.add(name)
            for child in n.children:
                walk(child)
        walk(node)
        builtins = {'Sprintf', 'Printf', 'Println', 'Print', 'Errorf', 'Error', 'String',
                    'Write', 'Read', 'Close', 'Open', 'New', 'Get', 'Set', 'Add'}
        return [c for c in calls if c not in builtins]

    def extract_params(node) -> List[Dict[str, str]]:
        params = []
        params_node = node.child_by_field_name('parameters')
        if params_node:
            for child in params_node.children:
                if child.type == 'parameter_declaration':
                    names = []
                    type_str = ''
                    for sub in child.children:
                        if sub.type == 'identifier':
                            name = get_text(sub)
                            if _is_valid_name(name):
                                names.append(name)
                        elif sub.type in ('type_identifier', 'pointer_type', 'slice_type',
                                          'array_type', 'map_type', 'interface_type',
                                          'qualified_type', 'struct_type', 'function_type'):
                            type_str = get_text(sub)
                    for name in names:
                        params.append({'name': name, 'type': type_str})
        return params

    def extract_returns(node) -> Optional[str]:
        result = node.child_by_field_name('result')
        if result:
            return get_text(result)
        return None

    def visit(node, parent_id: Optional[str] = None):
        node_type = node.type

        # Function declaration
        if node_type == 'function_declaration':
            name_node = node.child_by_field_name('name')
            if name_node:
                name = get_text(name_node)
                if not _is_valid_name(name):
                    return

                fid = make_unique_id(f"{file_path}::function::{name}")

                params = extract_params(node)
                returns = extract_returns(node)

                params_str = ', '.join(f"{p['name']} {p.get('type', '')}".strip() for p in params)
                sig = f"func {name}({params_str})"
                if returns:
                    sig += f" {returns}"

                chunks.append(Chunk(
                    id=fid, name=name, type='function',
                    file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                    language='go', code=get_code(node.start_point[0], node.end_point[0]),
                    calls=extract_calls(node), parent=parent_id,
                    docstring=extract_comment(node.start_point[0]),
                    signature=sig, params=params, returns=returns
                ))
                return

        # Method declaration
        elif node_type == 'method_declaration':
            name_node = node.child_by_field_name('name')
            receiver = node.child_by_field_name('receiver')

            if name_node:
                name = get_text(name_node)
                if not _is_valid_name(name):
                    return

                receiver_type = None
                if receiver:
                    for child in receiver.children:
                        if child.type == 'parameter_declaration':
                            for sub in child.children:
                                if sub.type in ('type_identifier', 'pointer_type'):
                                    receiver_type = get_text(sub).lstrip('*')

                mid = make_unique_id(f"{file_path}::method::{name}")
                params = extract_params(node)
                returns = extract_returns(node)

                receiver_str = get_text(receiver) if receiver else ""
                params_str = ', '.join(f"{p['name']} {p.get('type', '')}".strip() for p in params)
                sig = f"func {receiver_str} {name}({params_str})"
                if returns:
                    sig += f" {returns}"

                parent = f"{file_path}::struct::{receiver_type}" if receiver_type else None

                chunks.append(Chunk(
                    id=mid, name=name, type='method',
                    file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                    language='go', code=get_code(node.start_point[0], node.end_point[0]),
                    calls=extract_calls(node), parent=parent,
                    docstring=extract_comment(node.start_point[0]),
                    signature=sig, params=params, returns=returns
                ))
                return

        # Type declaration (struct, interface)
        elif node_type == 'type_declaration':
            for child in node.children:
                if child.type == 'type_spec':
                    name_node = child.child_by_field_name('name')
                    type_node = child.child_by_field_name('type')

                    if name_node and type_node:
                        name = get_text(name_node)
                        if not _is_valid_name(name):
                            continue

                        if type_node.type == 'struct_type':
                            typ = 'struct'
                        elif type_node.type == 'interface_type':
                            typ = 'interface'
                        else:
                            typ = 'type'

                        tid = make_unique_id(f"{file_path}::{typ}::{name}")

                        chunks.append(Chunk(
                            id=tid, name=name, type=typ,
                            file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                            language='go', code=get_code(node.start_point[0], node.end_point[0]),
                            calls=[], parent=parent_id,
                            docstring=extract_comment(node.start_point[0]),
                            signature=f"type {name} {typ}"
                        ))
            return

        # Recurse
        for child in node.children:
            visit(child, parent_id)

    visit(tree.root_node)
    return chunks


def _parse_with_regex(content: str, file_path: str) -> List[Chunk]:
    """Fallback regex parser for Go."""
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

    # Function pattern
    func_pattern = r'func\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:(\([^)]*\)|[^{]+))?\s*\{'

    for match in re.finditer(func_pattern, content):
        name = match.group(1)
        if not _is_valid_name(name):
            continue

        params_str = match.group(2)
        returns = match.group(3)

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

        call_pattern = r'([A-Za-z_]\w*)\s*\('
        calls = list(set(re.findall(call_pattern, code)))
        calls = [c for c in calls if _is_valid_name(c) and c != name]

        sig = f"func {name}({params_str})"
        if returns:
            sig += f" {returns.strip()}"

        chunk_id = make_unique_id(f"{file_path}::function::{name}")
        chunks.append(Chunk(
            id=chunk_id, name=name, type='function', file=file_path,
            start=start_line + 1, end=end_line + 1,
            language='go', code=code, calls=calls, signature=sig
        ))

    # Method pattern (with receiver)
    method_pattern = r'func\s+\((\w+)\s+\*?(\w+)\)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:(\([^)]*\)|[^{]+))?\s*\{'

    for match in re.finditer(method_pattern, content):
        _, receiver_type, name, params_str, returns = match.groups()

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

        call_pattern = r'([A-Za-z_]\w*)\s*\('
        calls = list(set(re.findall(call_pattern, code)))
        calls = [c for c in calls if _is_valid_name(c) and c != name]

        chunk_id = make_unique_id(f"{file_path}::method::{name}")
        chunks.append(Chunk(
            id=chunk_id, name=name, type='method', file=file_path,
            start=start_line + 1, end=end_line + 1,
            language='go', code=code, calls=calls,
            parent=f"{file_path}::struct::{receiver_type}"
        ))

    # Struct/interface pattern
    type_pattern = r'type\s+([A-Za-z_]\w*)\s+(struct|interface)\s*\{'

    for match in re.finditer(type_pattern, content):
        name, typ = match.groups()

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

        chunk_id = make_unique_id(f"{file_path}::{typ}::{name}")
        chunks.append(Chunk(
            id=chunk_id, name=name, type=typ, file=file_path,
            start=start_line + 1, end=end_line + 1,
            language='go', code=code, calls=[],
            signature=f"type {name} {typ}"
        ))

    return chunks
