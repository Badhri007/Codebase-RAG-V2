"""JavaScript/TypeScript/JSX/TSX parser using tree-sitter."""
from typing import List, Dict, Optional
from chunk import Chunk

# Keywords to skip - these are NOT function/method names
SKIP_NAMES = {
    'if', 'else', 'for', 'while', 'switch', 'case', 'catch', 'try', 'finally',
    'return', 'throw', 'new', 'delete', 'typeof', 'instanceof', 'void',
    'break', 'continue', 'default', 'do', 'in', 'of', 'with',
    'async', 'await', 'yield', 'import', 'export', 'from', 'as',
    'let', 'const', 'var', 'function', 'class', 'extends', 'super', 'this',
    'true', 'false', 'null', 'undefined', 'NaN', 'Infinity',
}

# Try tree-sitter, fallback to regex
try:
    from tree_sitter import Language, Parser
    import tree_sitter_javascript as ts_js
    import tree_sitter_typescript as ts_ts
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False


def parse_javascript(content: str, file_path: str, language: str = 'javascript') -> List[Chunk]:
    """Parse JavaScript/JSX file."""
    if TREE_SITTER_AVAILABLE:
        return _parse_with_tree_sitter(content, file_path, language, 'javascript')
    return _parse_with_regex(content, file_path, language)


def parse_typescript(content: str, file_path: str, language: str = 'typescript') -> List[Chunk]:
    """Parse TypeScript/TSX file."""
    if TREE_SITTER_AVAILABLE:
        ts_lang = 'tsx' if language == 'tsx' else 'typescript'
        return _parse_with_tree_sitter(content, file_path, language, ts_lang)
    return _parse_with_regex(content, file_path, language)


def _is_valid_name(name: str) -> bool:
    """Check if name is a valid function/method name (not a keyword)."""
    return name and name not in SKIP_NAMES and not name.startswith('_')


def _parse_with_tree_sitter(content: str, file_path: str, language: str, ts_language: str) -> List[Chunk]:
    """Parse using tree-sitter for accurate AST."""
    chunks = []
    lines = content.split('\n')
    seen_ids = set()  # Track unique IDs

    # Initialize parser
    parser = Parser()
    if ts_language == 'javascript':
        parser.set_language(Language(ts_js.language(), 'javascript'))
    elif ts_language == 'typescript':
        parser.set_language(Language(ts_ts.language_typescript(), 'typescript'))
    elif ts_language == 'tsx':
        parser.set_language(Language(ts_ts.language_tsx(), 'tsx'))

    tree = parser.parse(bytes(content, 'utf8'))

    def get_text(node) -> str:
        return content[node.start_byte:node.end_byte]

    def get_code(start_line: int, end_line: int) -> str:
        return '\n'.join(lines[start_line:end_line + 1])

    def make_unique_id(base_id: str) -> str:
        """Ensure ID is unique by appending line number if needed."""
        if base_id not in seen_ids:
            seen_ids.add(base_id)
            return base_id
        # Add line number to make unique
        counter = 1
        while f"{base_id}_{counter}" in seen_ids:
            counter += 1
        unique_id = f"{base_id}_{counter}"
        seen_ids.add(unique_id)
        return unique_id

    def extract_jsdoc(start_line: int) -> Optional[str]:
        """Extract JSDoc comment before a node."""
        for i in range(start_line - 1, max(0, start_line - 10), -1):
            line = lines[i].strip()
            if line.endswith('*/'):
                for j in range(i, max(0, i - 20), -1):
                    if '/**' in lines[j]:
                        doc_lines = lines[j:i+1]
                        doc = '\n'.join(doc_lines)
                        doc = doc.replace('/**', '').replace('*/', '')
                        doc = '\n'.join(l.strip().lstrip('* ') for l in doc.split('\n'))
                        return doc.strip()
            elif line and not line.startswith('//') and not line.startswith('*'):
                break
        return None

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
                    elif func.type == 'member_expression':
                        prop = func.child_by_field_name('property')
                        if prop:
                            name = get_text(prop)
                            if _is_valid_name(name):
                                calls.add(name)
            for child in n.children:
                walk(child)
        walk(node)
        # Filter builtins
        builtins = {'console', 'log', 'error', 'warn', 'require', 'parseInt', 'parseFloat',
                    'JSON', 'stringify', 'parse', 'Array', 'Object', 'String', 'Number',
                    'Boolean', 'Promise', 'setTimeout', 'setInterval', 'fetch', 'then', 'catch'}
        return [c for c in calls if c not in builtins]

    def extract_params(node) -> List[Dict[str, str]]:
        params = []
        params_node = node.child_by_field_name('parameters')
        if params_node:
            for child in params_node.children:
                if child.type in ('identifier', 'required_parameter', 'optional_parameter'):
                    pattern = child.child_by_field_name('pattern')
                    name = get_text(pattern) if pattern else get_text(child)
                    # Skip if name is a keyword or punctuation
                    if _is_valid_name(name) and name not in '(),{}[]':
                        type_node = child.child_by_field_name('type')
                        p = {'name': name}
                        if type_node:
                            p['type'] = get_text(type_node).lstrip(': ')
                        params.append(p)
        return params

    def get_return_type(node) -> Optional[str]:
        ret = node.child_by_field_name('return_type')
        if ret:
            return get_text(ret).lstrip(': ')
        return None

    def visit(node, parent_id: Optional[str] = None):
        node_type = node.type

        # Class declaration
        if node_type in ('class_declaration', 'class'):
            name_node = node.child_by_field_name('name')
            if name_node:
                name = get_text(name_node)
                if not _is_valid_name(name):
                    return

                cid = make_unique_id(f"{file_path}::class::{name}")

                # Get extends
                extends = []
                heritage = node.child_by_field_name('heritage') or node.child_by_field_name('extends_clause')
                if heritage:
                    extends.append(get_text(heritage))

                chunks.append(Chunk(
                    id=cid, name=name, type='class',
                    file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                    language=language, code=get_code(node.start_point[0], node.end_point[0]),
                    calls=extract_calls(node), imports=extends,
                    parent=parent_id, docstring=extract_jsdoc(node.start_point[0]),
                    signature=f"class {name}" + (f" extends {extends[0]}" if extends else "")
                ))

                # Visit class body
                body = node.child_by_field_name('body')
                if body:
                    for child in body.children:
                        visit(child, cid)
                return  # Don't recurse further

        # Function declaration
        elif node_type in ('function_declaration', 'function', 'generator_function_declaration'):
            name_node = node.child_by_field_name('name')
            if name_node:
                name = get_text(name_node)
                if not _is_valid_name(name):
                    # Still recurse into function body
                    for child in node.children:
                        visit(child, parent_id)
                    return

                fid = make_unique_id(f"{file_path}::function::{name}")
                params = extract_params(node)
                ret = get_return_type(node)

                params_str = ', '.join(f"{p['name']}: {p.get('type', 'any')}" for p in params)
                sig = f"function {name}({params_str})"
                if ret:
                    sig += f": {ret}"

                chunks.append(Chunk(
                    id=fid, name=name, type='function',
                    file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                    language=language, code=get_code(node.start_point[0], node.end_point[0]),
                    calls=extract_calls(node), parent=parent_id,
                    docstring=extract_jsdoc(node.start_point[0]),
                    signature=sig, params=params, returns=ret
                ))
                return  # Don't recurse further

        # Arrow function / const function
        elif node_type in ('lexical_declaration', 'variable_declaration'):
            for decl in node.children:
                if decl.type == 'variable_declarator':
                    name_node = decl.child_by_field_name('name')
                    value_node = decl.child_by_field_name('value')

                    if name_node and value_node:
                        if value_node.type in ('arrow_function', 'function', 'function_expression'):
                            name = get_text(name_node)
                            if not _is_valid_name(name):
                                continue

                            fid = make_unique_id(f"{file_path}::function::{name}")
                            params = extract_params(value_node)
                            ret = get_return_type(value_node)

                            params_str = ', '.join(f"{p['name']}: {p.get('type', 'any')}" for p in params)
                            sig = f"const {name} = ({params_str}) =>"
                            if ret:
                                sig += f": {ret}"

                            chunks.append(Chunk(
                                id=fid, name=name, type='function',
                                file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                                language=language, code=get_code(node.start_point[0], node.end_point[0]),
                                calls=extract_calls(value_node), parent=parent_id,
                                docstring=extract_jsdoc(node.start_point[0]),
                                signature=sig, params=params, returns=ret
                            ))
            return  # Don't recurse into variable declarations

        # Method definition (in class)
        elif node_type in ('method_definition', 'public_field_definition'):
            name_node = node.child_by_field_name('name')
            if name_node:
                name = get_text(name_node)
                if not _is_valid_name(name):
                    return

                mid = make_unique_id(f"{file_path}::method::{name}")
                params = extract_params(node)
                ret = get_return_type(node)

                params_str = ', '.join(f"{p['name']}: {p.get('type', 'any')}" for p in params)
                sig = f"{name}({params_str})"
                if ret:
                    sig += f": {ret}"

                chunks.append(Chunk(
                    id=mid, name=name, type='method',
                    file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                    language=language, code=get_code(node.start_point[0], node.end_point[0]),
                    calls=extract_calls(node), parent=parent_id,
                    docstring=extract_jsdoc(node.start_point[0]),
                    signature=sig, params=params, returns=ret
                ))
                return  # Don't recurse

        # Interface (TypeScript)
        elif node_type == 'interface_declaration':
            name_node = node.child_by_field_name('name')
            if name_node:
                name = get_text(name_node)
                if not _is_valid_name(name):
                    return

                iid = make_unique_id(f"{file_path}::interface::{name}")

                chunks.append(Chunk(
                    id=iid, name=name, type='interface',
                    file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                    language=language, code=get_code(node.start_point[0], node.end_point[0]),
                    calls=[], parent=parent_id,
                    docstring=extract_jsdoc(node.start_point[0]),
                    signature=f"interface {name}"
                ))
                return

        # Type alias (TypeScript)
        elif node_type == 'type_alias_declaration':
            name_node = node.child_by_field_name('name')
            if name_node:
                name = get_text(name_node)
                if not _is_valid_name(name):
                    return

                tid = make_unique_id(f"{file_path}::type::{name}")

                chunks.append(Chunk(
                    id=tid, name=name, type='type',
                    file=file_path, start=node.start_point[0] + 1, end=node.end_point[0] + 1,
                    language=language, code=get_code(node.start_point[0], node.end_point[0]),
                    calls=[], parent=parent_id,
                    signature=f"type {name}"
                ))
                return

        # Export statements - visit children
        elif node_type in ('export_statement', 'export_default_declaration'):
            for child in node.children:
                visit(child, parent_id)
            return

        # Recurse for other nodes
        for child in node.children:
            visit(child, parent_id)

    visit(tree.root_node)
    return chunks


def _parse_with_regex(content: str, file_path: str, language: str) -> List[Chunk]:
    """Fallback regex-based parser when tree-sitter unavailable."""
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

    patterns = [
        # Class
        (r'(?:export\s+)?(?:default\s+)?class\s+(\w+)(?:\s+extends\s+(\w+))?\s*\{', 'class'),
        # Named function declaration
        (r'(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)', 'function'),
        # Arrow function assigned to const/let/var
        (r'(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(([^)]*)\)\s*(?::\s*\w+)?\s*=>', 'function'),
        # Object method shorthand: methodName() { or async methodName() {
        (r'^\s*(?:async\s+)?(\w+)\s*\(([^)]*)\)\s*\{', 'method'),
    ]

    for pattern, typ in patterns:
        for match in re.finditer(pattern, content, re.MULTILINE):
            name = match.group(1)

            # Skip keywords
            if not _is_valid_name(name):
                continue

            start_pos = match.start()
            start_line = content[:start_pos].count('\n')

            # Find matching brace
            brace_pos = content.find('{', match.end() - 1)
            if brace_pos == -1:
                continue

            count, pos = 1, brace_pos + 1
            in_string, string_char = False, None

            while pos < len(content) and count > 0:
                c = content[pos]
                if c in '"\'`' and (pos == 0 or content[pos-1] != '\\'):
                    if not in_string:
                        in_string, string_char = True, c
                    elif c == string_char:
                        in_string = False
                if not in_string:
                    if c == '{': count += 1
                    elif c == '}': count -= 1
                pos += 1

            end_line = content[:pos].count('\n')
            code = '\n'.join(lines[start_line:end_line + 1])

            # Extract calls
            call_pattern = r'(\w+)\s*\('
            calls = list(set(re.findall(call_pattern, code)))
            calls = [c for c in calls if _is_valid_name(c) and c != name]

            chunk_id = make_unique_id(f"{file_path}::{typ}::{name}")

            chunks.append(Chunk(
                id=chunk_id,
                name=name, type=typ, file=file_path,
                start=start_line + 1, end=end_line + 1,
                language=language, code=code, calls=calls
            ))

    return chunks
