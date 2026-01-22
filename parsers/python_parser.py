"""Python AST parser using built-in ast module."""
import ast
from typing import List, Dict, Optional
from chunk import Chunk


def parse_python(content: str, file_path: str) -> List[Chunk]:
    """Parse Python file into chunks with full context."""
    try:
        tree = ast.parse(content)
    except SyntaxError as e:
        print(f"  Syntax error in {file_path}: {e}")
        return []

    lines = content.split('\n')
    chunks = []
    seen_ids = set()

    def make_unique_id(base_id: str) -> str:
        """Ensure unique IDs."""
        if base_id not in seen_ids:
            seen_ids.add(base_id)
            return base_id
        counter = 1
        while f"{base_id}_{counter}" in seen_ids:
            counter += 1
        unique_id = f"{base_id}_{counter}"
        seen_ids.add(unique_id)
        return unique_id


    # Collect imports first
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ''
            for alias in node.names:
                imports.append(f"{module}.{alias.name}" if module else alias.name)

    def get_code(start: int, end: int) -> str:
        return '\n'.join(lines[start-1:end])

    def get_docstring(node) -> Optional[str]:
        return ast.get_docstring(node)

    def get_decorators(node) -> List[str]:
        decorators = []
        for dec in getattr(node, 'decorator_list', []):
            if isinstance(dec, ast.Name):
                decorators.append(dec.id)
            elif isinstance(dec, ast.Attribute):
                decorators.append(get_attr_name(dec))
            elif isinstance(dec, ast.Call):
                func = dec.func
                if isinstance(func, ast.Name):
                    decorators.append(func.id)
                elif isinstance(func, ast.Attribute):
                    decorators.append(get_attr_name(func))
        return decorators

    def get_attr_name(node: ast.Attribute) -> str:
        parts = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return '.'.join(reversed(parts))

    def get_annotation(node) -> str:
        if node is None:
            return ''
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Constant):
            return str(node.value)
        elif isinstance(node, ast.Subscript):
            return f"{get_annotation(node.value)}[{get_annotation(node.slice)}]"
        elif isinstance(node, ast.Attribute):
            return get_attr_name(node)
        elif isinstance(node, ast.Tuple):
            return ', '.join(get_annotation(e) for e in node.elts)
        elif isinstance(node, ast.BinOp):  # Union types in 3.10+
            return f"{get_annotation(node.left)} | {get_annotation(node.right)}"
        return 'Any'

    def get_params(node) -> List[Dict[str, str]]:
        params = []
        args = node.args

        # Regular args
        for arg in args.args:
            p = {'name': arg.arg}
            if arg.annotation:
                p['type'] = get_annotation(arg.annotation)
            params.append(p)

        # *args
        if args.vararg:
            p = {'name': f'*{args.vararg.arg}'}
            if args.vararg.annotation:
                p['type'] = get_annotation(args.vararg.annotation)
            params.append(p)

        # **kwargs
        if args.kwarg:
            p = {'name': f'**{args.kwarg.arg}'}
            if args.kwarg.annotation:
                p['type'] = get_annotation(args.kwarg.annotation)
            params.append(p)

        return params

    def get_signature(node, name: str) -> str:
        params = get_params(node)
        params_str = ', '.join(
            f"{p['name']}: {p['type']}" if 'type' in p else p['name']
            for p in params
        )
        ret = get_annotation(node.returns) if node.returns else ''
        if ret:
            return f"{name}({params_str}) -> {ret}"
        return f"{name}({params_str})"

    def extract_calls(node) -> List[str]:
        calls = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    calls.add(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    calls.add(child.func.attr)
        # Filter out builtins
        builtins = {'print', 'len', 'str', 'int', 'float', 'list', 'dict', 'set',
                    'tuple', 'range', 'enumerate', 'zip', 'map', 'filter', 'sorted',
                    'isinstance', 'hasattr', 'getattr', 'setattr', 'type', 'super'}
        return [c for c in calls if c not in builtins]

    def visit(node, parent_id: Optional[str] = None):
        if isinstance(node, ast.ClassDef):
            cid = make_unique_id(f"{file_path}::class::{node.name}")
            bases = []
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bases.append(base.id)
                elif isinstance(base, ast.Attribute):
                    bases.append(get_attr_name(base))

            chunks.append(Chunk(
                id=cid, name=node.name, type='class',
                file=file_path, start=node.lineno, end=node.end_lineno or node.lineno,
                language='python', code=get_code(node.lineno, node.end_lineno),
                calls=extract_calls(node), imports=bases,
                parent=parent_id, docstring=get_docstring(node),
                signature=f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}",
                decorators=get_decorators(node)
            ))

            # Visit methods
            for child in ast.iter_child_nodes(node):
                visit(child, cid)

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_method = parent_id is not None
            typ = 'method' if is_method else 'function'
            fid = make_unique_id(f"{file_path}::{typ}::{node.name}")

            prefix = 'async ' if isinstance(node, ast.AsyncFunctionDef) else ''
            sig = prefix + get_signature(node, node.name)

            chunks.append(Chunk(
                id=fid, name=node.name, type=typ,
                file=file_path, start=node.lineno, end=node.end_lineno or node.lineno,
                language='python', code=get_code(node.lineno, node.end_lineno),
                calls=extract_calls(node), imports=imports if not parent_id else [],
                parent=parent_id, docstring=get_docstring(node),
                signature=sig, decorators=get_decorators(node),
                params=get_params(node),
                returns=get_annotation(node.returns) if node.returns else None
            ))

        elif isinstance(node, ast.Module):
            for child in ast.iter_child_nodes(node):
                visit(child, None)

    visit(tree)
    return chunks
