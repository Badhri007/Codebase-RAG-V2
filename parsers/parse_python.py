"""Python parser using built-in ast module."""

import ast
from typing import List, Dict, Optional
from chunk import Chunk
from .utils import ParserUtils


def parse_python(content: str, file_path: str) -> List[Chunk]:
    """Parse Python file using built-in ast module."""
    try:
        tree = ast.parse(content)
    except SyntaxError as e:
        print(f"  Syntax error in {file_path}: {e}")
        return []

    lines = ParserUtils.split_lines(content)
    chunks = []
    make_unique_id = ParserUtils.make_id_generator()

    # Collect imports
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
        return ParserUtils.get_code_range(lines, start - 1, end - 1)

    def get_docstring(node) -> Optional[str]:
        return ast.get_docstring(node)

    def get_decorators(node) -> List[str]:
        decorators = []
        for dec in getattr(node, 'decorator_list', []):
            if isinstance(dec, ast.Name):
                decorators.append(dec.id)
            elif isinstance(dec, ast.Attribute):
                decorators.append(_get_attr_name(dec))
            elif isinstance(dec, ast.Call):
                func = dec.func
                if isinstance(func, ast.Name):
                    decorators.append(func.id)
                elif isinstance(func, ast.Attribute):
                    decorators.append(_get_attr_name(func))
        return decorators

    def _get_attr_name(node: ast.Attribute) -> str:
        parts = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return '.'.join(reversed(parts))

    def _get_annotation(node) -> str:
        if node is None:
            return ''
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Constant):
            return str(node.value)
        elif isinstance(node, ast.Subscript):
            return f"{_get_annotation(node.value)}[{_get_annotation(node.slice)}]"
        elif isinstance(node, ast.Attribute):
            return _get_attr_name(node)
        elif isinstance(node, ast.Tuple):
            return ', '.join(_get_annotation(e) for e in node.elts)
        elif isinstance(node, ast.BinOp):
            return f"{_get_annotation(node.left)} | {_get_annotation(node.right)}"
        return 'Any'

    def _get_params(node) -> List[Dict[str, str]]:
        params = []
        args = node.args

        for arg in args.args:
            p = {'name': arg.arg}
            if arg.annotation:
                p['type'] = _get_annotation(arg.annotation)
            params.append(p)

        if args.vararg:
            p = {'name': f'*{args.vararg.arg}'}
            if args.vararg.annotation:
                p['type'] = _get_annotation(args.vararg.annotation)
            params.append(p)

        if args.kwarg:
            p = {'name': f'**{args.kwarg.arg}'}
            if args.kwarg.annotation:
                p['type'] = _get_annotation(args.kwarg.annotation)
            params.append(p)

        return params

    def _get_signature(node, name: str) -> str:
        params = _get_params(node)
        params_str = ', '.join(
            f"{p['name']}: {p['type']}" if 'type' in p else p['name']
            for p in params
        )
        ret = _get_annotation(node.returns) if node.returns else ''
        if ret:
            return f"{name}({params_str}) -> {ret}"
        return f"{name}({params_str})"

    def _extract_calls(node) -> List[str]:
        calls = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    calls.add(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    calls.add(child.func.attr)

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
                    bases.append(_get_attr_name(base))

            chunks.append(Chunk(
                id=cid, name=node.name, type='class',
                file=file_path, start=node.lineno, end=node.end_lineno or node.lineno,
                language='python', code=get_code(node.lineno, node.end_lineno),
                calls=_extract_calls(node), imports=bases,
                parent=parent_id, docstring=get_docstring(node),
                signature=f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}",
                decorators=get_decorators(node)
            ))

            for child in ast.iter_child_nodes(node):
                visit(child, cid)

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_method = parent_id is not None
            typ = 'method' if is_method else 'function'
            fid = make_unique_id(f"{file_path}::{typ}::{node.name}")

            prefix = 'async ' if isinstance(node, ast.AsyncFunctionDef) else ''
            sig = prefix + _get_signature(node, node.name)

            chunks.append(Chunk(
                id=fid, name=node.name, type=typ,
                file=file_path, start=node.lineno, end=node.end_lineno or node.lineno,
                language='python', code=get_code(node.lineno, node.end_lineno),
                calls=_extract_calls(node), imports=imports if not parent_id else [],
                parent=parent_id, docstring=get_docstring(node),
                signature=sig, decorators=get_decorators(node),
                params=_get_params(node),
                returns=_get_annotation(node.returns) if node.returns else None
            ))

        elif isinstance(node, ast.Module):
            for child in ast.iter_child_nodes(node):
                visit(child, None)

    visit(tree)
    return chunks
