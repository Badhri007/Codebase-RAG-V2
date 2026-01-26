"""Generic parser for unsupported languages."""

import re
from typing import List
from chunk import Chunk
from config import CHUNK_SIZE
from .utils import ParserUtils

SKIP_NAMES = {
    'if', 'else', 'elif', 'for', 'while', 'switch', 'case', 'catch', 'try',
    'finally', 'return', 'throw', 'new', 'delete', 'typeof', 'instanceof',
    'break', 'continue', 'default', 'do', 'in', 'of', 'with', 'as',
    'async', 'await', 'yield', 'import', 'export', 'from', 'package',
    'let', 'const', 'var', 'function', 'class', 'extends', 'super', 'this',
    'true', 'false', 'null', 'undefined', 'nil', 'none', 'None', 'True', 'False',
    'void', 'int', 'float', 'double', 'string', 'bool', 'boolean', 'char',
    'public', 'private', 'protected', 'static', 'final', 'abstract', 'virtual',
}


def parse_generic(content: str, file_path: str, language: str) -> List[Chunk]:
    """Fallback parser for unsupported languages."""
    lines = ParserUtils.split_lines(content)
    make_unique_id = ParserUtils.make_id_generator()
    chunks = []

    boundaries = _find_boundaries(lines, language)

    if boundaries and len(boundaries) > 1:
        for i in range(len(boundaries) - 1):
            start, end = boundaries[i], boundaries[i + 1]
            code = '\n'.join(lines[start:end])

            if len(code.strip()) < 50:
                continue

            name = _extract_name(lines[start], language)
            if not name or name.lower() in SKIP_NAMES:
                name = f"block_L{start + 1}"

            chunk_id = make_unique_id(f"{file_path}::block::{name}")

            chunks.append(Chunk(
                id=chunk_id, name=name, type='block',
                file=file_path, start=start + 1, end=end,
                language=language, code=code,
                calls=_extract_simple_calls(code)
            ))
    else:
        chunks = _chunk_by_size(content, file_path, language, lines, make_unique_id)

    return chunks


def _find_boundaries(lines: List[str], language: str) -> List[int]:
    """Find logical code boundaries."""
    boundaries = [0]

    patterns = {
        'ruby': [r'^def\s+\w+', r'^class\s+\w+', r'^module\s+\w+'],
        'rust': [r'^fn\s+\w+', r'^impl\s+', r'^struct\s+\w+', r'^enum\s+\w+', r'^trait\s+\w+'],
        'cpp': [r'^\w+.*\w+\s*\([^)]*\)\s*\{?$', r'^class\s+\w+', r'^struct\s+\w+'],
        'c': [r'^\w+.*\w+\s*\([^)]*\)\s*\{?$', r'^struct\s+\w+', r'^typedef\s+'],
        'csharp': [r'(?:public|private|protected).*\w+\s*\(', r'^class\s+\w+', r'^interface\s+\w+'],
        'php': [r'^function\s+\w+', r'^class\s+\w+', r'^interface\s+\w+'],
        'swift': [r'^func\s+\w+', r'^class\s+\w+', r'^struct\s+\w+', r'^protocol\s+\w+'],
        'kotlin': [r'^fun\s+\w+', r'^class\s+\w+', r'^interface\s+\w+', r'^object\s+\w+'],
    }

    lang_patterns = patterns.get(language, [])

    generic_patterns = [
        r'^(?:async\s+)?(?:def|function|func|fn|sub)\s+[a-zA-Z_]\w*',
        r'^(?:class|struct|interface|trait|impl)\s+[a-zA-Z_]\w*',
    ]

    all_patterns = lang_patterns + generic_patterns

    for i, line in enumerate(lines):
        stripped = line.strip()
        for pattern in all_patterns:
            if re.match(pattern, stripped, re.IGNORECASE):
                if i > 0 and i not in boundaries:
                    boundaries.append(i)
                break

    boundaries.append(len(lines))
    return boundaries


def _extract_name(line: str, language: str) -> str:
    """Extract name from definition line."""
    patterns = [
        r'(?:async\s+)?(?:def|function|func|fn)\s+([a-zA-Z_]\w*)',
        r'(?:class|struct|interface|trait)\s+([a-zA-Z_]\w*)',
    ]

    for pattern in patterns:
        match = re.search(pattern, line, re.IGNORECASE)
        if match:
            return match.group(1)

    return ""


def _extract_simple_calls(code: str) -> List[str]:
    """Extract function calls."""
    pattern = r'([a-zA-Z_]\w*)\s*\('
    matches = re.findall(pattern, code)
    calls = [m for m in set(matches) if m and len(m) >= 2 and m not in SKIP_NAMES]
    return calls[:20]


def _chunk_by_size(content: str, file_path: str, language: str,
                   lines: List[str], make_unique_id) -> List[Chunk]:
    """Split into fixed-size chunks."""
    chunks = []
    i = 0

    while i < len(lines):
        chunk_lines = []
        size = 0
        start = i

        while i < len(lines) and size < CHUNK_SIZE:
            chunk_lines.append(lines[i])
            size += len(lines[i]) + 1
            i += 1

        if chunk_lines:
            code = '\n'.join(chunk_lines)
            if len(code.strip()) >= 50:
                chunk_id = make_unique_id(f"{file_path}::block::L{start + 1}")
                chunks.append(Chunk(
                    id=chunk_id, name=f"block_L{start + 1}", type='block',
                    file=file_path, start=start + 1, end=i,
                    language=language, code=code,
                    calls=_extract_simple_calls(code)
                ))

        overlap_lines = min(5, len(chunk_lines) // 4)
        i -= overlap_lines
        if i <= start:
            i = start + len(chunk_lines)

    return chunks
