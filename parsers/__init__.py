"""Parser factory - routes to appropriate AST parser."""
from typing import List
from chunk import Chunk
from config import AST_LANGUAGES


def parse_file(content: str, file_path: str, language: str) -> List[Chunk]:
    """
    Parse file using appropriate AST parser.
    Returns list of Chunk objects with full context.
    """
    if not content.strip():
        return []

    try:
        if language == 'python':
            from .python_parser import parse_python
            return parse_python(content, file_path)

        elif language in ('javascript', 'jsx'):
            from .javascript_parser import parse_javascript
            return parse_javascript(content, file_path, language)

        elif language in ('typescript', 'tsx'):
            from .javascript_parser import parse_typescript
            return parse_typescript(content, file_path, language)

        elif language == 'java':
            from .java_parser import parse_java
            return parse_java(content, file_path)

        elif language == 'go':
            from .go_parser import parse_go
            return parse_go(content, file_path)

        else:
            from .generic_parser import parse_generic
            return parse_generic(content, file_path, language)

    except Exception as e:
        print(f"  Parse error in {file_path}: {e}")
        from .generic_parser import parse_generic
        return parse_generic(content, file_path, language)
