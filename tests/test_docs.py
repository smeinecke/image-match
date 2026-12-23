"""Keep copyable documentation examples syntactically valid."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs" / "source"


def rst_python_blocks(path: Path):
    """Yield (line_number, source) for RST python code blocks."""
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() != ".. code-block:: python":
            i += 1
            continue

        directive_line = i + 1
        i += 1
        while i < len(lines):
            stripped = lines[i].strip()
            if not stripped:
                i += 1
                continue
            if lines[i][:1].isspace() and stripped.startswith(":"):
                i += 1
                continue
            break

        block = []
        base_indent = None
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                block.append("")
                i += 1
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent == 0:
                break
            if base_indent is None:
                base_indent = indent
            if indent < base_indent:
                break
            block.append(line[base_indent:])
            i += 1

        while block and not block[-1]:
            block.pop()
        if block:
            yield directive_line, "\n".join(block) + "\n"


def markdown_python_blocks(path: Path):
    """Yield (line_number, source) for fenced python blocks in Markdown."""
    lines = path.read_text(encoding="utf-8").splitlines()
    in_block = False
    start = 0
    block = []
    for lineno, line in enumerate(lines, start=1):
        marker = line.strip()
        if not in_block and marker == "```python":
            in_block = True
            start = lineno
            block = []
        elif in_block and marker == "```":
            yield start, "\n".join(block) + "\n"
            in_block = False
        elif in_block:
            block.append(line)


RST_CASES = [(path, line, source) for path in sorted(DOCS.glob("*.rst")) for line, source in rst_python_blocks(path)]
RST_IDS = [f"{path.name}:{line}" for path, line, _source in RST_CASES]
README_CASES = list(markdown_python_blocks(ROOT / "README.md"))
README_IDS = [f"README.md:{line}" for line, _source in README_CASES]


@pytest.mark.parametrize(("path", "line", "source"), RST_CASES, ids=RST_IDS)
def test_rst_python_examples_are_valid_python(path, line, source):
    try:
        ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        pytest.fail(f"{path.name}: invalid python example starting at line {line}: {exc}")


def test_rst_python_examples_exist():
    assert RST_CASES


@pytest.mark.parametrize(("line", "source"), README_CASES, ids=README_IDS)
def test_readme_python_examples_are_valid_python(line, source):
    try:
        ast.parse(source, filename="README.md")
    except SyntaxError as exc:
        pytest.fail(f"README.md: invalid python example starting at line {line}: {exc}")


def test_readme_python_examples_exist():
    assert README_CASES
