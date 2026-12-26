"""Run example scripts, documentation snippets and the classification notebook."""

import contextlib
import io
import json
from pathlib import Path
import re
import runpy
import textwrap

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def run_snippet(code, source, scope=None):
    """Use a fresh namespace per snippet and preserve state between notebook cells."""
    np.random.seed(42)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(textwrap.dedent(code), source, "exec"), {} if scope is None else scope)


def check_examples():
    scripts = sorted(p for p in (ROOT / "examples").rglob("*.py") if p.name != "__init__.py")
    for path in scripts:
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(path), run_name="__main__")

    notebook = ROOT / "examples/classification/Classification.ipynb"
    cells = [c for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    scope = {}
    for i, cell in enumerate(cells, start=1):
        run_snippet("".join(cell["source"]), f"{notebook} cell {i}", scope)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```python[ \t]*\n(.*?)^```", readme, re.M | re.S)
    for i, block in enumerate(blocks, start=1):
        run_snippet(block, f"README.md block {i}")

    count = 0
    for page in sorted((ROOT / "docs/source").rglob("*.rst")):
        chunks = re.split(r"^\.\. code-block:: python[ \t]*\n", page.read_text(encoding="utf-8"), flags=re.M)
        for i, chunk in enumerate(chunks[1:], start=1):
            body = re.split(r"\n(?=\S)", chunk, maxsplit=1)[0]
            code = re.sub(r"^(?:\s*:[a-z-]+:[^\n]*\n)+", "", body)
            run_snippet(code, f"{page} block {i}")
            count += 1
    if not all((scripts, cells, blocks, count)):
        raise RuntimeError("Missing examples or documentation snippets.")
    print(f"Checked {len(scripts)} scripts, {len(cells)} notebook cells, {len(blocks)} README blocks and {count} documentation blocks.")


if __name__ == "__main__":
    check_examples()
