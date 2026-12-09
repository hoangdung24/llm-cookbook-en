#!/usr/bin/env python3
"""Convert a Jupyter notebook to Markdown for the LLM Cookbook site.

Rules:
- Markdown cells are emitted as-is.
- Code cells become fenced ```python blocks. Source is not changed.
- Cell outputs are dropped, except a following ```text block is NOT added.
- The TOC HTML block at the top of most notebooks is dropped, because
  Starlight builds its own table of contents.
"""
import json
import re
import sys


def strip_toc(text):
    # Remove a <div class="toc"> ... </div> block if it starts the cell.
    if text.lstrip().startswith('<div class="toc"'):
        end = text.find("</div>")
        if end != -1:
            return text[end + len("</div>"):].lstrip("\n")
    return text


def convert(path):
    with open(path, encoding="utf-8") as fh:
        nb = json.load(fh)

    out = []
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []))
        if cell["cell_type"] == "markdown":
            src = strip_toc(src)
            if src.strip():
                out.append(src.rstrip() + "\n")
        elif cell["cell_type"] == "code":
            if not src.strip():
                continue
            out.append("```python\n" + src.rstrip() + "\n```\n")

    text = "\n".join(out)
    # Collapse 3+ blank lines to 2.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.rstrip() + "\n"


if __name__ == "__main__":
    print(convert(sys.argv[1]), end="")
