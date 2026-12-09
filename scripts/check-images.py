#!/usr/bin/env python3
"""Check that every image reference in the docs resolves to a file in public/.

Prints one line per broken reference: <doc>: <ref>
"""
import glob
import os
import re
import urllib.parse

ROOT = "/Users/hoangdung/Desktop/projects/llm-cookbook-en"
PUBLIC = os.path.join(ROOT, "public")

REF = re.compile(r'!\[[^\]]*\]\(([^)]+)\)|<img[^>]*?src="([^"]+)"')

broken = 0
for doc in sorted(glob.glob(os.path.join(ROOT, "src/content/docs/**/*.md"), recursive=True)):
    text = open(doc, encoding="utf-8").read()
    for m in REF.finditer(text):
        ref = m.group(1) or m.group(2)
        if not ref or ref.startswith(("http://", "https://", "data:")):
            continue
        path = urllib.parse.unquote(ref.split("#")[0].split("?")[0])
        if not path.startswith("/"):
            continue
        disk = os.path.join(PUBLIC, path.lstrip("/"))
        if not os.path.exists(disk):
            broken += 1
            print(f"{os.path.relpath(doc, ROOT)}: {ref}")
print(f"\nBROKEN: {broken}")
