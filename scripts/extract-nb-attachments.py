#!/usr/bin/env python3
"""Extract notebook cell attachments to the site's public images.

Jupyter stores images inserted into markdown cells under the cell's
"attachments" key as base64. Markdown refers to them as
`![name](attachment:name)`. Starlight cannot serve those, so write each
one to a target directory and let the caller rewrite the links.
"""
import base64
import json
import os
import sys


def extract(nb_path, out_dir):
    with open(nb_path, encoding="utf-8") as fh:
        nb = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for cell in nb.get("cells", []):
        for name, payload in (cell.get("attachments") or {}).items():
            # payload is {mime: base64str}; take the first image mime.
            for mime, data in payload.items():
                if not mime.startswith("image/"):
                    continue
                dest = os.path.join(out_dir, name)
                with open(dest, "wb") as out:
                    out.write(base64.b64decode(data))
                written.append(dest)
    return written


if __name__ == "__main__":
    nb_path, out_dir = sys.argv[1], sys.argv[2]
    for w in extract(nb_path, out_dir):
        print(w)
