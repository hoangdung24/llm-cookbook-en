#!/usr/bin/env python3
"""Extract notebook attachments with stable, ordered names.

Notebooks insert images into markdown cells and refer to them as
`![name](attachment:name)`. The name can repeat across cells with different
content (`image.png` many times), so this script names every attachment by
course and a running index instead: `<chapter>-<index>.<ext>`. The order
matches the order of `attachment:` references in the notebook source, so a
translated doc can be fixed reference by reference.

Writes:
  public/images/nb/<course-slug>/<chapter>-<index>.<ext>
  .source/attachment-manifest.json  list of {nb, course, chapter, index, name, out}
"""
import base64
import glob
import json
import os
import re

ROOT = "/Users/hoangdung/Desktop/projects/llm-cookbook-en"
COURSE_SLUG = {
    "必修一-Prompt Engineering For Developers": "1-prompt-engineering",
    "必修二-Building Systems with the ChatGPT API": "2-chatgpt-api-systems",
    "必修三-LangChain for LLM Application Development": "3-langchain-app-dev",
    "必修四-LangChain Chat with Your Data": "4-langchain-chat-data",
    "选修-Building Generative AI Applications with Gradio": "5-gradio-apps",
    "选修-Evaluating and Debugging Generative AI": "6-evaluating-debugging",
    "选修-Finetuning Large Language Models": "7-finetuning-llms",
    "选修-Large Language Models with Semantic Search": "8-semantic-search",
    "选修-Advanced Retrieval for AI with Chroma": "9-advanced-retrieval",
    "选修-Building and Evaluating Advanced RAG Applications": "10-advanced-rag",
    "选修-Functions, Tools and Agents with LangChain": "11-langchain-tools-agents",
    "选修-Advanced Prompting": "12-advanced-prompting",
    "必修四-LangChain Chat with Your Data": "4-langchain-chat-data",
}

MIME_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
    "image/svg+xml": "svg",
}

manifest = []

for nb in sorted(glob.glob(os.path.join(ROOT, ".source/content/**/*.ipynb"), recursive=True)):
    if "Notion_DB" in nb:
        continue
    rel = os.path.relpath(nb, os.path.join(ROOT, ".source/content"))
    course_dir = rel.split(os.sep)[0]
    slug = COURSE_SLUG.get(course_dir)
    if not slug:
        continue
    chapter = os.path.basename(rel).split(".")[0].strip()
    chapter = re.sub(r"[^0-9A-Za-z]+", "-", chapter).strip("-") or "ch"
    with open(nb, encoding="utf-8") as fh:
        data = json.load(fh)
    out_dir = os.path.join(ROOT, "public/images/nb", slug)
    os.makedirs(out_dir, exist_ok=True)
    idx = 0
    for ci, cell in enumerate(data.get("cells", [])):
        atts = cell.get("attachments") or {}
        if not atts:
            continue
        # Attachments map name -> {mime: b64}; keep the order the cell uses.
        src_text = "".join(cell.get("source", []))
        order = re.findall(r"attachment:([^\s)\"']+)", src_text)
        names = order if order else list(atts.keys())
        for name in names:
            payload = atts.get(name)
            if not payload:
                continue
            idx += 1
            mime = next(iter(payload))
            ext = MIME_EXT.get(mime, "png")
            out_name = f"{chapter}-{idx}.{ext}"
            with open(os.path.join(out_dir, out_name), "wb") as out:
                out.write(base64.b64decode(payload[mime]))
            manifest.append({
                "nb": rel,
                "course": slug,
                "chapter": chapter,
                "cell": ci,
                "index": idx,
                "name": name,
                "out": f"/images/nb/{slug}/{out_name}",
            })

with open(os.path.join(ROOT, ".source/attachment-manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, ensure_ascii=False, indent=2)
print(f"wrote {len(manifest)} attachments")
