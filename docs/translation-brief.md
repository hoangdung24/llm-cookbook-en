# Translation brief (internal, for contributor agents)

This file tells a contributor agent how to turn one Chinese source chapter from
`.source/` into one published English chapter under `src/content/docs/`. Follow
it exactly. Do not skip steps.

## What this site is

An English translation of the LLM Cookbook (`datawhalechina/llm-cookbook`), a
developer course built from Andrew Ng's DeepLearning.AI large language model
series. The site is Astro + Starlight, deployed to Cloudflare Workers.

## Voice and register

Write for a reader outside the field who knows basic Python. Apply the
`simple-english` skill to all prose you write: short sentences, active voice,
simple tenses, one word for one meaning, no em-dashes, no semicolons. Answer
first. State the fact, not its importance. This is the default (Plain) mode of
that skill; do not use Strict vocabulary mode.

## Hard rules

1. Translate all Chinese prose into simple English.
2. Keep every code block exactly as it is. Do not rename variables, do not
   change strings that are part of a prompt example, do not reformat.
3. Translate Chinese comments inside code blocks into English. Keep the code
   semantics identical.
4. Keep Chinese example strings inside code verbatim. Add a short English
   gloss in parentheses the first time each one appears.
5. Keep product names, API names, model names, flags, file paths, and numbers
   exactly as they are.
6. Keep every image reference, but rewrite its path to the published path
   (see "Images").
7. Keep reference citations and source links. Translate the surrounding label
   only if it is prose.
8. Do not add content that is not in the source. Do not remove source content.
   A "WIP" or "to be confirmed" note in the source stays, translated.

## Output file

- One source file becomes one output file.
- Output path: `src/content/docs/<course-dir>/<slug>.md`.
- The `<course-dir>` value is given to you by the dispatching agent.
- The `<slug>` is a short lowercase hyphenated English name, for example
  `01-introduction.md`, `02-guidelines.md`, `03-iterative.md`.
- Every output file starts with frontmatter:

```md
---
title: "<English title>"
description: "<one sentence, at most 25 words, in simple English>"
---
```

- `title` is the English chapter title. Keep the chapter number if the source
  has one, for example `"Chapter 1: Introduction"`.
- `description` explains what the chapter covers. Write it yourself.

## Images

Source files reference images in two ways:

- `../figures/C1/Temperature.jpg`, `figures/C0/openai-choose.png`, and similar
  (used by `docs/` chapters).
- `images/3-1.png` (used by elective `content/` chapters).

All images are now published under `/images/`. Rewrite each source path:

- `../figures/C1/Temperature.jpg` becomes `/images/docs/C1/Temperature.jpg`
- `figures/C0/openai-choose.png` becomes `/images/docs/C0/openai-choose.png`
- `images/3-1.png` in elective course 8 (semantic search) becomes
  `/images/elective-8/3-1.png`.

The dispatching agent tells you the base directory for your course images when
it applies. If an image path does not resolve under `/images/`, keep the
filename and ask the dispatching agent.

Keep the `<img>` tag, its `width`, and its `alt`. Translate the `alt` text into
English only when it is Chinese prose.

## Markdown and math

- Keep heading levels. Translate heading text.
- Keep KaTeX math (`$...$`, `$$...$$`) unchanged.
- Keep HTML blocks such as `<p align="center">` as they are.
- Starlight renders standard Markdown. Do not use MDX components.

## Naming and links

- Internal links between chapters: use absolute site paths, for example
  `/required/1-prompt-engineering/02-guidelines`. The dispatching agent gives
  you the exact slug list when a chapter links to another.
- External links stay as they are.

## Definition of done

- The output file exists at the given path.
- It has valid frontmatter with `title` and `description`.
- No Chinese characters remain in prose. Chinese that stays only as
  code-example strings is allowed and has an English gloss.
- Every code block is byte-identical to the source except translated comments.
- The file builds with no Markdown error.

## Report back

Return a short receipt: output path, source path, chapter count, and any image
path you could not resolve.
