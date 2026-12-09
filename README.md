# LLM Cookbook (English Translation)

An English translation of [LLM Cookbook](https://github.com/datawhalechina/llm-cookbook),
a developer course built from Andrew Ng's DeepLearning.AI large language model
series. [Datawhale](https://github.com/datawhalechina) wrote the original course
in Chinese.

## Contents

The course has two levels. The required courses come first. The elective courses
extend them.

### Required courses

| # | Course | Directory |
|---|---|---|
| 1 | Prompt Engineering for Developers | [`src/content/docs/required/1-prompt-engineering`](src/content/docs/required/1-prompt-engineering) |
| 2 | Building Systems with the ChatGPT API | [`src/content/docs/required/2-chatgpt-api-systems`](src/content/docs/required/2-chatgpt-api-systems) |
| 3 | LangChain for LLM Application Development | [`src/content/docs/required/3-langchain-app-dev`](src/content/docs/required/3-langchain-app-dev) |
| 4 | LangChain: Chat with Your Data | [`src/content/docs/required/4-langchain-chat-data`](src/content/docs/required/4-langchain-chat-data) |

### Elective courses

| # | Course | Directory |
|---|---|---|
| 5 | Building Generative AI Apps with Gradio | [`src/content/docs/elective/5-gradio-apps`](src/content/docs/elective/5-gradio-apps) |
| 6 | Evaluating and Debugging Generative AI | [`src/content/docs/elective/6-evaluating-debugging`](src/content/docs/elective/6-evaluating-debugging) |
| 7 | Finetuning Large Language Models | [`src/content/docs/elective/7-finetuning-llms`](src/content/docs/elective/7-finetuning-llms) |
| 8 | Large Language Models with Semantic Search | [`src/content/docs/elective/8-semantic-search`](src/content/docs/elective/8-semantic-search) |
| 9 | Advanced Retrieval for AI with Chroma | [`src/content/docs/elective/9-advanced-retrieval`](src/content/docs/elective/9-advanced-retrieval) |
| 10 | Building and Evaluating Advanced RAG | [`src/content/docs/elective/10-advanced-rag`](src/content/docs/elective/10-advanced-rag) |
| 11 | Functions, Tools and Agents with LangChain | [`src/content/docs/elective/11-langchain-tools-agents`](src/content/docs/elective/11-langchain-tools-agents) |
| 12 | Advanced Prompting | [`src/content/docs/elective/12-advanced-prompting`](src/content/docs/elective/12-advanced-prompting) |

## Website

The site uses [Astro](https://astro.build) with
[Starlight](https://starlight.astro.build). It deploys to Cloudflare Workers as
static assets.

```bash
npm install
npm run dev       # local dev server
npm run build     # build to dist/
npm run preview   # preview the build
npm run deploy    # build and deploy to Cloudflare
```

## How the translation was made

- All prose was translated from Chinese into simple English.
- Code blocks stay unchanged from the original. Chinese comments inside code
  were translated into English.
- Chinese example strings inside code stay verbatim, with an English gloss in
  parentheses on first use.
- Jupyter notebooks in the source repo were converted to Markdown by
  [`scripts/nb-to-md.py`](scripts/nb-to-md.py). Code cells keep their source;
  cell outputs are dropped.
- Reference citations stay verbatim, including Chinese-language sources.
- An AI produced the translation.

## Repository layout

- `src/content/docs/` — the translated chapters that publish as pages.
- `public/images/` — figures used by the chapters.
- `scripts/` — build helpers, including the notebook converter and the service
  worker build.
- `wrangler.jsonc` — Cloudflare Workers configuration.

## Licence

The original LLM Cookbook is licensed under CC BY-NC-SA 4.0. This translation
follows the same licence. The course content comes from the DeepLearning.AI
courses by Andrew Ng and OpenAI.
