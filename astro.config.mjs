// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// https://astro.build/config
export default defineConfig({
	site: 'https://llm-cookbook-en.hoangdung24.workers.dev',
	markdown: {
		// Sätteri, Astro 7's default processor, has no remark/rehype hooks, so switch
		// to unified to get remark-math + rehype-katex for KaTeX math blocks.
		processor: unified({
			remarkPlugins: [remarkMath],
			rehypePlugins: [rehypeKatex],
		}),
	},
	build: {
		// Inline all page CSS into the HTML. The stylesheet is a render-blocking
		// request on every page, so a request costs more than the bytes.
		inlineStylesheets: 'always',
	},
	integrations: [
		starlight({
			title: 'LLM Cookbook',
			description:
				'English translation of the LLM Cookbook (datawhalechina/llm-cookbook), a developer course based on the DeepLearning.AI large language model series.',
			customCss: ['./src/styles/custom.css'],
			// favicon.ico is the fallback for browsers and crawlers that ignore the
			// PNG <link> tags added in Head.astro.
			favicon: '/favicon.ico',
			components: {
				// Injects the font preload <link> into every page's <head>.
				Head: './src/components/Head.astro',
			},
			social: [
				{
					icon: 'github',
					label: 'GitHub',
					href: 'https://github.com/datawhalechina/llm-cookbook',
				},
			],
			sidebar: [
				{
					label: 'Start here',
					items: [
						{ label: 'Introduction', slug: 'introduction' },
						{ label: 'Environment setup', slug: 'environment-setup' },
					],
				},
				{
					label: 'Required courses',
					items: [
						{
							label: '1. Prompt Engineering for Developers',
							items: [{ autogenerate: { directory: 'required/1-prompt-engineering' } }],
						},
						{
							label: '2. Building Systems with the ChatGPT API',
							items: [{ autogenerate: { directory: 'required/2-chatgpt-api-systems' } }],
						},
						{
							label: '3. LangChain for LLM Application Development',
							items: [{ autogenerate: { directory: 'required/3-langchain-app-dev' } }],
						},
						{
							label: '4. LangChain: Chat with Your Data',
							items: [{ autogenerate: { directory: 'required/4-langchain-chat-data' } }],
						},
					],
				},
				{
					label: 'Elective courses',
					items: [
						{
							label: '5. Building Generative AI Apps with Gradio',
							items: [{ autogenerate: { directory: 'elective/5-gradio-apps' } }],
						},
						{
							label: '6. Evaluating and Debugging Generative AI',
							items: [{ autogenerate: { directory: 'elective/6-evaluating-debugging' } }],
						},
						{
							label: '7. Finetuning Large Language Models',
							items: [{ autogenerate: { directory: 'elective/7-finetuning-llms' } }],
						},
						{
							label: '8. Large Language Models with Semantic Search',
							items: [{ autogenerate: { directory: 'elective/8-semantic-search' } }],
						},
						{
							label: '9. Advanced Retrieval for AI with Chroma',
							items: [{ autogenerate: { directory: 'elective/9-advanced-retrieval' } }],
						},
						{
							label: '10. Building and Evaluating Advanced RAG',
							items: [{ autogenerate: { directory: 'elective/10-advanced-rag' } }],
						},
						{
							label: '11. Functions, Tools and Agents with LangChain',
							items: [{ autogenerate: { directory: 'elective/11-langchain-tools-agents' } }],
						},
						{
							label: '12. Advanced Prompting',
							items: [{ autogenerate: { directory: 'elective/12-advanced-prompting' } }],
						},
					],
				},
			],
		}),
		sitemap({
			// Stamp each URL with its build time so crawlers can see freshness.
			serialize(item) {
				return { ...item, lastmod: new Date().toISOString() };
			},
		}),
	],
});
