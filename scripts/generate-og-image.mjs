// Generates the Open Graph share image at public/og-image.png (1200x630).
// Run with: node scripts/generate-og-image.mjs
import sharp from 'sharp';

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#0f172a"/>
      <stop offset="1" stop-color="#1e3a5f"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="630" fill="url(#bg)"/>
  <g fill="none" stroke="#38bdf8" stroke-width="3" opacity="0.35">
    <circle cx="1050" cy="120" r="70"/>
    <circle cx="1120" cy="470" r="110"/>
    <circle cx="180" cy="560" r="90"/>
  </g>
  <text x="90" y="250" font-family="Helvetica, Arial, sans-serif" font-size="76" font-weight="700" fill="#f8fafc">LLM Cookbook</text>
  <text x="90" y="330" font-family="Helvetica, Arial, sans-serif" font-size="42" fill="#7dd3fc">Build LLM apps from the ground up</text>
  <text x="90" y="430" font-family="Helvetica, Arial, sans-serif" font-size="28" fill="#cbd5e1">Prompts &#183; ChatGPT systems &#183; LangChain &#183; RAG &#183; Fine-tuning</text>
  <text x="90" y="560" font-family="Helvetica, Arial, sans-serif" font-size="24" fill="#94a3b8">English translation of datawhalechina/llm-cookbook</text>
</svg>`;

await sharp(Buffer.from(svg)).png().toFile('public/og-image.png');
console.log('Wrote public/og-image.png');
