#!/usr/bin/env node
/**
 * Convert content PNGs under public/ to WebP and rewrite their references in
 * src/content.
 *
 * Content images live under public/images/*. Favicons/og images in public/ root
 * stay PNG for browser compatibility, so the walk is limited to public/images.
 *
 * Usage:
 *   node scripts/png-to-webp.mjs          # convert + rewrite refs + delete PNGs
 *   node scripts/png-to-webp.mjs --dry    # report only, change nothing
 *
 * Quality: WebP q=90. Screenshots and diagrams at this setting are visually
 * indistinguishable from the source at display size, and land 5-10x smaller.
 */
import { readFileSync, writeFileSync, readdirSync, statSync, unlinkSync, existsSync } from 'node:fs';
import { join, relative, extname } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const ROOT = join(fileURLToPath(new URL('.', import.meta.url)), '..');
const IMAGES = join(ROOT, 'public', 'images');
const CONTENT = join(ROOT, 'src', 'content');
const QUALITY = 90;
const DRY = process.argv.includes('--dry');

/** Every .png under public/images. */
function walk(dir) {
	const out = [];
	for (const entry of readdirSync(dir)) {
		const full = join(dir, entry);
		if (statSync(full).isDirectory()) out.push(...walk(full));
		else if (extname(entry).toLowerCase() === '.png') out.push(full);
	}
	return out;
}

async function convert(pngPath) {
	const webpPath = pngPath.replace(/\.png$/i, '.webp');
	const before = statSync(pngPath).size;
	await sharp(pngPath).webp({ quality: QUALITY, effort: 6 }).toFile(webpPath);
	const after = statSync(webpPath).size;
	if (!DRY) unlinkSync(pngPath);
	return { before, after };
}

/** Collect every .md file under src/content. */
function walkMd(dir) {
	const out = [];
	for (const entry of readdirSync(dir)) {
		const full = join(dir, entry);
		if (statSync(full).isDirectory()) out.push(...walkMd(full));
		else if (extname(entry).toLowerCase() === '.md') out.push(full);
	}
	return out;
}

/** Rewrite /images/...png -> .webp, keeping URL-encoding and case as written. */
function rewriteRefs() {
	let files = 0;
	let refs = 0;
	for (const md of walkMd(CONTENT)) {
		const text = readFileSync(md, 'utf8');
		const next = text.replace(/(\/images\/[^)"'\s]+?)\.png/gi, '$1.webp');
		if (next !== text) {
			files += 1;
			refs += (text.match(/(\/images\/[^)"'\s]+?)\.png/gi) || []).length;
			if (!DRY) writeFileSync(md, next);
		}
	}
	return { files, refs };
}

const pngs = walk(IMAGES);
let before = 0;
let after = 0;
let failed = 0;
for (const png of pngs) {
	try {
		const sizes = await convert(png);
		before += sizes.before;
		after += sizes.after;
	} catch (err) {
		failed += 1;
		console.error(`FAIL ${relative(ROOT, png)}: ${err.message}`);
	}
}
const { files, refs } = rewriteRefs();

const mb = (n) => (n / 1024 / 1024).toFixed(1);
console.log(`${DRY ? '[dry run] ' : ''}converted ${pngs.length - failed}/${pngs.length} PNG -> WebP`);
console.log(`  size: ${mb(before)}MB -> ${mb(after)}MB (${(100 - (after / before) * 100).toFixed(0)}% smaller)`);
console.log(`  refs: ${refs} in ${files} markdown files`);
if (failed) console.log(`  failed: ${failed}`);
