// Capture the raw images behind the store screenshots, fully offline: small
// neutral pages from a local server, run through the REAL built extension.
// No live site, so no bot walls, no consent banners and no dated headlines.
//
// Prereqs: `npm run build`. Then, from the repo root:
//   node store_assets/src/capture-offline.mjs
// Writes store_assets/src/raw/*.png (git-ignored); compose.mjs renders the final
// images from them. As root (containers), set CI=1 to run Chrome without its sandbox.
import {readFile, writeFile, mkdtemp, cp, mkdir} from 'node:fs/promises';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {join, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import puppeteer from 'puppeteer';

const SRC = dirname(fileURLToPath(import.meta.url));
const REPO = join(SRC, '..', '..');
const OUT = join(SRC, 'raw');
await mkdir(OUT, {recursive: true});
await mkdir(join(SRC, 'final', 'icons'), {recursive: true});
await cp(join(SRC, '..', 'icons', 'alif_512.png'), join(SRC, 'final', 'icons', 'alif_512.png'));

const HEADLINE = 'علماء يكتشفون كوكبا جديدا خارج المجموعة الشمسية';
const PASTE_TEXT = 'القراءة اليومية تحسن الذاكرة وتساعد على النوم. يجلس الأطفال في المكتبة ويقرؤون القصص.';

/** The pages to capture, by path. Noto Kufi Arabic comes from Google Fonts. */
const PAGES = {
    '/headline': `<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Noto+Kufi+Arabic:wght@700&display=block" rel="stylesheet">
<style>body{margin:0;background:#fff}
h1{font:700 50px/1.75 'Noto Kufi Arabic',sans-serif;color:#0f172a;margin:0;padding:26px 14px;width:616px;box-sizing:border-box}</style>
<h1 id="target">${HEADLINE}</h1></html>`,
    // Shown large in screenshot 2: chosen and proofread, since the model still
    // gets some case endings wrong.
    '/article': `<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Noto+Naskh+Arabic:wght@400;700&display=block" rel="stylesheet">
<style>body{margin:0;background:#fff;color:#14213d;font:400 25px/2 'Noto Naskh Arabic',serif}
main{padding:22px 56px}h1{font-size:40px;line-height:1.6;margin:0 0 10px;color:#0b1533}
h2{font-size:30px;line-height:1.6;margin:0 0 6px;color:#0b1533}p{margin:0 0 14px}#lens{padding:6px 0}</style>
<main><h1>فوائد القراءة اليومية</h1>
<p>القراءة اليومية تحسن الذاكرة وتساعد على النوم. يجلس الأطفال في المكتبة ويقرؤون القصص.</p>
<p>يقرأ كثير من الناس في الصباح قبل العمل، ويقرأ آخرون في المساء قبل النوم.</p>
<p id="lens">ومع مرور الوقت تصبح القراءة جزءا من الحياة اليومية، ويشعر القارئ بالراحة والهدوء.</p>
<h2>لماذا نقرأ كل يوم؟</h2>
<p>في المكتبة كتب كثيرة عن التاريخ والعلوم والسفر، ويجد كل قارئ ما يناسبه.</p>
</main></html>`,
};

const server = createServer((req, res) => {
    const html = PAGES[new URL(req.url, 'http://x').pathname];
    res.statusCode = html ? 200 : 404;
    res.setHeader('content-type', 'text/html; charset=utf-8');
    res.end(html ?? '');
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const origin = `http://127.0.0.1:${server.address().port}`;

// The shipped manifest has only activeTab, which needs a real click.
const extDir = await mkdtemp(join(tmpdir(), 'tashkeel-store-'));
await cp(join(REPO, 'dist'), extDir, {recursive: true});
const manifest = JSON.parse(await readFile(join(extDir, 'manifest.json'), 'utf8'));
manifest.host_permissions = [`${origin}/*`];
await writeFile(join(extDir, 'manifest.json'), JSON.stringify(manifest));

const browser = await puppeteer.launch({
    headless: true,
    args: [`--disable-extensions-except=${extDir}`, `--load-extension=${extDir}`,
        '--font-render-hinting=none', ...(process.env.CI ? ['--no-sandbox'] : [])],
});
const swTarget = await browser.waitForTarget(
    t => t.type() === 'service_worker' && t.url().includes('background.js'), {timeout: 30000});
const sw = await swTarget.worker();
const MARK = '[\\u064B-\\u0652]';

/**
 * Open one of PAGES and wait for its web fonts.
 * @param {string} path
 * @param {{width: number, height: number, deviceScaleFactor: number}} viewport
 * @returns {Promise<import('puppeteer').Page>}
 */
async function open(path, viewport) {
    const page = await browser.newPage();
    await page.setViewport(viewport);
    await page.goto(origin + path, {waitUntil: 'networkidle0', timeout: 30000});
    await page.evaluate(() => document.fonts.ready);
    return page;
}

/**
 * Run the extension's own whole-page action and wait until it has finished.
 * @param {import('puppeteer').Page} page
 */
async function run(page) {
    await sw.evaluate(async (url) => {
        const [tab] = await chrome.tabs.query({url});
        await globalThis.__tashkeelInvokeWholePage(tab);
    }, page.url());
    await page.waitForFunction((mark, busy) =>
        new RegExp(mark).test(document.body.innerText) && !document.documentElement.hasAttribute(busy),
    {timeout: 60000}, MARK, 'data-tashkeel-busy');
    await new Promise(r => setTimeout(r, 300)); // repaint
}

/** Print what the image shows: proofread it, the model is not perfect. */
const report = async (page, selector) =>
    console.log(await page.$eval(selector, el => el.value ?? el.innerText));

{
    const page = await open('/headline', {width: 700, height: 500, deviceScaleFactor: 3});
    const target = await page.$('#target');
    await target.screenshot({path: join(OUT, 'headline-before.png')});
    await run(page);
    await target.screenshot({path: join(OUT, 'headline-after.png')});
    await report(page, '#target');
    await page.close();
}
{
    const page = await open('/article', {width: 900, height: 620, deviceScaleFactor: 3});
    await page.screenshot({path: join(OUT, 'article-before.png')});
    await run(page);
    await page.screenshot({path: join(OUT, 'article-after.png')});
    // The magnifier: the same paragraph, narrow enough to fill a circle.
    await page.$eval('#lens', el => { el.style.width = '250px'; });
    await (await page.$('#lens')).screenshot({path: join(OUT, 'article-lens.png')});
    await report(page, 'main');
    await page.close();
}
{
    const page = await browser.newPage();
    await page.setViewport({width: 1100, height: 720, deviceScaleFactor: 2});
    await page.emulateMediaFeatures([{name: 'prefers-color-scheme', value: 'light'}]);
    await page.goto(sw.url().replace('background.js', 'paste.html'));
    await page.type('#input', PASTE_TEXT);
    await page.click('#run');
    await page.waitForFunction((mark) => new RegExp(mark).test(document.getElementById('output').value)
        && !document.getElementById('run').disabled, {timeout: 60000}, MARK);
    await page.evaluate(() => document.activeElement.blur());
    await page.mouse.move(0, 0);
    await page.screenshot({path: join(OUT, 'paste-after.png')});
    await report(page, '#output');
    await page.close();
}

await browser.close();
server.close();
