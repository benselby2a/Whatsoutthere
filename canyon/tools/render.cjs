// Render the canyon page to a PNG with headless Chromium (software WebGL is fine).
// usage: node canyon/tools/render.cjs out.png ["query=string"] [dpr] [width] [height]
//   e.g. node canyon/tools/render.cjs frame.png "seed=0x2C0FFEE&elev=30" 2
// Needs Node and the `playwright` package with a Chromium browser.
const http = require('http'), fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const ROOT = path.join(__dirname, '..');
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.png': 'image/png', '.jpg': 'image/jpeg' };
const [out = 'frame.png', query = '', dprArg = '1', wArg = '1600', hArg = '900'] = process.argv.slice(2);

const server = http.createServer((req, res) => {
  const p = path.join(ROOT, decodeURIComponent(req.url.split('?')[0]));
  if (!p.startsWith(ROOT) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(p)] || 'application/octet-stream' });
  fs.createReadStream(p).pipe(res);
});

server.listen(0, async () => {
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  try {
    const page = await browser.newPage({ viewport: { width: +wArg, height: +hArg }, deviceScaleFactor: +dprArg });
    page.on('console', (m) => console.log('[page]', m.type(), m.text()));
    page.on('pageerror', (e) => console.log('[pageerror]', e.message));
    await page.goto(`http://localhost:${server.address().port}/index.html?dpr=${dprArg}&${query}`);
    await page.waitForFunction(() => window.__ready === true && window.__settled !== false, null, { timeout: 590000 });   // settled: refinement done
    console.log('info', JSON.stringify(await page.evaluate(() => window.__info)));
    await page.screenshot({ path: out });
  } finally {
    await browser.close(); server.close();
  }
});
