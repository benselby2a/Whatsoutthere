// Quick check of the camera controls in headless Chromium (software WebGL): one page load at
// a tiny size, a handful of gestures, pass/fail per step. Aims to finish in about a minute.
// usage: node canyon/tools/check.cjs
// Needs Node and the `playwright` package with a Chromium browser.
const http = require('http'), fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const ROOT = path.join(__dirname, '..');
const MIME = { '.html': 'text/html', '.js': 'text/javascript' };
const server = http.createServer((req, res) => {
  const p = path.join(ROOT, decodeURIComponent(req.url.split('?')[0]));
  if (!p.startsWith(ROOT) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(p)] || 'application/octet-stream' });
  fs.createReadStream(p).pipe(res);
});

let failed = 0;
const check = (name, ok, detail = '') => { if (!ok) failed++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  (' + detail + ')' : ''}`); };
const dist = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));

server.listen(0, async () => {
  const t0 = Date.now();
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  try {
    // tiny canvas and only 3 refining frames: the software renderer is slow
    const ctx = await browser.newContext({ viewport: { width: 480, height: 270 }, hasTouch: true });
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => { if (m.type() === 'error' && !/fonts\.g/.test(m.text())) errors.push(m.text()); });
    await page.goto(`http://localhost:${server.address().port}/index.html?dpr=0.25&accum=3`);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 120000 });

    const dbg = () => page.evaluate(() => window.__canyonDebug());
    // the page must stop drawing on its own after every gesture (no endless redraw)
    const settle = () => page.waitForFunction(() => !window.__canyonDebug().looping, null, { timeout: 30000 }).then(() => true, () => false);
    const drag = async (x0, y0, x1, y1, button = 'left') => {
      await page.mouse.move(x0, y0); await page.mouse.down({ button });
      await page.mouse.move(x1, y1, { steps: 4 }); await page.mouse.up({ button });
      return settle();
    };

    check('page loads and refines the still picture', await settle() && (await dbg()).settled === true);
    const start = await dbg();

    let a = start, ok = await drag(240, 135, 200, 115, 'right'), b = await dbg();
    check('right-drag pans', ok && dist(a.target, b.target) > 0.5 && b.inside && b.targetInside, `moved ${dist(a.target, b.target).toFixed(2)} m`);

    await page.click('#mode button[data-mode="pan"]');
    a = await dbg(); ok = await drag(240, 135, 190, 150); b = await dbg();
    check('Pan switch: left-drag pans', ok && b.panMode && dist(a.target, b.target) > 0.5 && b.inside && b.targetInside, `moved ${dist(a.target, b.target).toFixed(2)} m`);

    ok = (await drag(40, 135, 450, 135)) && (await drag(40, 135, 450, 135));   // shove into a wall
    b = await dbg();
    check('panning into a wall stops at the rock', ok && b.inside && b.targetInside);

    await page.click('#mode button[data-mode="orbit"]');
    a = await dbg(); ok = await drag(240, 135, 290, 135); b = await dbg();
    check('orbit still works after the wall', ok && dist(a.cam, b.cam) > 0.5 && b.inside, `camera moved ${dist(a.cam, b.cam).toFixed(2)} m`);

    await page.keyboard.press('r'); ok = await settle(); b = await dbg();
    check('R resets the view', ok && dist(b.cam, start.cam) < 1e-3 && dist(b.target, start.target) < 1e-3);

    // Effects toggle: moving frames skip glow/blur unless it is on
    const midDrag = async () => {
      await page.mouse.move(240, 135); await page.mouse.down(); await page.mouse.move(260, 135, { steps: 3 });
      await page.waitForFunction(() => window.__canyonDebug().refining === 0, null, { timeout: 10000 }).catch(() => {});
      const d = await dbg(); await page.mouse.up(); await settle(); return d;
    };
    const off = await midDrag();
    await page.click('#fx');
    const on = await midDrag();
    check('Effects button keeps glow and blur on while moving', off.lite === true && on.fx === true && on.lite === false
      && await page.getAttribute('#fx', 'aria-pressed') === 'true', `off: lite=${off.lite}, on: lite=${on.lite}`);
    await page.click('#fx');

    const cdp = await ctx.newCDPSession(page);
    const touch = (type, pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map(([x, y], id) => ({ x, y, id })) });
    a = await dbg();
    await touch('touchStart', [[210, 150], [270, 150]]);
    for (let i = 1; i <= 5; i++) await touch('touchMove', [[210 - i * 8, 150 + i * 3], [270 - i * 8, 150 + i * 3]]);
    await touch('touchEnd', []); ok = await settle(); b = await dbg();
    check('two-finger touch pans', ok && dist(a.target, b.target) > 0.5 && b.inside && b.targetInside, `moved ${dist(a.target, b.target).toFixed(2)} m`);

    check('no page errors', errors.length === 0, errors.join(' | '));
  } catch (e) {
    check('ran to the end', false, e.message.split('\n')[0]);
  } finally {
    await browser.close(); server.close();
    console.log(`${failed ? failed + ' failed' : 'all passed'} in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
    process.exit(failed ? 1 : 0);
  }
});
