// Render graph.html (network view) or, with "full", the whole timeline.html to a PNG with headless Chrome.
// usage: node scripts/screenshot.cjs <puppeteer_dir> <html> <png> [full]
const [pdir, htmlPath, pngPath, full] = process.argv.slice(2);
const puppeteer = require(`${pdir}/node_modules/puppeteer`);
(async () => {
  const b = await puppeteer.launch({args: ['--no-sandbox']});
  const p = await b.newPage();
  await p.setViewport({width: full ? 1800 : 1600, height: full ? 400 : 1100, deviceScaleFactor: full ? 1.5 : 2});
  await p.goto(`file://${htmlPath}`, {waitUntil: 'networkidle0'});
  await new Promise(r => setTimeout(r, 1500));
  if (full) await p.evaluate(() => document.body.classList.add('print'));
  await p.screenshot({path: pngPath, fullPage: Boolean(full)});
  await b.close();
})();
