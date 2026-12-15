// Records the README demo as PNG frames (15 fps): a terminal segment replaying the
// real CLI output, then a walkthrough of the Streamlit dashboard, in eight scenes.
//
// Usage: node record_demo.js <cli-output.txt> <frames-dir> [dashboard-url] [durations.json]
//
// durations.json (optional) maps scene name -> minimum seconds; each scene is held
// until it lasts at least that long (used to fit the voiceover). The script writes
// <frames-dir>/scenes.json with every scene's start time and duration in seconds.
// Normally run through scripts/record_demo.sh.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const [CLI_OUT, OUT, URL = 'http://localhost:8599', DURATIONS] = process.argv.slice(2);
const minSeconds = DURATIONS ? JSON.parse(fs.readFileSync(DURATIONS, 'utf8')) : {};
const FPS = 15, W = 1280, H = 800;
fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(OUT, { recursive: true });

let n = 0;
const file = i => path.join(OUT, `f_${String(i).padStart(5, '0')}.png`);
async function snap(page) { await page.screenshot({ path: file(n++) }); }
function hold(sec) { const last = file(n - 1); for (let k = 0; k < Math.round(sec * FPS); k++) fs.copyFileSync(last, file(n++)); }

const scenes = [];
async function scene(name, body) {
  const start = n;
  await body();
  const want = Math.round((minSeconds[name] || 0) * FPS);
  if (n - start < want) hold((want - (n - start)) / FPS);
  scenes.push({ name, start: start / FPS, duration: (n - start) / FPS });
}

const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
function terminal(cmd, typed, lines) {
  const body = lines.map(l => `<div>${esc(l) || '&nbsp;'}</div>`).join('');
  return `<html><body style="margin:0;white-space:pre;background:#1e1e1e;font:14px/19px Menlo,Consolas,'DejaVu Sans Mono',monospace;color:#d4d4d4">
  <div style="height:34px;background:#2d2d2d;display:flex;align-items:center;padding-left:14px;gap:8px">
    <span style="width:12px;height:12px;border-radius:6px;background:#ff5f57"></span>
    <span style="width:12px;height:12px;border-radius:6px;background:#febc2e"></span>
    <span style="width:12px;height:12px;border-radius:6px;background:#28c840"></span>
    <span style="margin-left:14px;color:#9d9d9d;font:13px sans-serif">reconloop — synthetic run, no API key</span></div>
  <div style="padding:14px 20px;height:${H - 62}px;overflow:hidden;display:flex;flex-direction:column;justify-content:flex-end">
    <div><span style="color:#6a9955">$</span> ${esc(cmd.slice(0, typed))}<span style="background:#d4d4d4">&nbsp;</span></div>${body}</div></body></html>`;
}

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: W, height: H } });
  const scroll = async (px, steps) => {
    for (let i = 0; i < steps; i++) { await page.mouse.wheel(0, px / steps); await page.waitForTimeout(40); await snap(page); }
  };
  const pick = async option => {
    await page.locator('[data-testid="stSelectbox"]').first().click(); await page.waitForTimeout(400); await snap(page); hold(0.6);
    for (const ch of option) { await page.keyboard.type(ch); await page.waitForTimeout(30); }
    await page.waitForTimeout(300); await snap(page); hold(0.5);
    await page.keyboard.press('Enter');
    await page.waitForTimeout(1200); await snap(page);
  };

  await scene('terminal', async () => {
    const cmd = 'reconloop --seed 42 --no-agent';
    const out = fs.readFileSync(CLI_OUT, 'utf8').trimEnd().split('\n');
    for (let i = 0; i <= cmd.length; i += 2) { await page.setContent(terminal(cmd, i, [])); await snap(page); }
    await page.setContent(terminal(cmd, cmd.length, [])); await snap(page); hold(0.6);
    for (let i = 3; i <= out.length; i += 3) { await page.setContent(terminal(cmd, cmd.length, out.slice(0, i))); await snap(page); }
    await page.setContent(terminal(cmd, cmd.length, out)); await snap(page); hold(3);
  });

  await page.goto(URL, { waitUntil: 'networkidle' });
  await page.waitForTimeout(6000);
  await page.addStyleTag({ content: '[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stHeader"]{visibility:hidden}' });
  await page.mouse.move(30, H / 2);  // left margin: the wheel scrolls the page, not a table

  await scene('overview', async () => { await snap(page); hold(2.5); });
  await scene('rules', async () => { await scroll(220, 10); hold(1.5); });
  await scene('scenarios', async () => { await scroll(580, 18); hold(1.5); await scroll(520, 16); hold(2.5); });
  await scene('exceptions_disputed', async () => { await scroll(900, 24); hold(1.0); await pick('DISPUTED'); hold(2.2); });
  await scene('exceptions_unexplained', async () => { await pick('UNEXPLAINED'); hold(2.2); });
  await scene('agent_only', async () => {
    await pick('All categories'); hold(0.8);
    await page.getByText('Agent-Only Resolutions').click(); await page.waitForTimeout(1200); await snap(page); hold(3);
  });
  await scene('closing', async () => { await scroll(-2300, 30); hold(2); });

  await browser.close();
  fs.writeFileSync(path.join(OUT, 'scenes.json'), JSON.stringify(scenes, null, 2));
  console.log('frames', n, 'seconds', (n / FPS).toFixed(1));
})();
