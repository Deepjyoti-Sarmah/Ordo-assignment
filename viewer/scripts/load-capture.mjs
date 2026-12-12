// Load a local `ordo map` output (cloud.ply + scene.json) into the running
// viewer, assert it parsed without page errors, and save a screenshot.
// Usage: VIEWER_URL=http://127.0.0.1:5173 node scripts/load-capture.mjs MAP_DIR SCREENSHOT.png
// Nothing is uploaded; files are passed to the page's own file inputs.
import { chromium } from 'playwright';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import assert from 'node:assert/strict';

const [mapDir, screenshot] = process.argv.slice(2);
if (!mapDir || !screenshot) { console.error('usage: load-capture.mjs MAP_DIR SCREENSHOT.png'); process.exit(2); }
const waitStatus = async (page, pattern) => { for (let i = 0; i < 600; i++) { if (pattern.test(await page.locator('#status').innerText())) return; await delay(50); } assert.match(await page.locator('#status').innerText(), pattern); };
const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROMIUM_PATH, args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader'] });
try {
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(process.env.VIEWER_URL ?? 'http://127.0.0.1:5173');
  await page.locator('#ply').setInputFiles(join(mapDir, 'cloud.ply'));
  await waitStatus(page, /Loaded cloud\.ply · [\d,]+ displayed points/);
  const loaded = await page.locator('#status').innerText();
  await page.locator('#manifest').setInputFiles(join(mapDir, 'scene.json'));
  await waitStatus(page, /derived from report\.json/);
  await page.getByRole('button', { name: 'Top-down' }).click();
  await delay(1500);
  await page.screenshot({ path: screenshot });
  assert.deepEqual(errors, []);
  console.log(`PASS: ${loaded}; manifest "${await page.locator('#status').innerText()}"; screenshot ${screenshot}`);
} finally { await browser.close(); }
