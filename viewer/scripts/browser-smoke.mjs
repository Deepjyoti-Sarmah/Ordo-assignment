import { chromium } from 'playwright';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';

const root = await mkdtemp(join(tmpdir(), 'ordo-viewer-smoke-'));
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jXioAAAAASUVORK5CYII=', 'base64');
const manifest = (image, axis = 'y') => JSON.stringify({version:1,title:'Synthetic browser test',up_axis:axis,objects:[{id:'obj',label:'Accessible object',position_m:[0,0,0],evidence:[{frame_id:37,caption:'safe caption',...(image===undefined?{}:{image})}]}]});
await writeFile(join(root, 'evidence.png'), png);
await writeFile(join(root, 'bad.svg'), '<svg xmlns="http://www.w3.org/2000/svg"></svg>');
const browser = await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_PATH, args:['--no-sandbox']});
try {
  const page = await browser.newPage();
  const errors=[];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(process.env.VIEWER_URL ?? 'http://127.0.0.1:5173');
  const dir = root;
  const imagePicker = page.locator('#images');
  await page.locator('#manifest').setInputFiles({name:'safe.json',mimeType:'application/json',buffer:Buffer.from(manifest('evidence.png'))});
  await imagePicker.setInputFiles(join(dir,'evidence.png'));
  await page.keyboard.press('Tab');
  // Focus object selection explicitly to exercise keyboard activation independent of browser tab order.
  const objectButton=page.getByRole('button',{name:'Accessible object'});
  await objectButton.focus(); await page.keyboard.press('Enter');
  const image=page.locator('#evidence img');
  await image.waitFor();
  assert.match(await image.getAttribute('src'), /^blob:http:\/\/127\.0\.0\.1/);
  assert.equal(await image.evaluate(el => el.complete && el.naturalWidth === 1), true);
  assert.match(await page.locator('#evidence').innerText(), /Frame 37: safe caption/);

  // Replacing the capture clears evidence selection; a traversal URL must never resolve to the selected basename.
  await page.locator('#manifest').setInputFiles({name:'traversal.json',mimeType:'application/json',buffer:Buffer.from(manifest('../evidence.png'))});
  await page.getByRole('button',{name:'Accessible object'}).focus(); await page.keyboard.press('Enter');
  assert.equal(await page.locator('#evidence img').count(),0);
  assert.match(await page.locator('#evidence').innerText(), /never loaded/);
  // Re-selecting the image then loading a manifest without image shows source-frame fallback, no object URL.
  await imagePicker.setInputFiles(join(dir,'evidence.png'));
  await page.locator('#manifest').setInputFiles({name:'missing.json',mimeType:'application/json',buffer:Buffer.from(manifest(undefined))});
  await page.getByRole('button',{name:'Accessible object'}).focus(); await page.keyboard.press('Enter');
  assert.equal(await page.locator('#evidence img').count(),0);
  assert.match(await page.locator('#evidence').innerText(), /Frame 37: safe caption/);

  // Invalid SVG must not be accepted as image evidence.
  await imagePicker.setInputFiles(join(dir,'bad.svg'));
  await page.locator('#manifest').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from(manifest('bad.svg'))});
  await page.getByRole('button',{name:'Accessible object'}).focus(); await page.keyboard.press('Enter');
  assert.equal(await page.locator('#evidence img').count(),0);

  // Verify z-up top-down camera is aligned to Z rather than Y.
  await page.locator('#manifest').setInputFiles({name:'z-up.json',mimeType:'application/json',buffer:Buffer.from(manifest(undefined,'z'))});
  await page.getByRole('button',{name:'Accessible object'}).focus(); await page.keyboard.press('Enter');
  await page.getByRole('button',{name:'Top-down'}).click();
  const view = await page.evaluate(() => ({position:window.viewerCamera.position.toArray(),up:window.viewerCamera.up.toArray()}));
  assert.ok(view.position[2] > 5 && Math.abs(view.position[1]) < 0.01, `camera should look down +Z: ${JSON.stringify(view)}`);
  assert.deepEqual(view.up,[0,1,0]);
  assert.deepEqual(errors,[]);
  console.log('PASS: local blob image, keyboard selection, traversal/missing/invalid fallback, selection clearing, z-up viewport, no page errors');
} finally { await browser.close(); await rm(root,{recursive:true,force:true}); }
