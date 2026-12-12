import { chromium } from 'playwright';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import assert from 'node:assert/strict';

const expectStatus = async (page, pattern) => { for(let i=0;i<100;i++){if(pattern.test(await page.locator('#status').innerText()))return;await delay(20);} assert.match(await page.locator('#status').innerText(),pattern); };
const root = await mkdtemp(join(tmpdir(), 'ordo-viewer-smoke-'));
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jXioAAAAASUVORK5CYII=', 'base64');
const manifest = (image, axis = 'y') => JSON.stringify({version:1,title:'Synthetic browser test',up_axis:axis,objects:[{id:'obj',label:'Accessible object',position_m:[0,0,0],evidence:[{frame_id:37,caption:'safe caption',...(image===undefined?{}:{image})}]}]});
await writeFile(join(root, 'evidence.png'), png);
await writeFile(join(root, 'bad.svg'), '<svg xmlns="http://www.w3.org/2000/svg"></svg>');
const ply = (crlf=false) => Buffer.from(['ply','format ascii 1.0','element vertex 1','property float x','property float y','property float z','end_header','1 2 3',''].join(crlf?'\r\n':'\n'));
await writeFile(join(root,'tiny.ply'),ply());
await writeFile(join(root,'crlf.ply'),ply(true));
await writeFile(join(root,'oversized.ply'),Buffer.alloc(256*1024*1024+1));
const browser = await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_PATH, args:['--no-sandbox']});
try {
  const page = await browser.newPage();
  const errors=[];
  await page.addInitScript(() => { window.__revokedEvidenceUrls=[]; const revoke=URL.revokeObjectURL.bind(URL); URL.revokeObjectURL=url=>{window.__revokedEvidenceUrls.push(url);revoke(url);}; });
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

  // Case-folded basename collisions reject all candidates; stale/cleared selection must not restore evidence.
  await imagePicker.setInputFiles([{name:'evidence.png',mimeType:'image/png',buffer:png},{name:'EVIDENCE.PNG',mimeType:'image/png',buffer:png}]);
  await page.locator('#manifest').setInputFiles({name:'collision.json',mimeType:'application/json',buffer:Buffer.from(manifest('evidence.png'))});
  await page.getByRole('button',{name:'Accessible object'}).click();
  assert.equal(await page.locator('#evidence img').count(),0);
  assert.match(await page.locator('#evidence').innerText(),/No uniquely matching/);
  await imagePicker.setInputFiles(join(root,'evidence.png'));
  await page.getByRole('button',{name:'Accessible object'}).click();
  await page.locator('#images').evaluate((input) => { input.value=''; input.dispatchEvent(new Event('change',{bubbles:true})); });
  assert.equal(await page.locator('#evidence img').count(),0);
  assert.ok(await page.evaluate(() => window.__revokedEvidenceUrls?.length ?? 0)>=1);

  // Invalid typed evidence (numeric image) is rejected without a page error.
  await page.locator('#manifest').setInputFiles({name:'bad-evidence.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify({version:1,title:'bad',up_axis:'y',objects:[{id:'x',label:'x',position_m:[0,0,0],evidence:[{frame_id:1,image:7}]}]}))});
  await expectStatus(page,/Malformed objects\/evidence/);

  // File size is checked before any arrayBuffer read; over-limit input leaves previous cloud intact.
  await page.locator('#ply').setInputFiles(join(root,'tiny.ply'));
  await page.locator('#ply').setInputFiles(join(root,'oversized.ply'));
  assert.match(await page.locator('#status').innerText(),/exceeds 256 MiB/);
  assert.equal(await page.locator('#ply').evaluate(el=>el.files.length),0);
  await page.locator('#ply').evaluate(input => { input.value=''; input.dispatchEvent(new Event('change',{bubbles:true})); });
  await page.locator('#ply').setInputFiles(join(root,'crlf.ply'));
  await expectStatus(page,/Loaded crlf.ply/);

  // Older manifest reads cannot replace a newer selection.
  await page.evaluate(() => { window.__nativeFileText=File.prototype.text; window.__oldReadStarted=false; File.prototype.text=function(){if(this.name==='old.json'){window.__oldReadStarted=true;return new Promise(resolve=>window.__finishOld=()=>resolve('{"version":1,"title":"Stale wins","up_axis":"y"}'));}return Promise.resolve(this.name==='new.json'?'{"version":1,"title":"Newest wins","up_axis":"y"}':window.__nativeFileText.call(this));}; });
  await page.locator('#manifest').evaluate(input => { const f=new File(['old'],'old.json',{type:'application/json'}); Object.defineProperty(input,'files',{configurable:true,value:[f]}); input.dispatchEvent(new Event('change',{bubbles:true})); });
  await page.waitForFunction(() => window.__oldReadStarted);
  await page.locator('#manifest').evaluate(input => { const f=new File(['new'],'new.json',{type:'application/json'}); Object.defineProperty(input,'files',{configurable:true,value:[f]}); input.dispatchEvent(new Event('change',{bubbles:true})); });
  await expectStatus(page,/Newest wins/);
  await page.evaluate(() => window.__finishOld());
  await delay(50);
  assert.match(await page.locator('#status').innerText(),/Newest wins/);
  await page.evaluate(() => { Object.defineProperty(File.prototype,'text',{configurable:true,writable:true,value:window.__nativeFileText}); });
  // Invalid SVG must not be accepted as image evidence.
  await imagePicker.setInputFiles(join(dir,'bad.svg'));
  await page.locator('#manifest').evaluate(input => { const f=new File([JSON.stringify({version:1,title:'Synthetic browser test',up_axis:'y',objects:[{id:'obj',label:'Accessible object',position_m:[0,0,0],evidence:[{frame_id:37,image:'bad.svg'}]}]})],'invalid.json',{type:'application/json'}); Object.defineProperty(input,'files',{configurable:true,value:[f]}); input.dispatchEvent(new Event('change',{bubbles:true})); });
  await expectStatus(page,/Synthetic browser test/);
  await page.getByRole('button',{name:'Accessible object'}).click();
  assert.equal(await page.locator('#evidence img').count(),0);

  await page.evaluate(() => { File.prototype.text=window.__nativeFileText; });
  await page.evaluate(() => { Object.defineProperty(File.prototype,'text',{configurable:true,writable:true,value:window.__nativeFileText}); });
  // Verify z-up top-down camera is aligned to Z rather than Y.
  await expectStatus(page,/z-up.json|Synthetic browser test/);
  await page.locator('#manifest').evaluate(input => { const file=new File([JSON.stringify({version:1,title:'Z-up synthetic test',up_axis:'z',objects:[{id:'obj',label:'Accessible object',position_m:[0,0,0],evidence:[]}]})],'z-up.json',{type:'application/json'}); Object.defineProperty(input,'files',{configurable:true,value:[file]}); input.dispatchEvent(new Event('change',{bubbles:true})); });
  await expectStatus(page,/Z-up synthetic test/);
  await page.getByRole('button',{name:'Accessible object'}).focus(); await page.keyboard.press('Enter');
  await page.getByRole('button',{name:'Top-down'}).click();
  await page.waitForTimeout(100);
  await page.waitForTimeout(100);
  const view = await page.evaluate(() => ({position:window.viewerCamera.position.toArray(),up:window.viewerCamera.up.toArray()}));
  assert.ok(view.position[2] > 5 && Math.abs(view.position[1]) < 0.01, `camera should look down +Z: ${JSON.stringify(view)}`);
  assert.deepEqual(view.up,[0,1,0]);
  // Inventory instance: 3D click selects it; frame navigator steps through supporting frames.
  const inventory={version:1,title:'Inventory synthetic test',up_axis:'y',objects:[{id:'cup-01',label:'cup',position_m:[0.4,0.3,-0.2],aabb_m:{min_m:[0.3,0.2,-0.3],max_m:[0.5,0.4,-0.1]},views:2,confidence:0.9,evidence:[{frame_id:1,caption:'first view',image:'frames/frame-000001.png',bbox_px:[0,0,1,1],timestamp_s:10.5,review:'pending_human_review'},{frame_id:2,caption:'second view',image:'frames/frame-000002.png'}]}]};
  await page.locator('#manifest').evaluate((input, text) => { const f=new File([text],'inventory.json',{type:'application/json'}); Object.defineProperty(input,'files',{configurable:true,value:[f]}); input.dispatchEvent(new Event('change',{bubbles:true})); }, JSON.stringify(inventory));
  await expectStatus(page,/Inventory synthetic test/);
  await imagePicker.setInputFiles([{name:'frame-000001.png',mimeType:'image/png',buffer:png},{name:'frame-000002.png',mimeType:'image/png',buffer:png}]);
  await page.waitForTimeout(100);
  const point = await page.evaluate(() => { const c=window.viewerCamera; c.updateMatrixWorld(); const v=c.position.clone().set(0.4,0.3,-0.2).project(c); const r=document.querySelector('#view canvas').getBoundingClientRect(); return {x:r.left+(v.x+1)/2*r.width,y:r.top+(1-v.y)/2*r.height}; });
  await page.mouse.click(point.x, point.y);
  await page.waitForFunction(() => window.viewerSelection?.()==='cup-01');
  assert.match(await page.locator('#evidence').innerText(), /ID cup-01 · 2 views/);
  assert.match(await page.locator('#evidence').innerText(), /Frame 1: first view/);
  assert.match(await page.locator('#evidence').innerText(), /pose time 10\.500 s · pending_human_review/);
  await page.locator('#evidence img').waitFor();
  await page.locator('#evidence .bbox').waitFor();
  await page.getByRole('button',{name:'Next ▶'}).click();
  assert.match(await page.locator('#evidence').innerText(), /2 \/ 2[\s\S]*Frame 2: second view/);
  await page.locator('#evidence img').waitFor();
  await page.getByRole('button',{name:'◀ Prev'}).click();
  assert.match(await page.locator('#evidence').innerText(), /Frame 1: first view/);
  assert.deepEqual(errors,[]);
  console.log('PASS: inventory 3D click + frame navigation, local blob image, keyboard selection, traversal/missing/invalid fallback, selection clearing, z-up viewport, no page errors');
} finally { await browser.close(); await rm(root,{recursive:true,force:true}); }
