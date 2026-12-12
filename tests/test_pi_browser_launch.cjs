// Real file → loopback login → clean URL, with a disposable browser and no Pi process/provider.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const net = require('node:net');
const {spawn} = require('node:child_process');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

test('private launch file automatically authorizes this browser on the plain URL', {timeout:45000}, async () => {
  const root=path.resolve(__dirname,'..'), home=await fs.mkdtemp(path.join(os.tmpdir(),'pi-browser-'));
  const sock=net.createServer(); await new Promise(resolve=>sock.listen(0,'127.0.0.1',resolve));
  const port=sock.address().port, origin=`http://127.0.0.1:${port}`;
  await new Promise(resolve=>sock.close(resolve));
  const python=process.env.WORKBENCH_PYTHON || path.join(root,'.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python');
  const proc=spawn(python,[path.join(root,'run.py'),'--no-browser','--port',String(port)],{
    cwd:home,env:{...process.env,HOME:home,USERPROFILE:home,PYTHONIOENCODING:'utf-8',MPLBACKEND:'Agg'},stdio:['ignore','pipe','ignore']
  });
  const closed=new Promise(resolve=>proc.once('close',resolve));
  let browser,entry,log=''; proc.stdout.setEncoding('utf8'); proc.stdout.on('data',s=>{log+=s;});
  try {
    for(let i=0;i<150 && !entry;i++) {
      entry=/本机浏览器入口：([^\r\n]+)\r?\n/.exec(log)?.[1];
      if(!entry) {assert.equal(proc.exitCode,null); await new Promise(r=>setTimeout(r,100));}
    }
    assert.ok(entry,'launcher must provide a local file fallback');
    if(process.platform!=='win32') assert.equal((await fs.stat(entry)).mode & 0o077,0);
    browser=await chromium.launch({headless:true});
    const profile=await browser.newContext(), page=await profile.newPage();
    const guest=await browser.newContext();
    assert.equal((await guest.request.get(origin+'/api/pi/state')).status(),403);
    assert.equal((await guest.request.post(origin+'/pi-local-launch',{form:{ticket:'invalid'}})).status(),403);
    assert.equal((await guest.request.post(origin+'/pi-local-launch',{headers:{Origin:'https://example.org'},form:{ticket:'invalid'}})).status(),403);
    // File navigation, form POST, credential exchange and redirect are actual Chromium operations.
    await page.goto(pathToFileURL(entry).href,{waitUntil:'commit'});
    await page.waitForURL(origin+'/'); await page.click('#pi-toggle');
    await page.locator('#pi-connected').waitFor();
    assert.ok(await page.isDisabled('#pi-send')); // auto-connects, never starts a model
    const tab=await profile.newPage(); await tab.goto(origin); await tab.click('#pi-toggle');
    await tab.locator('#pi-connected').waitFor();
    assert.equal(tab.url(),origin+'/');
    assert.ok(!log.includes(await tab.evaluate(()=>localStorage.getItem('pi-local-key'))));
    assert.equal((await guest.request.get(origin+'/api/pi/state')).status(),403);
  } finally {
    if(browser) await browser.close();
    proc.kill(); await closed;
    try { if(entry && process.platform!=='win32') await assert.rejects(fs.stat(entry),{code:'ENOENT'}); }
    finally { await fs.rm(home,{recursive:true,force:true}); }
  }
});
