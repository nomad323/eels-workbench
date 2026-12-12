// WSL acceptance: installed Windows msedge.exe, real launcher file, FastAPI and Pi RPC.
// CDP observes/drives only a disposable Edge profile. No API mocks, credential injection or provider calls.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {spawn,execFileSync}=require('node:child_process');
const fs=require('node:fs/promises'), os=require('node:os'), path=require('node:path'), net=require('node:net');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright'); // CDP driver, not a browser binary
const root=path.resolve(__dirname,'..');
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const wslpath=(flag,file)=>execFileSync('wslpath',[flag,file],{encoding:'utf8'}).trim();
async function until(fn,description,timeout=25000){
  const end=Date.now()+timeout;
  while(Date.now()<end){ const value=await fn(); if(value) return value; await sleep(150); }
  throw Error('Timed out: '+description);
}
function child(bin,args,opts){
  const proc=spawn(bin,args,opts);
  const closed=new Promise(resolve=>proc.once('close',resolve));
  return {proc,closed};
}

test('Windows Edge cold start, reload, new tab and real Pi handshake across three server starts',{timeout:240000},async t=>{
  const candidates=['/mnt/c/Program Files (x86)','/mnt/c/Program Files'].map(dir=>path.join(dir,'Microsoft/Edge/Application/msedge.exe'));
  const edge=(await Promise.all(candidates.map(async p=>(await fs.stat(p).catch(()=>null))?.isFile()?p:null))).find(Boolean);
  assert.ok(edge,'Windows Microsoft Edge is required; do not substitute another browser');
  const tempWin=execFileSync('powershell.exe',['-NoProfile','-NonInteractive','-Command','[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);[IO.Path]::GetTempPath()'],{encoding:'utf8'}).trim();
  const profile=await fs.mkdtemp(path.join(wslpath('-u',tempWin),'eels-edge-test-'));
  const home=await fs.mkdtemp(path.join(os.tmpdir(),'eels-edge-home-'));
  const project=path.join(home,'projects','empty-sample'); await fs.mkdir(project,{recursive:true});
  const sock=net.createServer(); await new Promise((r,j)=>sock.once('error',j).listen(0,'127.0.0.1',r));
  const port=sock.address().port, origin=`http://127.0.0.1:${port}`; await new Promise(r=>sock.close(r));
  const debugFile=path.join(profile,'DevToolsActivePort');
  try {
    for(let round=1;round<=3;round++){
      const start=Date.now();
      let desktop,driver,app;
      try {
        // Instrument a real, isolated Edge window. Only run.py navigates it to the private file.
        await fs.rm(debugFile,{force:true});
        desktop=child(edge,['--user-data-dir='+wslpath('-w',profile),'--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--no-first-run','--no-default-browser-check','about:blank'],{cwd:'/mnt/c',stdio:'ignore'});
        const ws=await until(async()=>{try{ const [p,route]=(await fs.readFile(debugFile,'utf8')).trim().split(/\r?\n/); return /^\d+$/.test(p)&&route?.startsWith('/devtools/browser/')&&`ws://127.0.0.1:${p}${route}`; }catch{return false;}},'Edge automation port');
        driver=await chromium.connectOverCDP(ws,{timeout:10000});
        const ctx=driver.contexts()[0], existing=new Set(ctx.pages());
        app=child(path.join(root,'.venv/bin/python'),[path.join(root,'run.py'),'--port',String(port)],{
          cwd:home,env:{...process.env,HOME:home,RESEARCH_ROOT:home,MPLBACKEND:'Agg',EELS_EDGE_USER_DATA_DIR:wslpath('-w',profile)},stdio:'ignore'});
        const page=await until(()=>{assert.equal(app.proc.exitCode,null); return ctx.pages().find(p=>!existing.has(p) && p.url()===origin+'/');},'default launcher opening a connected Edge tab');
        const version=(await page.evaluate(()=>navigator.userAgent)).match(/Edg\/([\d.]+)/)?.[1]; assert.ok(version,'must be Microsoft Edge');
        await page.click('#pi-toggle'); await page.locator('#pi-connected').waitFor();
        assert.equal(await page.locator('#pi-pair-key').count(),0);
        await page.fill('#pi-folder',project); page.once('dialog',d=>d.accept()); await page.click('#pi-open');
        await page.waitForFunction(()=>document.querySelector('#pi-phase')?.textContent==='就绪' && !document.querySelector('#pi-send').disabled,null,{timeout:20000});
        await page.reload(); await page.click('#pi-toggle');
        await page.waitForFunction(()=>document.querySelector('#pi-phase')?.textContent==='就绪');
        assert.equal(await page.inputValue('#pi-folder'),project);
        const tab=await ctx.newPage(); await tab.goto(origin); await tab.click('#pi-toggle');
        await tab.waitForFunction(()=>document.querySelector('#pi-phase')?.textContent==='就绪');
        for(let i=0;i<3;i++) await tab.waitForResponse(r=>r.url()===origin+'/api/pi/state' && r.status()===200,{timeout:5000});
        await tab.locator('#pi-setup summary').click(); tab.once('dialog',d=>d.accept()); await tab.click('#pi-close');
        await page.waitForFunction(()=>document.querySelector('#pi-phase')?.textContent.includes('请选择项目'));
        t.diagnostic(`round ${round}/3: Windows Edge ${version}, automatic login + real RPC ready + refresh + second tab + 3 successful polls + clean session end (${((Date.now()-start)/1000).toFixed(1)}s)`);
      } finally {
        if(driver){const cdp=await driver.newBrowserCDPSession(); await cdp.send('Browser.close').catch(()=>{}); await driver.close();}
        if(desktop){await Promise.race([desktop.closed,sleep(2000)]); if(desktop.proc.exitCode===null)desktop.proc.kill();}
        if(app){app.proc.kill(); await app.closed;}
      }
    }
  } finally {
    await fs.rm(home,{recursive:true,force:true});
    await fs.rm(profile,{recursive:true,force:true,maxRetries:12,retryDelay:350});
  }
});
