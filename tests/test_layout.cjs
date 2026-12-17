// Frontend-only regression tests. Synthetic SVGs are UI fixtures, not scientific results.
// Run with Playwright installed, or set PLAYWRIGHT_MODULE to its module directory.
const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

let browser, server, origin;
const assets = {
  '/': 'static/index.html',
  '/static/styles/index.css': 'static/styles/index.css',
  '/static/js/app.js': 'static/js/app.js',
  '/static/js/live-execution.js': 'static/js/live-execution.js',
  '/static/js/pi-chat.js': 'static/js/pi-chat.js',
  '/static/js/pi-experience.js': 'static/js/pi-experience.js',
  '/static/styles/pi-chat.css': 'static/styles/pi-chat.css',
  '/static/js/geometry-editor.js':'static/js/geometry-editor.js',
  '/static/js/image-line-editor.js':'static/js/image-line-editor.js',
  '/static/js/recipe-library.js':'static/js/recipe-library.js',
  '/static/js/stitch-editor.js': 'static/js/stitch-editor.js',
  '/static/js/workflow-layout.js': 'static/js/workflow-layout.js',
  '/static/js/workflow-image.js': 'static/js/workflow-image.js',
  '/static/js/fit-windows.js': 'static/js/fit-windows.js',
  '/static/js/plot-viewport.js': 'static/js/plot-viewport.js',
  '/static/js/curve-preview.js': 'static/js/curve-preview.js',
  '/static/js/spectrum-view.js': 'static/js/spectrum-view.js',
  '/static/js/import-ui.js': 'static/js/import-ui.js',
};

before(async () => {
  server = http.createServer(async (req, res) => {
    const asset = assets[new URL(req.url, 'http://localhost').pathname];
    if (!asset) { res.writeHead(404).end(); return; }
    res.setHeader('Content-Type', asset.endsWith('.css') ? 'text/css' : asset.endsWith('.js') ? 'text/javascript' : 'text/html');
    res.end(await fs.readFile(path.join(__dirname, '..', asset)));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${server.address().port}`;
  browser = await chromium.launch({ headless: true });
});

after(async () => {
  if (browser) await browser.close();
  if (server) await new Promise(resolve => server.close(resolve));
});

function figure(slot, revision = 0) {
  const title = `${slot} · revision ${revision}`;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500"><rect width="800" height="500" fill="#eef4ff"/><text x="40" y="250">${title}</text></svg>`;
  return { slot_id: slot, title, data_url: `data:image/svg+xml;base64,${Buffer.from(svg).toString('base64')}`, checked: false, image_checked: false, data_checked: false, slide_page: 1 };
}

function fixture(suffix = '') {
  const node = (id, parent, title) => ({
    node_id: id + suffix, parent_id: parent ? parent + suffix : null, title,
    category_label: '测试节点', axes: ['y', 'x', 'E'], shape: [36, 48, 320],
    params_schema: [], params_values: {}, figures: [figure(id)], metrics: {}, status: 'ok',
  });
  const nodes = [node('root', null, '同步采集配对导入'), node('align', 'root', 'HAADF 对齐'),
    node('integrate', 'align', '全谱积分'), node('partition', 'align', '自动分区'), node('compare', 'partition', '跨分支对比')];
  nodes[0].is_root = true;
  nodes[0].block_id = 'ingest_synchronized';
  nodes[0].figures = [figure('raw_haadf'), figure('raw_eels_mean')];
  const align = nodes[1];
  align.params_schema = [
    { name: 'dim', label: '对齐维度', kind: 'select', tier: 'heavy', options: [{ value: 'x', label: '横向快扫轴 x' }], default: 'x' },
    { name: 'max_shift', label: '最大搜索位移', kind: 'slider', tier: 'heavy', min_val: 1, max_val: 25, default: 10 },
    { name: 'ref', label: '参考策略', kind: 'select', tier: 'heavy', options: [{ value: 'median', label: '全局中位轮廓拉直（长标签不应撑宽面板）' }], default: 'median' },
    { name: 'damping', label: '递推阻尼', kind: 'slider', tier: 'heavy', min_val: 0.2, max_val: 1, step: 0.05, default: 0.85 },
    { name: 'inspect_row', label: '检视行号', kind: 'slider', tier: 'light', min_val: 0, max_val: 35, default: 12 },
    { name: 'cmap', label: '色卡', kind: 'select', tier: 'light', options: [{ value: 'magma', label: 'Magma' }], default: 'magma' },
  ];
  align.params_values = Object.fromEntries(align.params_schema.map(p => [p.name, p.default]));
  align.figures = [figure('comparison'), figure('row', 12)];
  align.metrics = { '更新版本': 0 };
  nodes[0].figures[0].checked = true;
  return { nodes, export_cart: [], export_settings: {image_format:'png',data_format:'npy'} };
}

async function openFixture(t, viewport = { width: 1366, height: 768 }, configure = () => {}, initialNode = 'align', recipes = []) {
  const context = await browser.newContext({ viewport });
  t.after(() => context.close());
  const page = await context.newPage();
  let state = fixture();
  configure(state);
  const requests = [], errors = [];
  page.on('pageerror', err => errors.push(err.message));
  t.after(() => assert.deepEqual(errors, []));
  const syncCart = () => {
    state.export_cart = state.nodes.flatMap(n => n.figures.filter(f => f.checked || f.image_checked || f.data_checked).map(f => ({ ...f, node_id: n.node_id })));
  };
  await page.route('**/api/**', async route => {
    const req = route.request(), url = new URL(req.url()).pathname;
    requests.push([req.method(), url]);
    const body = req.postDataJSON() || {};
    let result;
    if (url === '/api/bootstrap') {
      syncCart();
      result = { state, import_queue: state.import_queue, categories: {}, recipes, pi_env: {}, datasets: [{ group_key: 'demo', acq_mode: 'Sequence', acq_id: 131, modality: 'EELS', haadf_file: 'haadf.npy' }] };
    } else if (url.startsWith('/api/catalog/')) {
      result = { blocks: [{ block_id: 'zlp_energy_align', title: '零损失峰定位与能量校准', summary: '逐 q 点归零', compatible: true, category: 'geometry', category_label: '几何', produces_desc: '零峰校准' }] };
    } else if (url === '/api/imports/queue') {
      result = {groups:[],total:0,ready_count:0,execution_supported:false};
    } else if (url === '/api/workflow/clear') {
      state.nodes=[];syncCart();result={state};
    } else if (url === '/api/workflow/state') {
      result = {state};
    } else if (url === '/api/play') {
      state.nodes.forEach(n => Object.assign(n, {pending:false, status:'ok', status_reason:''}));
      if (state.nodes.some(n => n.block_id === 'export_sink') || state.export_cart.length) {
        await route.fulfill({ contentType: 'application/zip', body: 'UI download fixture, not a scientific output' });
        return;
      }
      result = {state, update:{recomputed_nodes:state.nodes.map(n => n.node_id), skipped:{}}};
    } else if (url === '/api/edges/insert') {
      const child = state.nodes.find(n => n.node_id === body.child_id);
      const added = { ...fixture().nodes[2], node_id: 'inserted', parent_id: body.parent_id, block_id: body.block_id };
      if (body.edge_kind === 'reference') child.params_values.ref_node_ids = child.params_values.ref_node_ids.map(id => id === body.parent_id ? added.node_id : id);
      else child.parent_id = added.node_id;
      state.nodes.push(added);
      result = { state, added_node_id: added.node_id };
    } else if (url === '/api/endpoints') {
      const added = { ...fixture().nodes[2], node_id: 'endpoint_' + state.nodes.length, parent_id: state.nodes[0].node_id,
        block_id: 'export_sink', title: '终点', is_endpoint: true, figures: [],
        params_schema: [{name:'report_name',label:'文件名',kind:'text',tier:'light'}],
        params_values: {report_name:'EELS',formats:['pptx'],scope:'current',figure_keys:[]} };
      state.nodes.push(added); result = { state, added_node_id: added.node_id };
    } else if (url === '/api/nodes' && req.method() === 'POST') {
      const added = { ...fixture().nodes[2], node_id: 'new_step', parent_id: body.parent_id,
        block_id: body.block_id, summary: 'EELS：零峰校准；色散信号：逐动量点归零。' };
      state.nodes.push(added);
      result = { state, added_node_id: added.node_id };
    } else if (url.endsWith('/geometry-editor')) {
      result={shape:[36,48],image:figure('guide').data_url,cuts:[.5],axis:1,lines:[Array(36).fill(15)]};
    } else if (url.endsWith('/spectrum')) {
      const node = state.nodes.find(n => n.node_id === url.split('/')[3]);
      const indices = { y: body.indices?.y ?? body.y ?? 18, x: body.indices?.x ?? body.x ?? 24 };
      const x = Array.from({length:201}, (_, i) => i - 100);
      result = { indices, preview_only:Object.hasOwn(body,'primary_windows'), axes: [{name:'y',size:36,value:indices.y},{name:'x',size:48,value:indices.x}],
        x, energy_unit:'meV', note:'局部 EELS（未做空间积分）',
        curves: { '原始谱':x.map(e => 100 + indices.y * 10 + indices.x + Math.abs(e)),
                  '拟合谱':x.map(e => 101 + indices.y * 10 + indices.x + Math.abs(e)), '残差':x.map(() => -1) },
        haadf: { data_url:figure('haadf').data_url, width:48,height:36,x_axis:'x',y_axis:'y' } };
      if (node.fit_input_only) result.fit_input_only = true;
      if (!node.window_editor && !Object.hasOwn(body,'primary_windows')) {
        delete result.curves['拟合谱'];
        delete result.curves['残差'];
      }
      if (node.block_id === 'ingest_synchronized' && node.axes.includes('q')) {
        const axes = node.axes.filter(a => !['q', 'E'].includes(a));
        const selected = Object.fromEntries(axes.map(a => [a, body[a] ?? Math.floor(node.shape[node.axes.indexOf(a)] / 2)]));
        result = {indices:selected, axes:axes.map(a => ({name:a, size:node.shape[node.axes.indexOf(a)], value:selected[a]})),
          note:'局部 E–q 图（保留完整 q / E 轴，未做空间或动量积分）',
          eq_map:{data_url:figure('eq-' + JSON.stringify(selected)).data_url,
            width:node.shape[node.axes.indexOf('E')], height:node.shape[node.axes.indexOf('q')],
            x_coord:{offset:-100,scale:1,unit:'meV'}, y_coord:{offset:-3e-105,scale:1e-105,unit:'1/Å'},
            x_label:'能量损失 ΔE (meV)', y_label:'动量通道 q (1/Å)', color_limits:[0,5],
            color_stops:[[.267,.005,.329],[.993,.906,.144]], color_label:'asinh scaled'},
          haadf:axes.includes('x') && axes.includes('y') ? result.haadf : null};
      }
    } else if (url.endsWith('/fit-jobs')) {
      result = {token:'fixture-job'};
    } else if (url.includes('/fit-jobs/')) {
      result = {ok:true};
    } else if (url.endsWith('/params')) {
      const node = state.nodes.find(n => n.node_id === url.split('/')[3]);
      Object.assign(node.params_values, body.params);
      const method = node.params_schema.find(p => p.name === 'zlp_method');
      if (method && node.block_id === 'eels_spatial_integrate')
        method.kind = node.params_values.register_members ? 'select' : 'hidden';
      const qRegions = node.params_schema.find(p => p.name === 'background_q_ranges');
      if (qRegions) {
        node.geometry_editor = !!node.q_background_size;
        qRegions.kind = node.params_values.background_scope === 'q_segments' ? 'q_background_ranges' : 'hidden';
      }
      Object.assign(node, {pending:true, status:'pending', status_reason:'待执行'});
      if (node.fit_input_only) node.fit_waiting = false;
      result = {state};
    } else if (url.endsWith('/replace')) {
      const node = state.nodes.find(n => n.node_id === url.split('/')[3]);
      Object.assign(node, {block_id:body.block_id, title:'替换后的积木', live_fit:body.block_id === 'zlp_exppoly2', params_schema:[], params_values:{},
        figures:[], metrics:{}, pending:true, status:'pending', status_reason:'待执行'});
      syncCart();
      result = {state, replaced_node_id:node.node_id};
    } else if (url.endsWith('/execute')) {
      const node = state.nodes.find(n => n.node_id === url.split('/')[3]);
      Object.assign(node, {pending:false, status:'ok', status_reason:''});
      if (node.fit_input_only) Object.assign(node, {fit_input_only:false, fit_waiting:false, window_editor:{}});
      if (node.window_editor) node.window_editor.primary = node.params_values.primary_windows || [];
      node.metrics['更新版本']++;
      const revision = node.metrics['更新版本'];
      node.figures = node.figures.map(f => ({ ...f, ...figure(f.slot_id, f.slot_id === 'row' ? node.params_values.inspect_row : revision), checked: f.checked, slide_page: f.slide_page }));
      if (Object.hasOwn(node.params_values, 'show_diff'))
        node.figures = node.params_values.show_diff ? [figure('comparison'), figure('row', node.params_values.inspect_row)] : [figure('comparison')];
      syncCart();
      result = {state, update:{recomputed_nodes:[node.node_id], skipped:{}}};
    } else if (url.endsWith('/release')) {
      const node = state.nodes.find(n => n.node_id === url.split('/')[3]);
      assert.equal(req.method(), 'POST');
      assert.equal(node.can_release, true);
      Object.assign(node, {released:true, can_release:false, can_export:false});
      node.figures.forEach(f => { f.historical = true; });
      syncCart();
      result = {state};
    } else if (url === '/api/export/settings') {
      Object.assign(state.export_settings, body); result = {state};
    } else if (url.endsWith('/check-figure')) {
      const node = state.nodes.find(n => n.node_id === url.split('/')[3]);
      const field = !body.target || body.target === 'ppt' ? 'checked' : body.target + '_checked';
      Object.assign(node.figures.find(f => f.slot_id === body.slot_id), { [field]: body.checked, slide_page: body.slide_page });
      syncCart();
      result = { state };
    } else if (req.method() === 'DELETE') {
      const id = url.split('/')[3];
      if (new URL(req.url()).searchParams.get('keep_children') === 'true') {
        const parent = state.nodes.find(n => n.node_id === id).parent_id;
        state.nodes.filter(n => n.parent_id === id).forEach(n => { n.parent_id = parent; });
      }
      const removed = new Set([id]);
      let changed = true;
      while (changed) {
        changed = false;
        state.nodes.filter(n => n.block_id !== "export_sink").forEach(n => {
          const inputs = [n.parent_id, ...(n.params_values.ref_node_ids || []), n.params_values.ref_node_id];
          if (!removed.has(n.node_id) && inputs.some(id => removed.has(id))) { removed.add(n.node_id); changed = true; }
        });
      }
      if(!state.nodes.some(n=>n.block_id!=='export_sink'&&!removed.has(n.node_id)))state.nodes.forEach(n=>removed.add(n.node_id));
      state.nodes = state.nodes.filter(n => !removed.has(n.node_id));
      state.nodes.filter(n => n.block_id === "export_sink" && removed.has(n.parent_id)).forEach(n => { n.parent_id = state.nodes[0]?.node_id || null; });
      syncCart();
      result = { state };
    } else {
      throw new Error(`Unexpected mock API request: ${req.method()} ${url}`);
    }
    await route.fulfill({ json: result });
  });
  await page.goto(origin);
  await page.locator('.block-card').waitFor({ timeout: 10000 }).catch(async error => {
    const stack = await page.evaluate(() => { try { renderActiveNode(); return ''; } catch (err) { return err.stack; } });
    throw new Error(`${error.message}; toast: ${await page.locator('#toast').textContent()}; render: ${stack}`);
  });
  assert.equal(await page.locator('#node-inspector').isVisible(), true);
  assert.equal(await page.locator('.block-description[open]').count(), 0);
  assert.equal(await page.locator('#btn-toggle-inspector, .node-expand').count(), 0);
  if (initialNode) await page.locator(`.workflow-node[data-node-id="${initialNode}"]`).click();
  return { page, requests };
}

test('manual stitch previews while dragging and commits one signed shift / positive gain on release', async t => {
  const {page,requests} = await openFixture(t, undefined, state => {
    const n = state.nodes[1];
    n.block_id = 'spectrum_stitch'; n.figures = [figure('stitch_inputs')];
    n.stitch_editor = {primary:{x:[0,1,2],y:[1,2,1]},second:{x:[3,4,5],y:[3,1,4]},shift:0,gain:1};
  });
  const editor = page.locator('.stitch-editor');
  const ref = editor.locator('path[stroke="#c2410c"]'), home = await ref.getAttribute('d');
  const patches = () => requests.filter(([,url]) => url.endsWith('/params'));
  const at = await svgPoint(editor,210,116);
  await dragFrom(page,at,-12,8);
  assert.notEqual(await ref.getAttribute('d'),home);
  await dragFrom(page,at,20,0,true);
  const before = await ref.getAttribute('d');
  const point = await ref.evaluate(p => {
    const v = p.getPointAtLength(p.getTotalLength()*.35).matrixTransform(p.getScreenCTM()); return {x:v.x,y:v.y};
  });
  assert.equal(patches().length,0);
  await page.mouse.move(point.x,point.y); await page.mouse.down();
  await page.mouse.move(point.x-18,point.y-10);
  assert.notEqual(await ref.getAttribute('d'),before);
  assert.equal(patches().length,0);
  await page.keyboard.press('Escape'); await page.mouse.up();
  assert.equal(await ref.getAttribute('d'),before);
  assert.equal(patches().length,0);
  await page.mouse.move(point.x,point.y); await page.mouse.down(); await page.mouse.move(point.x-28,point.y-18);
  const updated=page.waitForResponse(r=>r.url().endsWith('/params'));
  await page.mouse.up(); const patch = (await updated).request().postDataJSON().params;
  assert.equal(patches().length,1);
  assert.ok(patch.shift_ev < 0);
  assert.ok(patch.gain > 1);
});

test('manual stitch seam drag stays inside overlap and does not move the reference spectrum', async t => {
  const {page} = await openFixture(t, undefined, state => {
    const n=state.nodes[1]; n.block_id='spectrum_stitch'; n.figures=[figure('stitch_inputs')];
    n.stitch_editor={primary:{x:[0,1,2],y:[1,2,1]},second:{x:[1,2,3],y:[3,1,4]},shift:0,gain:1,join_pct:50};
  });
  const handle=await page.locator('.stitch-seam circle').boundingBox();
  await page.mouse.move(handle.x+handle.width/2,handle.y+handle.height/2); await page.mouse.down();
  await page.mouse.move(handle.x+handle.width*2,handle.y+handle.height/2);
  const updated=page.waitForResponse(r=>r.url().endsWith('/params'));
  await page.mouse.up(); const p=(await updated).request().postDataJSON().params;
  assert.deepEqual(Object.keys(p),['join_pct']); assert.ok(p.join_pct>50 && p.join_pct<=100);
});

test('linked geometry plots replace duplicate images and export from the displayed position',async t=>{
  const {page}=await openFixture(t,undefined,state=>{
    Object.assign(state.nodes[1],{block_id:'haadf_row_align',spectrum_preview:true,
      figures:[figure('aligned_haadf_clean'),figure('haadf_shift_trace')],
      linked_figures:['linked_haadf','linked_eels'].map(slot_id=>({slot_id,title:slot_id}))});
  });
  await page.locator('.haadf-marker').waitFor({state:'attached'});
  assert.equal(await page.locator('.geometry-editor').count(),0);
  assert.equal(await page.locator('.fig-item .fig-img').count(),1);
  assert.equal(await page.locator('.fig-item').getAttribute('data-slot-id'),'haadf_shift_trace');
  await page.route('**/api/nodes/align/spectrum', route => route.fulfill({json:{
    indices:{y:0,x:1}, axes:[{name:'y',size:3,value:0},{name:'x',size:3,value:1}], x:[0,1], curves:{'原始谱':[1,2]},
    note:'packed grid', haadf:{data_url:figure('haadf').data_url,width:3,height:3,x_axis:'x',y_axis:'y',
      x_coord:{offset:40,scale:-2,unit:'nm',values:[40,34,32]},y_coord:{offset:-7,scale:.5,unit:'nm'}}
  }}));
  await page.evaluate(()=>document.querySelector('.spectrum-view').refresh());
  const haadf = page.locator('.haadf-point-view');
  await haadf.getByText('HAADF · 缺口已折叠').waitFor();
  await assertGalleryRows(page, '.haadf-point-view svg, .local-spectrum-plot, .fig-img', [3]);
  assert.deepEqual((await haadf.locator('.plot-x-tick').allTextContents()).map(Number),[0,6,8]);
  assert.deepEqual((await haadf.locator('.plot-y-tick').allTextContents()).map(Number),[1,.5,0]);
  const path='**/figures/linked_eels/export?*';
  await page.route(path,route=>route.fulfill({contentType:'application/zip',body:'synthetic export'}));
  const request=page.waitForRequest(r=>r.url().includes('/figures/linked_eels/export?'));
  const download = page.waitForEvent('download');
  await page.locator('.spectrum-panel .figure-data-download').click();
  assert.equal((await download).suggestedFilename(), 'HAADF_Align-EELS.zip'); // no response filename
  const url=new URL((await request).url());
  assert.equal(url.searchParams.get('format'),'npy');
  assert.ok(Number.isInteger(JSON.parse(url.searchParams.get('indices')).x));
});

test('integrated line HAADF uses a draggable intensity profile, not a stretched raster', async t => {
  const {page} = await openFixture(t,undefined,state => Object.assign(state.nodes[1],{
    block_id:'eels_spatial_integrate', spectrum_preview:true, figures:[figure('integrated_2d_profile')],
    linked_figures:['linked_haadf','linked_eels'].map(slot_id=>({slot_id,title:slot_id}))}), 'root');
  await page.route('**/api/nodes/align/spectrum',route=>{
    const x=route.request().postDataJSON().x ?? 2;
    return route.fulfill({json:{indices:{x},axes:[{name:'x',size:5,value:x}], x:[1.5], display:{channel_step:.1}, curves:{'原始谱':[x]},
      haadf:{width:5,height:1,x_axis:'x',y_axis:null,x_coord:{scale:-1,offset:10,values:[10,9,7,4,3]},profile:[1,2,null,-1,3],y_label:'HAADF intensity (a.u.)'}}});
  });
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const surface=page.locator('.haadf-point-view svg'); await surface.locator('.haadf-profile').waitFor();
  await page.locator('.local-spectrum-plot .single-channel-point').waitFor();
  assert.equal(await surface.locator('image').count(),0);
  assert.equal(await page.locator('.fig-item[data-slot-id="integrated_2d_profile"]').count(),0);
  assert.deepEqual(await surface.locator('.plot-x-tick').allTextContents(),['10','7','3']);
  const rect=await surface.locator('.plot-frame').boundingBox();
  await page.mouse.move(rect.x+rect.width/2,rect.y+rect.height/2); await page.mouse.down();
  await page.mouse.move(rect.x+.98*rect.width,rect.y+rect.height*.8); await page.mouse.up();
  await page.waitForFunction(()=>document.querySelector('[aria-label="局部谱 x 索引"]').value==='4');
  assert.match(await surface.locator('.haadf-marker').getAttribute('aria-valuetext'),/x=4/);
});

for (const block of ['eels_image_clip','eels_image_partition']) test(`${block} stages integer channel edges on pointerup`, async t => {
  const {page,requests}=await openFixture(t,undefined,state=>Object.assign(state.nodes[1],{
    block_id:block,geometry_editor:true,figures:[],params_values:{line_axis:'q',ranges:{E:[1,4]},cuts:[],n_regions:2}}),'root');
  await page.route('**/api/nodes/align/geometry-editor',route=>route.fulfill({json:{axis:'q',title:'EELS',fixed:{x:2},
    grid:[{axis:'q',size:8,offset:-2,scale:.5,unit:'px'},{axis:'E',size:16,offset:0,scale:.1,unit:'eV'}],image:figure('qE').data_url}}));
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const svg=page.locator('.geometry-editor svg'); await svg.locator('[data-line="0"]').waitFor({state:'attached'});
  const point=async y=>svg.evaluate((s,y)=>{const p=new DOMPoint(250,y).matrixTransform(s.getScreenCTM());return [p.x,p.y];},y);
  await page.mouse.move(...await point(block==='eels_image_clip'?0:120)); await page.mouse.down();
  await page.mouse.move(...await point(60),{steps:4}); assert.equal(requests.filter(([m])=>m==='PATCH').length,0);
  assert.ok(!requests.some(([,u])=>u.endsWith('/execute')));
  const req=page.waitForRequest(r=>r.url().endsWith('/params'));
  await page.mouse.up();
  assert.deepEqual((await req).postDataJSON().params,block==='eels_image_clip'?{ranges:{E:[1,4],q:[2,8]}}:{cuts:[2]});
  await page.waitForFunction(() => APP_STATE.nodes[1].pending);
  assert.ok(!requests.some(([,u])=>u.endsWith('/execute')));
});

for (const reference of [false,true]) test(`ZLP search window: drag and type on ${reference?'reference':'measured'} input`, async t => {
  const [lo,hi]=['lo','hi'].map(side=>`${reference?'reference_':''}search_${side}_pct`);
  const {page,requests}=await openFixture(t,undefined,state=>Object.assign(state.nodes[1],{
    block_id:'zlp_energy_align',geometry_editor:true,figures:[],
    params_values:{ref_node_id:reference?'ref':'',[lo]:10,[hi]:35},
    params_schema:[lo,hi].map((name,i)=>({name,label:`${reference?'参考':''}寻峰${i?'终':'起'}点 (%)`,
      kind:reference?'number':'slider',default:i?35:10,min_val:0,max_val:i?95:60,step:reference?null:1}))
  }),'root');
  let guideReads=0;
  await page.route('**/api/nodes/align/geometry-editor',route=>{
    guideReads++;
    return route.fulfill({json:{axis:'E',title:'EELS',search_window:true,search_reference:reference,fixed:{x:3},
      grid:[{axis:'E',size:100,offset:4.8,scale:-.01,unit:'eV'}],
      profile:Array.from({length:100},(_,i)=>Math.exp(-.03*(i-27)**2))}});
  });
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const plot=page.locator('.geometry-editor svg');
  const first=plot.locator('[data-line="0"]'), last=plot.locator('[data-line="1"]');
  await plot.waitFor(); await first.waitFor({state:'attached'});
  assert.match(await plot.textContent(), /能量损失 ΔE \(eV\)/);
  assert.match(await page.locator('.geometry-editor p').textContent(), reference?/绑定参考输入谱/:/待校准输入谱/);
  const input=page.locator('.params-box input[type=number]').first();
  const start=await input.inputValue();
  assert.equal(start,'10');
  const point=async pct=>plot.evaluate((s,pct)=>{const p=new DOMPoint(pct*5,100).matrixTransform(s.getScreenCTM());return [p.x,p.y];},pct);
  const count=()=>requests.filter(([method])=>method==='PATCH').length;
  await page.mouse.move(...await point(10)); await page.mouse.down();
  await page.mouse.move(...await point(18),{steps:4});
  assert.equal(await first.getAttribute('aria-valuenow'),'18');
  assert.equal(count(),0);
  const drag=page.waitForRequest(r=>r.url().endsWith('/align/params'));
  await page.mouse.up();
  assert.deepEqual((await drag).postDataJSON().params,{[lo]:18});
  await page.waitForFunction(()=>document.querySelector('.params-box input[type=number]').value==='18');
  await input.fill('22');
  assert.equal(await first.getAttribute('aria-valuenow'),'18');
  assert.equal(count(),1);
  const typed=page.waitForRequest(r=>r.url().endsWith('/align/params'));
  await input.press('Enter');
  assert.deepEqual((await typed).postDataJSON().params,{[lo]:22});
  await page.waitForFunction(()=>document.querySelector('.geometry-editor [data-line="0"]').getAttribute('aria-valuenow')==='22');
  assert.equal(await input.evaluate(e=>e===document.activeElement),true);
  assert.equal(await last.getAttribute('aria-valuenow'),'35');
  await input.fill('40'); await input.press('Enter');
  assert.equal(await input.inputValue(),'22');
  assert.equal(count(),2);
  const stop=page.locator('.params-box input[type=number]').nth(1);
  const end=page.waitForRequest(r=>r.url().endsWith('/align/params'));
  await stop.fill('50'); await stop.blur();
  assert.deepEqual((await end).postDataJSON().params,{[hi]:50});
  await page.waitForFunction(()=>document.querySelector('.geometry-editor [data-line="1"]').getAttribute('aria-valuenow')==='50');
  assert.equal(guideReads,1);
  assert.ok(!requests.some(([,url])=>url.endsWith('/execute')));
});

test('Toolbox Pearson shows the same residual E–q overview in both scopes; only segments have handles', async t => {
  const {page,requests}=await openFixture(t,undefined,state=>{
    const n=state.nodes[1];
    Object.assign(n,{block_id:'zlp_toolbox_pearson',title:'扣背底',live_fit:true,q_background_size:12,geometry_editor:true,figures:[],
      params_values:{background_scope:'all',background_q_ranges:[]},params_schema:[
        {name:'background_scope',label:'扣背底范围',kind:'select',options:[{value:'all',label:'全区'},{value:'q_segments',label:'分段（沿 q 轴）'}]},
        {name:'background_q_ranges',label:'q 选区边界',kind:'hidden'}]});
  },'root');
  await page.route('**/align/geometry-editor',route=>route.fulfill({json:{axis:'q',title:'EELS',fixed:{x:2},background_overview:true,
    grid:[{axis:'q',size:12,offset:-2,scale:.25,unit:'1/Å'},{axis:'E',size:16,offset:0,scale:.1,unit:'eV'}],image:figure('qE').data_url}}));
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const mode=page.getByLabel('扣背底范围'), add=page.getByRole('button',{name:'＋ 添加选区'});
  const svg=page.locator('.geometry-editor svg');
  const patched=async (action,params)=>{
    const req=page.waitForRequest(r=>r.url().endsWith('/align/params'));
    const done=page.waitForResponse('**/align/execute');
    await action();
    assert.deepEqual((await req).postDataJSON().params,params);
    assert.ok((await done).ok());
    await page.waitForFunction(()=>!APP_STATE.nodes.find(n=>n.node_id==='align').pending);
  };
  assert.equal(await mode.inputValue(),'all');
  assert.equal(await add.count(),0);
  await page.getByLabel('残差 E–q 总图',{exact:true}).waitFor();
  const source = await svg.locator('image').getAttribute('href');
  assert.equal(await svg.locator('[data-line]').count(),0);
  assert.equal(await page.getByRole('button',{name:'重置边界'}).count(),0);
  await patched(()=>mode.selectOption('q_segments'),{background_scope:'q_segments'});
  await svg.waitFor();
  assert.equal(await svg.locator('[data-q-region]').count(),0);
  await patched(()=>add.click(),{background_q_ranges:[[4,8]]});
  await patched(()=>add.click(),{background_q_ranges:[[1,3],[4,8]]});
  const start=page.getByRole('spinbutton',{name:'q 选区 1 起点',exact:true});
  const stop=page.getByRole('spinbutton',{name:'q 选区 1 终点',exact:true});
  const count=()=>requests.filter(([m,u])=>m==='PATCH' && u.endsWith('/align/params')).length;
  const before=count();
  await stop.fill('6'); await stop.press('Enter'); // overlapping input is not submitted
  assert.equal(count(),before);
  await stop.fill('3'); await start.fill('0');
  assert.equal(count(),before);
  await patched(()=>start.press('Enter'),{background_q_ranges:[[0,3],[4,8]]});
  const point=async y=>svg.evaluate((s,y)=>{const p=new DOMPoint(250,y).matrixTransform(s.getScreenCTM());return [p.x,p.y];},y);
  await svg.locator('[data-line="3"]').waitFor({state:'attached'});
  await page.mouse.move(...await point(160)); await page.mouse.down();
  await page.mouse.move(...await point(200),{steps:5});
  assert.equal(count(),before+1);
  await patched(()=>page.mouse.up(),{background_q_ranges:[[0,3],[4,10]]});
  assert.equal(await page.getByRole('spinbutton',{name:'q 选区 2 终点',exact:true}).inputValue(),'10');
  await patched(()=>page.getByRole('button',{name:'移除 q 选区 1'}).click(),{background_q_ranges:[[4,10]]});
  await patched(()=>mode.selectOption('all'),{background_scope:'all'});
  assert.equal(await add.count(),0);
  await page.getByLabel('残差 E–q 总图',{exact:true}).waitFor();
  assert.equal(await svg.locator('image').getAttribute('href'),source);
  assert.equal(await svg.locator('[data-line], [data-q-region]').count(),0);
  await patched(()=>mode.selectOption('q_segments'),{background_scope:'q_segments'});
  assert.equal(await page.getByRole('spinbutton',{name:'q 选区 1 终点',exact:true}).inputValue(),'10');
});

test('4D E–q overview follows residual display crops on the calibrated grid without creating another image', async t => {
  const {page,requests} = await openFixture(t,undefined,state => {
    linkedSpectrum(state);
    const node = state.nodes[1];
    Object.assign(node,{axes:['y','x','q','E'],shape:[36,48,4,11],q_background_size:4,geometry_editor:true,
      energy_axis:{native:'eV',display:'meV',channel_step:.02}});
    Object.assign(node.params_values,{background_scope:'all',background_q_ranges:[[1,3]]});
    node.params_schema.push({name:'background_scope',label:'扣背底范围',kind:'select',options:[
      {value:'all',label:'全区'},{value:'q_segments',label:'分段（沿 q 轴）'},
    ]},{name:'background_q_ranges',label:'q 选区边界',kind:'hidden'});
  },'root');
  const E = [.1,.08,.06,.03,.02,0,-.02,-.03,-.06,-.08,-.1], x = E.map(v=>v*1000);
  let reads = 0;
  const requestsAt = [], palette = Buffer.alloc(256*4);
  for (let i=0;i<256;i++) palette.set([i,i,i,255],i*4);
  function guide(y,x) {
    const row = x===24 ? [1e6,1e6,10,20,30,NaN,40,50,60,1e6,1e6] : [1e6,1e6,-10,0,20,NaN,40,50,60,1e6,1e6];
    const values = Buffer.alloc(4*E.length*8);
    for (let i=0;i<4*E.length;i++) values.writeDoubleLE(row[i%E.length],i*8);
    return {axis:'q',title:'残差 E–q 总图',fixed:{y,x},background_overview:true,image:figure(`qE-${y}-${x}`).data_url,
      contrast:{values_f64le:values.toString('base64'),palette_rgba8:palette.toString('base64')},
      grid:[{axis:'q',size:4,offset:-1,scale:.5,unit:'1/Å'},{axis:'E',size:E.length,values:E,unit:'eV'}]};
  }
  await page.route('**/align/geometry-editor',route=>{ reads++; return route.fulfill({json:guide(18,24)}); });
  await page.route('**/align/spectrum',route=>{
    const body = route.request().postDataJSON(), {y=18,x:column=24,q=2} = body.indices || {};
    const key = `${y}:${column}`;
    requestsAt.push(body);
    return route.fulfill({json:{x,indices:{y,x:column,q},axes:[{name:'y',size:36},{name:'x',size:48},{name:'q',size:4}],energy_unit:'meV',
      haadf:{width:48,height:36,x_axis:'x',y_axis:'y',data_url:figure('HAADF').data_url},
      overview_key:key,eq_overview:body.overview_key===key ? undefined : guide(y,column),
      curves:{'原始谱':x.map(e=>1+Math.abs(e)),'残差':x.map(e=>e/25)}}});
  });
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const overview = page.locator('.geometry-editor svg'), raster = overview.locator('image');
  const cols = () => overview.locator('[data-energy-clip] rect').evaluateAll((rects,size)=>rects.map(r=>[
    Math.round(r.x.baseVal.value*size/500), Math.round((r.x.baseVal.value+r.width.baseVal.value)*size/500), r.height.baseVal.value,
  ]),E.length);
  const href = await raster.getAttribute('href');
  assert.deepEqual(await cols(),[[0,11,240]]);
  await page.getByText('显示裁剪区间',{exact:true}).click();
  const raw = page.getByRole('group',{name:'原谱＋拟合显示区间 (meV)',exact:true});
  const residual = page.getByRole('group',{name:'残差显示区间 (meV)',exact:true});
  const edit = async (group,side,value) => {
    const input = group.getByRole('spinbutton').nth(side);
    await input.fill(value); await input.press('Enter');
  };
  await edit(raw,0,'-60');
  assert.deepEqual(await cols(),[[0,11,240]],'The raw crop does not drive the overview');
  await edit(residual,0,'-60'); await edit(residual,1,'60');
  assert.deepEqual(await cols(),[[2,9,240]]);
  const cropPixels = overview.locator('canvas');
  await cropPixels.waitFor();
  const pixel = (col,row=0) => cropPixels.evaluate((c,[x,y])=>[...c.getContext('2d').getImageData(x,y,1,1).data],[col,row]);
  assert.deepEqual(await pixel(4),[102,102,102,255],'Bright out-of-window values do not set the new scale');
  assert.equal((await pixel(5))[3],0,'A missing selected channel stays transparent');
  assert.equal((await pixel(0))[3],0,'Excluded channels stay transparent');
  assert.equal(await raster.isVisible(),false,'Only the recolored image is shown');
  const plot = page.locator('.local-residual-plot');
  await plot.press('Enter');
  assert.equal(await page.locator('.spectrum-view[data-zoom]').getByLabel('残差 E–q 总图').count(),1);
  assert.ok(await overview.isVisible());
  const line = plot.locator('.display-range-boundary').first();
  const start = Number(await line.getAttribute('x1'));
  const p = await svgPoint(plot,start,140), q = await svgPoint(plot,start+50,140);
  await page.mouse.move(p.x,p.y); await page.mouse.down(); await page.mouse.move(q.x,q.y,{steps:4});
  assert.deepEqual(await cols(),[[2,8,240]],'The energy crop updates before releasing the residual handle');
  await page.waitForFunction(()=>document.querySelector('.eq-overview-contrast canvas').getContext('2d').getImageData(4,0,1,1).data[0]===128);
  await page.mouse.up();
  const set = ranges => page.evaluate(ranges=>document.querySelector('.spectrum-view').setDisplayRanges('residual',ranges),ranges);
  await set([[-60,-20],[20,60]]);
  assert.deepEqual(await cols(),[[2,5,240],[6,9,240]],'Disjoint windows mask columns on one fixed q/E grid');
  await page.waitForFunction(()=>document.querySelector('.eq-overview-contrast canvas').getContext('2d').getImageData(4,0,1,1).data[0]===102);
  assert.deepEqual(await pixel(6),[153,153,153,255],'Disjoint windows share one intensity scale');
  await page.keyboard.press('Escape');
  assert.deepEqual(await cols(),[[2,5,240],[6,9,240]]);
  await set([]);
  assert.deepEqual(await cols(),[[0,11,240]],'Clearing residual ranges restores the overview');
  assert.equal(await raster.isVisible(),true);
  assert.equal(await cropPixels.isVisible(),false);
  const numeric = page.locator('.residual-pane .plot-crop input');
  await numeric.first().fill('20'); await numeric.last().fill('60'); await numeric.last().press('Enter');
  assert.deepEqual(await cols(),[[2,5,240]],'The residual numeric crop also selects energy columns');
  assert.equal(await raster.getAttribute('href'),href);
  assert.equal(await raster.count(),1);
  assert.equal(await overview.locator('[data-line]').count(),0);
  assert.equal(reads,1,'Display edits do not re-fetch or re-encode the raster');
  assert.equal(requests.filter(([m,url])=>m==='PATCH' || url.endsWith('/execute')).length,0);

  const haadf = page.getByRole('img',{name:'HAADF 局部谱位置图'});
  const spot = await svgPoint(haadf,4.5,6.5);
  await page.mouse.click(spot.x,spot.y);
  await page.waitForFunction(()=>document.querySelector('.geometry-editor p').textContent.includes('y=6, x=4'));
  await page.waitForFunction(()=>document.querySelector('.eq-overview-contrast canvas').getContext('2d').getImageData(2,0,1,1).data[0]===64);
  assert.deepEqual(await cols(),[[2,5,240]],'The same crop is applied after moving the HAADF point');
  const axis = page.getByLabel('局部谱 q 索引');
  await axis.fill('1'); await axis.press('Enter');
  await page.waitForFunction(()=>document.querySelector('.spectrum-view').exportIndices().q===1);
  assert.equal(requestsAt.at(-1).overview_key,'6:4','Changing q alone reuses the full local q–E plane');
  assert.notEqual(await raster.getAttribute('href'),href);
  assert.equal(reads,1);

  const mode = page.getByLabel('扣背底范围');
  await mode.selectOption('q_segments');
  const region = overview.locator('[data-q-region]');
  await region.waitFor({state:'attached'});
  await page.waitForFunction(()=>document.querySelector('.geometry-editor [data-energy-clip] rect')?.x.baseVal.value > 0);
  assert.deepEqual(await cols(),[[2,5,240]],'The same energy crop persists when enabling q editing');
  assert.equal(await region.getAttribute('clip-path'),await raster.getAttribute('clip-path'));
  assert.equal(await overview.locator('[data-line]').count(),2,'The independent q handles remain available');
  assert.equal(await raster.count(),1);
});

test('linked image viewers omit operation tutorials in normal and enlarged views', async t => {
  for (const block of ['ingest_synchronized', 'zlp_energy_align', 'zlp_exppoly2']) {
    await t.test(block, async t => {
      const initial = block === 'ingest_synchronized' ? 'root' : 'align';
      const {page} = await openFixture(t, undefined, state => {
        if (block === 'zlp_exppoly2') linkedSpectrum(state);
        else Object.assign(state.nodes[initial === 'root' ? 0 : 1], {block_id:block, spectrum_preview:true});
      }, initial);
      const plot = page.locator('.local-spectrum-plot');
      await plot.locator('.plot-frame').waitFor();
      assert.equal(await page.locator('.spectrum-guide').count(), 0);
      assert.doesNotMatch(await page.locator('.spectrum-view').textContent(), /拖动 HAADF|Ctrl \+ 拖动|双击任一图|未做空间积分|y=18|x=24/);
      assert.equal(await page.locator('.spectrum-status').isVisible(), false);
      assert.equal(await page.getByLabel('局部谱 x 索引').inputValue(), '24');
      await plot.press('Enter');
      assert.equal(await page.locator('.spectrum-view[data-zoom] .spectrum-guide').count(), 0);
      await page.keyboard.press('Escape');
      assert.equal(await page.locator('.spectrum-view[data-zoom]').count(), 0);
    });
  }
});

test('freehand region uses cropped raster coordinates even with viewport letterboxing',async t=>{
  const {page}=await openFixture(t,undefined,state=>{
    Object.assign(state.nodes[3],{block_id:'auto_partition',geometry_editor:true,params_values:{method:'manual',n_regions:2}});
  },'root');
  await page.route('**/api/nodes/partition/geometry-editor', route => route.fulfill({json:{
    shape:[36,48], image:figure('guide').data_url, cuts:[.5], haadf_guide:true,
    grid:[{axis:'y',size:36,offset:-7,scale:.5,unit:'nm'},{axis:'x',size:48,offset:100,scale:-2,unit:'nm'}],
  }}));
  await page.locator('.workflow-node[data-node-id="partition"]').click();
  const svg=page.locator('.geometry-editor svg');await svg.waitFor();
  const gridNote = await page.locator('.geometry-editor p').textContent();
  assert.match(gridNote,/左下为原点.*y: 0…17\.5 nm；x: 0…94 nm/);
  assert.doesNotMatch(gridNote,/拖画|拖动|新增边界/);
  await svg.evaluate(el=>{el.style.width='340px';el.style.height='130px';});await svg.scrollIntoViewIfNeeded();
  const points=await svg.locator('g').evaluate(g=>[[.1,.1],[.8,.1],[.8,.7],[.1,.7]].map(([x,y])=>{
    const p=new DOMPoint(x,y).matrixTransform(g.getScreenCTM());return [p.x,p.y];}));
  const req=page.waitForRequest(r=>r.url().endsWith('/params'));
  await page.mouse.move(...points[0]);await page.mouse.down();for(const p of points.slice(1))await page.mouse.move(...p);await page.mouse.up();
  const [poly]=(await req).postDataJSON().params.polygons;
  assert.ok(Math.abs(poly[0][0]-.1)<.01 && Math.abs(poly[0][1]-.1)<.01);
  assert.ok(Math.abs(poly.at(-1)[0]-.1)<.01 && Math.abs(poly.at(-1)[1]-.7)<.01);
});

test('workflow repository selects, imports, renames and deletes files without running the tree', async t => {
  const makeFile = (name, node_count = 1) => ({name, filename: name + '.workflow.json', node_count});
  const original = makeFile('原流程', 5), other = makeFile('另一流程', 3);
  let files = [original, other], active = null;
  const {page, requests} = await openFixture(t, undefined, () => {}, 'root', files);
  const actions = [];
  await page.route('**/api/recipes/**', async route => {
    const action = route.request().url().split('/').pop(), body = route.request().postDataJSON();
    actions.push([action, body]);
    if (action === 'load') {
      if (body.filename === other.filename) return route.fulfill({status:400, json:{detail:'模拟导入失败'}});
      active = body.filename;
      return route.fulfill({json:{state:{...fixture('-imported'), recipe_filename:active,
        export_settings:{image_format:'svg', data_format:'mat'}}}});
    }
    if (action === 'save') {
      if (!body.overwrite) files = [...files, makeFile(body.name, 5)];
      active = body.overwrite || files.at(-1).filename;
      return route.fulfill({json:{saved:active, recipes:files}});
    }
    if (action === 'rename') {
      if (files.some(file => file.name === body.name)) return route.fulfill({status:400, json:{detail:'同名文件已存在'}});
      files = files.map(file => file.filename === body.filename ? makeFile(body.name, file.node_count) : file);
    } else if (action === 'delete') files = files.filter(file => file.filename !== body.filename);
    return route.fulfill({json:{recipe_filename:active, recipes:files}});
  });

  const open = page.getByRole('button', {name:'流程仓库'}), library = page.getByRole('dialog', {name:'流程仓库'});
  const importButton = library.getByRole('button', {name:'导入流程'}), fileDialog = page.locator('#recipe-file-dialog');
  const save = page.getByRole('button', {name:'保存流程'}), saveChoice = page.locator('#recipe-save-choice');
  await open.click();
  assert.deepEqual(await library.getByRole('columnheader').allTextContents(), ['名称', '积木数', '文件名']);
  assert.equal(await importButton.isDisabled(), true);
  assert.equal(await library.getByRole('cell', {name:'3', exact:true}).count(), 1);
  await library.getByRole('button', {name:other.name}).click();
  assert.equal(await library.getByRole('button', {name:other.name, pressed:true}).count(), 1);
  assert.deepEqual(actions, []);
  await importButton.click();
  await library.getByRole('alert').waitFor();
  assert.match(await library.getByRole('alert').textContent(), /模拟导入失败/);
  assert.equal(await page.locator('.workflow-node[data-node-id="root"]').count(), 1);
  await library.getByRole('button', {name:original.name}).dblclick();
  await library.waitFor({state:'hidden'});
  assert.equal(await page.locator('.workflow-node[data-node-id="root-imported"]').count(), 1);
  assert.equal(await page.getByLabel('全局图片导出格式').inputValue(), 'svg');
  assert.equal(await page.getByLabel('全局数据导出格式').inputValue(), 'mat');

  await save.click(); await saveChoice.getByRole('button', {name:'取消'}).click();
  assert.deepEqual(actions.map(([action]) => action), ['load', 'load']);
  await save.click(); await saveChoice.getByRole('button', {name:'覆盖原流程'}).click();
  await page.waitForFunction(() => document.querySelector('#toast').textContent.startsWith('已保存流程'));
  assert.equal(actions.at(-1)[1].overwrite, original.filename);

  await open.click();
  assert.equal(await library.getByRole('button', {name:original.name, pressed:true}).count(), 1);
  await library.getByRole('button', {name:other.name}).click();
  const rename = library.getByRole('button', {name:'重命名'});
  const deleteFile = library.getByRole('button', {name:'删除', exact:true});
  await rename.click();
  const nameInput = fileDialog.getByLabel('流程名称');
  assert.equal(await nameInput.inputValue(), other.name);
  await nameInput.fill(original.name);
  await nameInput.press('Enter');
  await library.getByRole('alert').waitFor();
  assert.match(await library.getByRole('alert').textContent(), /同名文件/);
  await rename.click();
  await nameInput.fill('改名后');
  await nameInput.press('Enter');
  await library.getByRole('button', {name:'改名后', pressed:true}).waitFor();
  await deleteFile.click();
  await fileDialog.getByRole('button', {name:'取消'}).click();
  assert.equal(actions.at(-1)[0], 'rename');
  await deleteFile.click();
  await fileDialog.getByRole('button', {name:'确认删除'}).click();
  await library.getByRole('button', {name:'改名后'}).waitFor({state:'detached'});
  assert.deepEqual(actions.at(-1), ['delete', {filename:'改名后.workflow.json'}]);
  assert.equal(await page.evaluate(() => APP_STATE.recipe_filename), original.filename);
  assert.equal(await page.locator('.workflow-node[data-node-id="root-imported"]').count(), 1);
  assert.deepEqual(actions.filter(([action]) => action === 'load').map(([,body]) => body.filename), [other.filename, original.filename]);

  await page.keyboard.press('Escape');
  await library.waitFor({state:'hidden'});
  assert.equal(await open.evaluate(el => el === document.activeElement), true);
  await save.click(); await saveChoice.getByRole('button', {name:'另存为'}).click();
  await nameInput.fill('保留为副本');
  await nameInput.press('Enter');
  await page.waitForFunction(() => APP_STATE.recipe_filename === '保留为副本.workflow.json');
  assert.equal(actions.at(-1)[1].overwrite, null);
  assert.ok(!requests.some(([,url]) => url.endsWith('/execute') || url === '/api/play'));
});

test('workflow repository fits a narrow screen and disables file actions when empty', async t => {
  const {page} = await openFixture(t, {width:390,height:700});
  await page.getByRole('button', {name:'流程仓库'}).click();
  const library = page.getByRole('dialog', {name:'流程仓库'});
  const rect = await library.boundingBox();
  assert.ok(rect.x >= 0 && rect.y >= 0 && rect.x + rect.width <= 390 && rect.y + rect.height <= 700);
  assert.equal(await library.getByText('暂无已保存流程。', {exact:false}).isVisible(), true);
  for (const label of ['预览流程图', '导入流程', '重命名', '删除']) {
    assert.equal(await library.getByRole('button', {name:label, exact:true}).isDisabled(), true);
  }
});

test('workflow repository previews the selected saved graph without touching the current tree', async t => {
  const files = ['分支 & 对比', '未找到的流程'].map(name => ({name, filename:name + '.workflow.json', node_count:6}));
  const {page, requests} = await openFixture(t, {width:390,height:700}, () => {}, 'align', files);
  const graph = [
    ['root','ingest_synchronized',null,[]],
    ['ref','ingest_zlp_reference',null,[]],
    ['part','auto_partition','root',['root']],
    ['area','partition_area','part',['part']],
    ['compare','cross_branch_compare','area',['area','ref']],
    ['out','export_sink','root',['compare']],
  ].map(([node_id,block_id,parent_id,input_ids]) => ({
    node_id, block_id, parent_id, input_ids, title:node_id === 'area' ? 'area 2' : block_id,
  }));
  const previews = [];
  await page.route('**/api/recipes/preview?*', route => {
    const url = new URL(route.request().url());
    previews.push([route.request().method(), url.searchParams.get('filename')]);
    return url.searchParams.get('filename') === files[0].filename ? route.fulfill({json:{nodes:graph}})
      : route.fulfill({status:400, json:{detail:'流程文件已不存在'}});
  });
  const current = await page.evaluate(() => ({state:APP_STATE, node:ACTIVE_NODE_ID}));
  const activeTree = await page.locator('#tree-canvas-root .tree-content').elementHandle();
  await page.getByRole('button', {name:'流程仓库'}).click();
  const library = page.getByRole('dialog', {name:'流程仓库'});
  const previewButton = library.getByRole('button', {name:'预览流程图'});
  assert.equal(await previewButton.isDisabled(), true);
  await library.getByRole('button', {name:files[0].name}).click();
  assert.deepEqual(previews, []);
  await previewButton.click();
  const preview = page.getByRole('dialog', {name:'流程图预览 · 分支 & 对比'});
  const viewport = preview.getByRole('region', {name:'流程图，可滚动查看'});
  await viewport.locator('.workflow-endpoint.is-positioned').waitFor();
  assert.equal(await viewport.locator('.workflow-node').count(), graph.length);
  assert.equal(await viewport.locator('.comparison-link .edge-line').count(), 2);
  assert.equal(await viewport.locator('.collector .edge-line').count(), 1);
  assert.equal(await viewport.getByText('area 2', {exact:true}).count(), 2); // box and comparison input
  assert.equal(await viewport.locator('button, .edge-hit, [aria-current]').count(), 0);
  assert.equal(await viewport.evaluate(el => el.scrollWidth > el.clientWidth), true);
  await page.keyboard.press('Escape');
  await preview.waitFor({state:'hidden'});
  assert.equal(await previewButton.evaluate(el => el === document.activeElement), true);
  assert.equal(await library.getByRole('button', {name:files[0].name, pressed:true}).count(), 1);

  await library.getByRole('button', {name:files[1].name}).click();
  await previewButton.click();
  const failed = page.getByRole('dialog', {name:'流程图预览 · 未找到的流程'});
  await failed.getByRole('alert').waitFor();
  assert.match(await failed.getByRole('alert').textContent(), /流程文件已不存在/);
  assert.equal(await failed.locator('.workflow-node').count(), 0);
  await failed.getByRole('button', {name:'关闭预览'}).click();
  assert.deepEqual(previews, files.map(file => ['GET', file.filename]));
  assert.equal(await page.evaluate(el => el === document.querySelector('#tree-canvas-root .tree-content'), activeTree), true);
  assert.deepEqual(await page.evaluate(() => ({state:APP_STATE, node:ACTIVE_NODE_ID})), current);
  assert.deepEqual(requests, [['GET', '/api/bootstrap']]);
});

test('geometry previews stay silent off-card; a band drag and plus each commit once', async t=>{
  const {page,requests}=await openFixture(t,undefined,state=>{
    Object.assign(state.nodes[1],{block_id:'haadf_row_align',spectrum_preview:true});
    Object.assign(state.nodes[3],{geometry_editor:true,block_id:'auto_partition',
      figures:[figure('partition_haadf_overlay'),figure('partition_mask_map')],
      params_values:{method:'manual',one_direction:true,n_regions:2}});
  },'root');
  const calls=()=>requests.filter(([,u])=>u.endsWith('/geometry-editor')||u.endsWith('/spectrum')).length;
  assert.equal(calls(),0);
  await page.locator('[data-node-id="align"].workflow-node').click();
  await page.locator('.local-spectrum-plot .plot-frame').waitFor();
  assert.equal(await page.locator('.geometry-editor').count(),0);
  await page.locator('[data-node-id="partition"].workflow-node').click();
  const editor=page.locator('.geometry-editor svg');await editor.waitFor();
  const tiles = await page.locator('.geometry-editor, .fig-item').evaluateAll(items => items.map(item => item.getBoundingClientRect().toJSON()));
  assert.equal(tiles.length, 3);
  assert.ok(tiles.every(tile => tile.y === tiles[0].y) && tiles[2].left >= tiles[1].right);
  await editor.scrollIntoViewIfNeeded();
  assert.doesNotMatch(await page.locator('.geometry-editor p').textContent(),/拖画|拖动|新增边界/);
  const r=await editor.boundingBox();await page.mouse.move(r.x+r.width/2,r.y+r.height/2);await page.mouse.down();
  await page.mouse.move(r.x+r.width*.7,r.y+r.height/2,{steps:5});
  assert.equal(requests.filter(([m])=>m==='PATCH').length,0);
  const sent=page.waitForRequest(req=>req.url().endsWith('/params'));await page.mouse.up();assert.ok((await sent).postDataJSON().params.cuts[0]>.65);
  await page.waitForFunction(()=>APP_STATE.nodes.find(n=>n.node_id==='partition').params_values.cuts?.[0]>.65);
  const add=page.waitForRequest(req=>req.url().endsWith('/params'));await page.getByText('＋ 边界',{exact:true}).click();assert.equal((await add).postDataJSON().params.n_regions,3);
  await page.waitForFunction(()=>APP_STATE.nodes.find(n=>n.node_id==='partition').params_values.n_regions===3);
  await page.locator('[data-node-id="root"].workflow-node').click(); const before=calls();await page.waitForTimeout(300);assert.equal(calls(),before);
});

async function holdAlignExecution(t, page) {
  const gate = Promise.withResolvers();
  t.after(gate.resolve);
  await page.route('**/align/execute', async route => { await gate.promise; await route.fallback(); });
  return gate.resolve;
}

async function assertFits(page) {
  const sizes = await page.evaluate(() => ({
    width: innerWidth, height: innerHeight, scrollWidth: document.documentElement.scrollWidth, scrollHeight: document.documentElement.scrollHeight,
    images: Array.from(document.querySelectorAll('.fig-item .fig-img')).map(image => ({
      ...image.getBoundingClientRect().toJSON(), fit: getComputedStyle(image).objectFit,
    })),
  }));
  assert.ok(sizes.scrollWidth <= sizes.width, JSON.stringify(sizes));
  assert.ok(sizes.scrollHeight <= sizes.height, JSON.stringify(sizes));
  for (const image of sizes.images) {
    assert.ok(image.top > 0 && image.bottom <= sizes.height);
    assert.ok(image.right <= sizes.width && image.left >= 0);
    assert.ok(image.width > 45 && image.height > 90, JSON.stringify(sizes));
    assert.equal(image.fit, 'contain');
  }
}

for (const [width, height] of [[1920, 1080], [1440, 900], [1366, 768], [1280, 720], [1024, 768], [390, 844]]) {
  test(`viewport ${width}×${height}: controls and fitted preview stay on one page`, async t => {
    const { page } = await openFixture(t, { width, height });
    assert.equal(await page.locator('.block-card').count(), 1);
    assert.equal(await page.locator('.workflow-node').count(), 5);
    await assertFits(page);
    const sidebar = await page.locator('#node-inspector').boundingBox();
    const stage = await page.locator('.figure-stage').boundingBox();
    const workflow = await page.locator('.workflow-pane').boundingBox();
    assert.equal(sidebar.y, stage.y);
    assert.ok(Math.abs(sidebar.y + sidebar.height - workflow.y - workflow.height) < 1);
    assert.equal(stage.x, workflow.x);
    assert.equal(stage.width, workflow.width);
    assert.ok(sidebar.x + sidebar.width < stage.x && stage.y + stage.height < workflow.y);
    assert.ok(sidebar.width <= 226);
    if (width >= 1024) {
      const tree = await page.locator('#tree-canvas-root').boundingBox();
      assert.ok(tree.height >= height * 0.45, JSON.stringify({tree, workflow}));
    }
    assert.equal(await page.locator('.topbar, .workspace-toolbar, #btn-toggle-export').count(), 0);
    await assertFits(page);
  });
}
test('a committed fit parameter starts automatically without a timer or execute button', async t => {
  const {page} = await openFixture(t, undefined, linkedSpectrum);
  assert.equal(await page.locator('.btn-execute').count(), 0);
  assert.match(await page.locator('.workflow-node.active').getAttribute('title'), /实时拟合.*常驻/);
  const now = Date.now();
  await page.clock.install({time: now});
  await page.clock.pauseAt(now + 1000);
  const [response] = await Promise.all([
    page.waitForResponse('**/align/execute', {timeout:3000}),
    page.evaluate(() => patchNodeParam('align', {primary_windows:[[-61,-20],[20,60]]})),
  ]);
  assert.ok(response.ok());
  assert.equal(await page.evaluate(async () => {
    await Live.drained();
    return APP_STATE.nodes[1].metrics['更新版本'];
  }), 1);
});

test('a regular slider stages changes until explicit execution; its output can be opened', async t => {
  const { page, requests } = await openFixture(t);
  const slider = page.getByLabel('检视行', { exact: true });
  const originalInput = await slider.elementHandle();
  await slider.focus();
  await slider.press('ArrowRight');
  await page.waitForFunction(() => APP_STATE.nodes[1].pending);
  assert.equal(await page.evaluate(el => el === document.activeElement, originalInput), true);
  assert.match(await page.locator('.metrics-bar').textContent(), /更新版本: 0/);
  assert.ok(!requests.some(([,url]) => url.endsWith('/execute') || url.endsWith('/fit-jobs')));
  await page.locator('.btn-execute').click();
  await page.waitForFunction(() => document.querySelector('.fig-item[data-slot-id="row"] img').alt === 'row · revision 13');
  assert.equal(await page.getByLabel('检视行 数值', { exact: true }).inputValue(), '13');
  assert.match(await page.locator('.metrics-bar').textContent(), /更新版本: 1/);
  const source = await page.locator('.fig-item[data-slot-id="row"] img').getAttribute('src');
  await page.locator('.fig-item[data-slot-id="row"] img').click();
  assert.equal(await page.locator('#lightbox-img').getAttribute('src'), source);
  assert.equal(await page.locator('#lightbox-img').getAttribute('alt'), 'row · revision 13');
  assert.equal(await page.locator('#lightbox-modal').getByText('row · revision 13').count(), 0);
});

test('output slots stay published until manual execution finishes', async t => {
  const { page } = await openFixture(t);
  const slider = await page.getByLabel('检视行', { exact: true }).elementHandle();
  await slider.focus();
  await page.evaluate(() => patchNodeParam('align', { show_diff: false }, true));
  assert.equal(await page.locator('.fig-item').count(), 2);
  assert.equal(await page.evaluate(el => el === document.activeElement, slider), true);
  await page.locator('.btn-execute').click();
  await page.waitForFunction(() => document.querySelectorAll('.fig-item').length === 1);
  await page.evaluate(() => patchNodeParam('align', {show_diff:true}));
  assert.equal(await page.locator('.fig-item').count(), 1);
  await page.locator('.btn-execute').click();
  await page.waitForFunction(() => document.querySelectorAll('.fig-item').length === 2);
});

test('mouse dragging continues across live preview responses without replacing the slider', async t => {
  const { page } = await openFixture(t);
  const slider = page.getByLabel('检视行', { exact: true });
  const originalInput = await slider.elementHandle();
  await slider.scrollIntoViewIfNeeded();
  const bounds = await slider.boundingBox();
  const y = bounds.y + bounds.height / 2;
  await page.mouse.move(bounds.x + bounds.width * 0.35, y);
  await page.mouse.down();
  try {
    for (const ratio of [0.6, 0.8]) {
      await page.mouse.move(bounds.x + bounds.width * ratio, y, { steps: 5 });
      assert.equal(await page.locator('.fig-item[data-slot-id="row"] img').getAttribute('alt'), 'row · revision 12');
      assert.equal(await page.evaluate(el => el === document.activeElement, originalInput), true);
      await assertFits(page);
    }
  } finally {
    await page.mouse.up();
  }
});

test('recompute preserves selected node/figure; navigation does not call the API', async t => {
  const { page, requests } = await openFixture(t);
  const slider = page.getByLabel('最大位移 (px)', { exact: true });
  await slider.focus();
  await slider.press('ArrowRight');
  await page.waitForFunction(() => APP_STATE.nodes[1].pending);
  await page.locator('.btn-execute').click();
  await page.waitForFunction(() => document.querySelector('.metrics-bar').textContent.includes('更新版本: 1'));
  assert.equal(await page.locator('.workflow-node.active').getAttribute('data-node-id'), 'align');
  assert.equal(await page.getByLabel('最大位移 (px)', { exact: true }).inputValue(), '11');
  const requestCount = requests.length;
  await page.locator('.workflow-node[data-node-id="integrate"]').click();
  assert.match(await page.locator('.block-title').textContent(), /全谱积分/);
  await page.locator('.workflow-node[data-node-id="align"]').click();
  assert.equal(requests.length, requestCount);
});

test('long parameter lists scroll independently of the preview', async t => {
  const { page } = await openFixture(t, { width: 1280, height: 720 }, state => {
    const params = state.nodes[1].params_schema;
    for (let i = 0; i < 24; i++) params.push({ ...params[1], name: `extra_${i}`, label: `额外参数 ${i}` });
  });
  const before = await page.locator('.fig-item img').first().boundingBox();
  const rows = await page.locator('.params-box > .param-row').evaluateAll(items => items.map(item => item.getBoundingClientRect().toJSON()));
  assert.ok(rows.every((row, i) => row.x === rows[0].x && (!i || row.top >= rows[i-1].bottom)));
  await page.locator('.params-panel').evaluate(el => { el.scrollTop = el.scrollHeight; });
  assert.ok(await page.locator('.params-panel').evaluate(el => el.scrollTop > 0));
  assert.deepEqual(await page.locator('.fig-item img').first().boundingBox(), before);
  const del = await page.locator('.btn-snap-plus').boundingBox();
  const heading = await page.locator('.inspector-heading').boundingBox();
  const status = await page.locator('#project-status').boundingBox();
  assert.ok(heading.y >= status.y + status.height - 1);
  assert.ok(del.y >= heading.y && del.y + del.height <= heading.y + heading.height);
  assert.equal(await page.locator('.params-panel .block-actions').count(), 0);
  await assertFits(page);
});

test('each figure owns image data and PPT checks and page numbers outside the inspector', async t => {
  const { page } = await openFixture(t);
  assert.equal(await page.locator('.params-panel .fig-toolbar, .figure-options').count(), 0);
  assert.equal(await page.locator('.fig-item > .fig-toolbar').count(), 2);
  const row = page.locator('.fig-toolbar[data-slot-id="row"]');
  assert.doesNotMatch(await row.textContent(), /row · revision/);
  assert.equal(await row.getByRole('button', {name:'row · revision 12 即时导出图片'}).count(), 1);
  await row.locator('input[type="number"]').fill('3');
  await row.locator('input[type="number"]').press('Tab');
  await page.waitForFunction(() => APP_STATE.export_cart.length === 2);
  await page.locator('.workflow-node[data-node-id="root"]').click();
  await page.locator('.workflow-node[data-node-id="align"]').click();
  assert.equal(await row.locator('input[data-target="ppt"]').isChecked(), true);
  assert.equal(await row.locator('input[type="number"]').inputValue(), '3');
  assert.equal(await row.locator('input[type="checkbox"]').count(), 3);
  assert.equal(await page.locator('.params-panel .figure-page, .params-panel .figure-data-download').count(), 0);
});

test('deleting nodes selects the surviving parent; a replaced workflow chooses a valid node', async t => {
  const { page } = await openFixture(t);
  await page.locator('.workflow-node[data-node-id="compare"]').click();
  await page.locator('#btn-delete-selected').click();
  await page.locator('#btn-confirm-delete').click();
  await page.waitForFunction(() => document.querySelector('.workflow-node.active').dataset.nodeId === 'partition');
  await page.locator('#btn-delete-selected').click();
  await page.locator('#btn-confirm-delete').click();
  await page.waitForFunction(() => document.querySelector('.workflow-node.active').dataset.nodeId === 'align');
  assert.equal(await page.locator('.workflow-node').count(), 3);
  await page.evaluate(state=>applyState(state),fixture('-new'));
  await page.waitForFunction(() => document.querySelector('.workflow-node.active').dataset.nodeId === 'root-new');
  await assertFits(page);
});

test('tree deletion can bypass one incompatible step without dropping its children', async t => {
  const {page, requests} = await openFixture(t, undefined, state => {
    Object.assign(state.nodes[1], {can_bypass:true, execution_blocker:'需要 t 轴', status:'blocked'});
  });
  assert.equal(await page.locator('.btn-execute').isDisabled(), true);
  await page.locator('#btn-delete-selected').click();
  assert.equal(await page.locator('#bypass-choice').isVisible(), true);
  assert.match(await page.locator('#bypass-choice legend').textContent(), /是否同时删除后续块/);
  assert.equal(await page.locator('#keep-children').isChecked(), true);
  assert.equal(await page.locator('#delete-affected li').count(), 1);
  await page.locator('#delete-children').check();
  assert.equal(await page.locator('#delete-affected li').count(), 4);
  await page.locator('#keep-children').check();
  assert.equal(await page.locator('#delete-affected li').count(), 1);
  await page.locator('#btn-confirm-delete').click();
  await page.waitForFunction(() => !APP_STATE.nodes.some(n => n.node_id === 'align'));
  assert.deepEqual(await page.evaluate(() => APP_STATE.nodes.filter(n => n.parent_id === 'root').map(n => n.node_id)), ['integrate','partition']);
  assert.ok(!requests.some(([,url]) => url.endsWith('/execute')));
});

test('delete selected stays red and explicitly supports deleting the subsequent blocks', async t => {
  const {page, requests} = await openFixture(t, undefined, state => { state.nodes[1].can_bypass = true; });
  const button = page.locator('#btn-delete-selected');
  assert.equal(await button.evaluate(el => getComputedStyle(el).color), 'rgb(185, 28, 28)');
  await button.hover();
  assert.equal(await button.evaluate(el => getComputedStyle(el).color), 'rgb(185, 28, 28)');
  await button.click();
  await page.getByRole('radio', {name:'同时删除当前块及后续块', exact:true}).check();
  assert.equal(await page.locator('#delete-affected li').count(), 4);
  assert.match(await page.locator('#delete-message').textContent(), /共 4 个块/);
  assert.equal(requests.filter(([method]) => method === 'DELETE').length, 0);
  const deletion = page.waitForRequest(req => req.method() === 'DELETE');
  await page.locator('#btn-confirm-delete').click();
  assert.equal(new URL((await deletion).url()).searchParams.has('keep_children'), false);
  await page.waitForFunction(() => APP_STATE.nodes.length === 1);
  assert.equal(await page.locator('.workflow-node').getAttribute('data-node-id'), 'root');
});

test('leaf deletion omits the subsequent-block choice; cancelling a branch deletion resets it', async t => {
  const {page, requests} = await openFixture(t, undefined, state => { state.nodes[1].can_bypass = true; });
  await page.locator('#btn-delete-selected').click();
  await page.locator('#delete-children').check();
  await page.locator('#btn-cancel-delete').click();
  await page.locator('#btn-delete-selected').click();
  assert.equal(await page.locator('#keep-children').isChecked(), true);
  await page.keyboard.press('Escape');
  await page.locator('.workflow-node[data-node-id="integrate"]').click();
  await page.locator('#btn-delete-selected').click();
  assert.equal(await page.locator('#bypass-choice').isVisible(), false);
  assert.match(await page.locator('#delete-message').textContent(), /仅删除/);
  assert.equal(await page.locator('#delete-affected li').count(), 1);
  await page.locator('#btn-cancel-delete').click();
  assert.equal(requests.filter(([method]) => method === 'DELETE').length, 0);
});

test('unsafe deletion explains why subsequent blocks cannot be kept, without silently changing a confirmed scope', async t => {
  const {page, requests} = await openFixture(t, undefined, state => { state.nodes[1].can_bypass = true; });
  await page.locator('#btn-delete-selected').click();
  assert.equal(await page.locator('#keep-children').isChecked(), true);
  await page.evaluate(() => {
    const state = structuredClone(APP_STATE);
    state.nodes[1].can_bypass = false;
    applyState(state);
  });
  await page.locator('#btn-confirm-delete').click();
  await page.locator('#delete-error:not([hidden])').waitFor();
  assert.equal(requests.filter(([method]) => method === 'DELETE').length, 0);
  assert.equal(await page.locator('#keep-children').isDisabled(), true);
  assert.equal(await page.locator('#delete-children').isChecked(), true);
  assert.match(await page.locator('#bypass-note').textContent(), /无法安全保留/);
  assert.equal(await page.locator('#delete-affected li').count(), 4);
  await page.locator('#btn-cancel-delete').click();
  await page.locator('#btn-clear-tree').click();
  assert.equal(await page.locator('#bypass-choice').isVisible(), false);
  await page.locator('#btn-cancel-delete').click();
});

test('replace selected uses the upstream catalog and preserves the selected ID, downstream settings and references', async t => {
  const {page, requests} = await openFixture(t, undefined, state => {
    state.nodes[1].block_id = 'haadf_row_align';
    state.nodes[4].params_values.ref_node_ids = ['align'];
    state.nodes[2].figures[0].checked = true;
    state.nodes[2].figures[0].slide_page = 3;
  });
  const before = await page.evaluate(() => structuredClone(APP_STATE));
  await page.route('**/api/catalog/root', route => route.fulfill({json:{upstream_axes:['y','x','E'], blocks:[
    {block_id:'haadf_row_align', category:'geometry'},
    {block_id:'ingest_synchronized', category:'ingest', is_root:true},
    {block_id:'partition_area', category:'partition'},
    {block_id:'spatial_crop', category:'geometry'},
    {block_id:'export_sink', category:'output'},
    {block_id:'zlp_energy_align', title:'ZLP Align', category:'geometry', compatible:true},
  ]}}));
  await page.locator('#btn-replace-selected').click();
  await page.locator('#drawer-modal.open').waitFor();
  assert.equal(await page.locator('#drawer-modal-title').textContent(), '替换选中积木');
  assert.match(await page.locator('#drawer-upstream-info').textContent(), /保留位置、后续连接和下游设置/);
  assert.match(await page.locator('#drawer-upstream-info').textContent(), /参数重置.*普通块需点 ▶/);
  assert.equal(await page.locator('.drawer-add').count(), 1);
  await page.locator('.drawer-description summary').click();
  assert.equal(requests.filter(([method]) => method !== 'GET').length, 0);
  await page.locator('#btn-close-drawer').click();
  assert.deepEqual(await page.evaluate(() => APP_STATE), before);
  await page.locator('#btn-replace-selected').click();
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'align').block_id === 'zlp_energy_align');
  assert.equal(await page.locator('#drawer-modal.open').count(), 0);
  assert.equal(await page.locator('.workflow-node.active').getAttribute('data-node-id'), 'align');
  const after = await page.evaluate(() => APP_STATE);
  assert.equal(after.nodes.length, before.nodes.length);
  assert.deepEqual(after.nodes.filter(n => n.node_id !== 'align'), before.nodes.filter(n => n.node_id !== 'align'));
  assert.equal(after.nodes[1].parent_id, 'root');
  assert.deepEqual(after.nodes[1].params_values, {});
  assert.deepEqual(after.nodes[1].figures, []);
  assert.equal(after.nodes[1].pending, true);
  assert.equal(requests.filter(([method, url]) => method === 'POST' && url === '/api/nodes/align/replace').length, 1);
  assert.equal(requests.some(([,url]) => url.endsWith('/execute') || url === '/api/nodes' || url === '/api/edges/insert'), false);
  assert.equal(await page.locator('.btn-execute').isEnabled(), true);
});

test('replace errors retain the chooser for retry and a stale target cannot be replaced', async t => {
  const {page, requests} = await openFixture(t);
  let fail = true;
  await page.route('**/api/nodes/align/replace', async route => {
    if (fail) { fail = false; await route.fulfill({status:400, json:{detail:'测试替换失败'}}); }
    else await route.fallback();
  });
  await page.locator('#btn-replace-selected').click();
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => document.getElementById('toast').textContent.includes('测试替换失败'));
  assert.equal(await page.locator('#drawer-modal.open').count(), 1);
  assert.equal(await page.locator('.drawer-add').isEnabled(), true);
  assert.equal(await page.locator('.workflow-node').count(), 5);
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => APP_STATE.nodes[1].block_id === 'zlp_energy_align');
  await page.locator('.workflow-node[data-node-id="integrate"]').click();
  await page.locator('#btn-replace-selected').click();
  await page.evaluate(() => {
    const state = structuredClone(APP_STATE);
    state.nodes.find(n => n.node_id === 'integrate').parent_id = 'root';
    applyState(state);
  });
  const writes = requests.filter(([method]) => method !== 'GET').length;
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => document.getElementById('toast').textContent.includes('所选块或数据集已改变'));
  assert.equal(requests.filter(([method]) => method !== 'GET').length, writes);
});

test('a late replacement catalog cannot overwrite a newer append chooser', async t => {
  const {page, requests} = await openFixture(t);
  let receiveCatalog;
  const catalog = new Promise(resolve => { receiveCatalog = resolve; });
  await page.route('**/api/catalog/root', receiveCatalog);
  await page.locator('#btn-replace-selected').click();
  const pending = await catalog;
  await page.locator('.btn-snap-plus').click();
  await page.locator('#drawer-modal.open').waitFor();
  const response = page.waitForResponse('**/api/catalog/root');
  await pending.fulfill({json:{blocks:[{block_id:'spatial_pooling', category:'geometry', compatible:true}]}});
  await response;
  await page.waitForFunction(() => document.getElementById('project-status').getAttribute('aria-busy') === 'false');
  assert.equal(await page.locator('#drawer-modal-title').textContent(), '选择要拼接的积木块');
  assert.equal(await page.locator('.drawer-add').textContent(), 'ZLP Align');
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => APP_STATE.nodes.some(n => n.node_id === 'new_step'));
  assert.equal(requests.some(([,url]) => url.endsWith('/replace')), false);
});

test('replace selected protects roots, partition blocks, area ports and endpoints', async t => {
  const {page, requests} = await openFixture(t, undefined, state => {
    state.nodes[3].block_id = 'auto_partition';
    state.nodes.push({...state.nodes[2], node_id:'area', block_id:'partition_area', parent_id:'partition'});
    state.nodes.push({...state.nodes[2], node_id:'out', block_id:'export_sink', parent_id:'root'});
  });
  assert.equal(await page.locator('#btn-replace-selected').isEnabled(), true);
  for (const id of ['root', 'partition', 'area', 'out']) {
    await page.locator(`.workflow-node[data-node-id="${id}"]`).click();
    assert.equal(await page.locator('#btn-replace-selected').isDisabled(), true);
  }
  assert.equal(requests.filter(([method]) => method !== 'GET').length, 0);
});

test('sidebar omits introductions; double-clicking a tree block opens its description without resizing images', async t => {
  const { page } = await openFixture(t, undefined, state => {
    state.nodes[1].block_id = 'zlp_energy_align';
    state.nodes[1].summary = 'EELS：零峰校准；色散信号：逐动量点归零。';
  });
  assert.equal(await page.locator('.block-title').textContent(), 'ZLP Align');
  assert.equal(await page.locator('#node-inspector').isVisible(), true);
  const before = await page.locator('.fig-item img').first().boundingBox();
  assert.equal(await page.locator('#node-inspector .block-description').count(), 0);
  await page.locator('.workflow-node[data-node-id="align"]').dblclick();
  assert.equal(await page.locator('#block-info-dialog').isVisible(), true);
  assert.match(await page.locator('#block-info-summary').textContent(), /逐动量点归零/);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#block-info-dialog').isVisible(), false);
  assert.deepEqual(await page.locator('.fig-item img').first().boundingBox(), before);
  assert.equal(await page.locator('#btn-toggle-inspector, .node-expand').count(), 0);
});

test('adding a block immediately selects its result with the sidebar still visible', async t => {
  const { page } = await openFixture(t, undefined, () => {});
  await page.getByRole('button', { name: '在 HAADF 对齐 后追加或分叉', exact: true }).click();
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => document.querySelector('.workflow-node.active').dataset.nodeId === 'new_step');
  assert.equal(await page.locator('.workflow-node').count(), 6);
  assert.equal(await page.locator('.block-title').textContent(), 'ZLP Align');
  assert.equal(await page.locator('#node-inspector').isVisible(), true);
});

async function assertGalleryRows(page, plotSelector, expected) {
  const {plots, frame} = await page.locator('.plot-gallery').evaluate((gallery, selector) => ({
    frame: gallery.getBoundingClientRect().toJSON(),
    plots: [...gallery.querySelectorAll(selector)].map(plot => plot.getBoundingClientRect().toJSON()),
  }), plotSelector);
  const rows = new Map();
  for (const plot of plots) {
    assert.ok(plot.width > 30 && plot.height > 30 && plot.top >= frame.top && plot.bottom <= frame.bottom &&
      plot.left >= frame.left && plot.right <= frame.right, JSON.stringify({plot,frame}));
    const columns = rows.get(plot.top) || [];
    assert.ok(!columns.length || columns.at(-1).right <= plot.left);
    columns.push(plot); rows.set(plot.top, columns);
  }
  assert.deepEqual([...rows.values()].map(columns => columns.length), expected);
}

test('four plots fill a 2×2 gallery without navigation; removing one restores a single row', async t => {
  const {page} = await openFixture(t, undefined, state => {
    Object.assign(state.nodes[1], {block_id:'zlp_energy_align', spectrum_preview:true,
      figures:[figure('zlp_shift_map'),figure('zlp_shift_trace')],
      linked_figures:['linked_haadf','linked_eels'].map(slot_id=>({slot_id,title:slot_id}))});
  });
  const plots = '.haadf-point-view svg, .local-spectrum-plot, .fig-img';
  await page.locator('.haadf-marker').waitFor();
  for (const size of [{width:1366,height:768}, {width:390,height:844}]) {
    await page.setViewportSize(size);
    await assertGalleryRows(page, plots, [2,2]);
  }
  await page.evaluate(() => { APP_STATE.nodes[1].figures.pop(); renderActiveNode(); });
  await page.locator('.haadf-marker').waitFor();
  await assertGalleryRows(page, plots, [3]);
});

test('all blocks show every output side by side, without single-image mode', async t => {
  for (const [blockId, slots] of [
    ['haadf_row_align', ['aligned_haadf_clean', 'haadf_shift_trace']],
    ['zlp_energy_align', ['zlp_aligned_spectra', 'zlp_aligned_eq', 'zlp_shift_map']],
    ['powerlaw_background', ['powerlaw_fit_diagnostic', 'powerlaw_net_spectrum']],
    ['pearson_background', ['pearson_envelope_fit', 'pearson_signed_residual_1d']],
  ]) {
    const { page } = await openFixture(t, undefined, state => {
      state.nodes[1].block_id = blockId;
      state.nodes[1].figures = slots.map(slot => figure(slot));
    });
    assert.equal(await page.locator('.fig-item:visible').count(), slots.length);
    assert.equal(await page.locator('.view-mode, .figure-select').count(), 0);
    await assertGalleryRows(page, '.fig-img', [slots.length]);
    await assertFits(page);
  }
});

test('import labels are EELS and HAADF without a single-mode prefix; workflow controls stay next to Play', async t => {
  const { page } = await openFixture(t, undefined, () => {}, null);
  assert.equal(await page.locator('.fig-item:visible').count(), 2);
  assert.equal(await page.locator('#dataset-select').count(), 0);
  assert.equal(await page.locator('#dataset-controls').isVisible(), true);
  assert.equal(await page.locator('#btn-import-folder').count(), 0);
  assert.equal(await page.locator('#import-data-entry').textContent(), '上传目录');
  assert.equal(await page.locator('#import-data-entry').getAttribute('for'), 'import-folder-input');
  assert.notEqual(await page.locator('#import-folder-input').getAttribute('webkitdirectory'), null);
  assert.equal(await page.locator('#file-upload-input, #import-folder-anchor, #import-uncalibrated, #import-new-root, .import-help, .import-manual-options').count(), 0);
  assert.deepEqual(await page.locator('#import-combination option').allTextContents(), ['EELS', 'HAADF', 'EELS+HAADF']);
  assert.deepEqual(await page.locator('#import-combination option').evaluateAll(options => options.map(o => o.value)), ['eels', 'haadf', 'paired']);
  assert.equal(await page.getByText('— 请选择已导入数据 —',{exact:true}).count(),0);
  const toolbar = page.locator('.workflow-head');
  assert.equal(await toolbar.getByRole('button', {name:'保存流程'}).isVisible(), true);
  assert.equal(await toolbar.getByRole('button', {name:'流程仓库'}).isVisible(), true);
  assert.equal(await page.locator('.workflow-node[data-node-id="@workflow"], #btn-reset-seed, .workflow-tip, #recipe-select, .figure-stage-head').count(), 0);
  const plots = page.locator('#active-node-root');
  const figureBounds = await plots.boundingBox();
  assert.deepEqual(figureBounds, await page.locator('.figure-stage').boundingBox());
  await toolbar.getByText('导出设置', {exact:true}).click();
  assert.equal(await toolbar.getByLabel('全局数据导出格式').isVisible(), true);
  assert.deepEqual(await plots.boundingBox(), figureBounds);
  await page.keyboard.press('Escape');
  assert.equal(await toolbar.getByLabel('全局数据导出格式').isVisible(), false);
  await page.locator('.workflow-node[data-node-id="align"]').click();
  assert.equal(await page.locator('#dataset-controls').isVisible(), false);
  assert.equal(await toolbar.getByRole('button', {name:'流程仓库'}).isVisible(), true);
});

test('dragging the workflow background pans both axes without moving the toolbar or selecting a block', async t => {
  const { page, requests } = await openFixture(t, {width:900,height:700}, state => {
    const [root, , step] = state.nodes;
    let parent = step.node_id;
    for (let i = 0; i < 8; i++) {
      const id = `step-${i}`;
      state.nodes.push({...step, node_id:id, parent_id:parent}, {...root, node_id:`root-${i}`});
      parent = id;
    }
  }, null);
  const tree = page.locator('#tree-canvas-root');
  await tree.locator('.input-links').waitFor({state:'attached'});
  assert.ok(await tree.evaluate(el => el.scrollWidth - el.clientWidth > 120 && el.scrollHeight - el.clientHeight > 55));
  const toolbar = page.locator('.workflow-head');
  const toolbarBox = await toolbar.boundingBox();
  const {x, y, width} = await tree.boundingBox();
  const start = {x:x + width - 40, y:y + 8};
  const scroll = () => tree.evaluate(el => [el.scrollLeft, el.scrollTop]);
  const calls = requests.length;

  await page.mouse.move(start.x, start.y);
  await page.mouse.down();
  await page.mouse.move(start.x - 120, start.y - 55, {steps:4}); // leaves the canvas
  assert.deepEqual(await scroll(), [120, 55]);
  await page.mouse.move(start.x + 12, start.y + 12, {steps:4});
  assert.deepEqual(await scroll(), [0, 0]);
  await page.mouse.move(start.x - 120, start.y - 55, {steps:4});
  await page.mouse.up(); // release outside the canvas
  await page.mouse.move(start.x, start.y);
  assert.deepEqual(await scroll(), [120, 55]);
  assert.deepEqual(await toolbar.boundingBox(), toolbarBox);
  assert.equal(await tree.locator('[aria-current="step"]').getAttribute('data-node-id'), 'root');
  assert.equal(requests.length, calls);
});

test('workflow image downloads the full tree as PNG or SVG, independently of Play', async t => {
  const {page, requests} = await openFixture(t, {width:900,height:700}, state => {
    state.nodes[2].title = '积分 <α> & β';
    state.nodes[2].checkpoint = true;
    state.nodes[4].block_id = 'cross_branch_compare';
    state.nodes[4].params_values.ref_node_ids = ['integrate'];
    state.nodes[4].status = 'pending';
    state.nodes.push({...state.nodes[2], node_id:'out', block_id:'export_sink', checkpoint:false,
      title:'终点', is_endpoint:true, input_ids:['compare'], figures:[]});
  });
  const button = page.getByRole('button', {name:'导出流程图'});
  await page.locator('.workflow-endpoint.is-positioned').waitFor();
  const tree = page.locator('#tree-canvas-root');
  const {width, scroll, cards, edges} = await tree.evaluate(el => {
    el.scrollLeft = el.scrollWidth;
    return {width:el.clientWidth, scroll:el.scrollLeft, cards:el.querySelectorAll('.workflow-node-card').length,
      edges:el.querySelectorAll('.edge-line').length};
  });
  assert.ok(scroll > 0, 'fixture must exercise output outside the visible tree');
  async function downloadWith(button, filename) {
    const event = page.waitForEvent('download');
    await button.click();
    const download = await event;
    assert.equal(download.suggestedFilename(), filename);
    return fs.readFile(await download.path());
  }
  const png = await downloadWith(button, 'EELS_Workflow.png');
  assert.equal(png.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
  const pngWidth = png.readUInt32BE(16), pngHeight = png.readUInt32BE(20);
  await page.locator('.workflow-head #export-options > summary').click();
  await page.getByLabel('全局图片导出格式').selectOption('svg');
  await page.waitForFunction(() => APP_STATE.export_settings.image_format === 'svg');
  await page.keyboard.press('Escape');
  const svg = await downloadWith(button, 'EELS_Workflow.svg');
  const snapshot = await page.evaluate(source => {
    const doc = new DOMParser().parseFromString(source, 'image/svg+xml');
    const svg = doc.documentElement;
    return {
      error: !!doc.querySelector('parsererror, foreignObject'),
      width: Number(svg.getAttribute('width')), height: Number(svg.getAttribute('height')),
      cards: svg.querySelectorAll(':scope > g > rect:first-child').length,
      edges: svg.querySelectorAll(':scope > path').length,
      dashedEdges: svg.querySelectorAll(':scope > path:not([stroke-dasharray="none"])').length,
      labels: Array.from(svg.querySelectorAll('text'), el => el.textContent),
    };
  }, svg.toString());
  assert.equal(snapshot.error, false);
  assert.ok(snapshot.width > width && snapshot.width * 2 === pngWidth && snapshot.height * 2 === pngHeight);
  assert.equal(snapshot.cards, cards);
  assert.equal(snapshot.edges, edges);
  assert.equal(snapshot.dashedEdges, 2);
  for (const label of ['导入', '积分 <α> & β', '待执行', '终点']) assert.ok(snapshot.labels.includes(label), label);
  assert.match(svg.toString(), /&lt;α&gt; &amp; β/);
  assert.equal(await tree.locator('.checkpoint-flag').count(),1);
  assert.ok(!svg.toString().includes('⚑'));
  assert.equal(await tree.evaluate(el => el.scrollLeft), scroll);
  assert.deepEqual(requests.filter(([method]) => method !== 'GET'), [['PATCH', '/api/export/settings']]);
  await downloadWith(page.getByRole('button', {name:'▶ Play'}), 'EELS_Outputs.zip');
});

test('drawer descriptions start collapsed and expanding one never adds a block', async t => {
  const { page, requests } = await openFixture(t);
  await page.getByRole('button', { name: '在 HAADF 对齐 后追加或分叉', exact: true }).click();
  assert.equal(await page.locator('.drawer-description[open]').count(), 0);
  await page.locator('.drawer-description summary').click();
  assert.equal(await page.locator('.drawer-description[open]').count(), 1);
  assert.equal(requests.filter(([method, url]) => method === 'POST' && url === '/api/nodes').length, 0);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#drawer-modal').isVisible(), false);
});

test('drawer has merged image/background groups, zero/far sections, ordered operators and no all/output entry', async t => {
  const { page, requests } = await openFixture(t);
  const zeros = Array.from({length:7}, (_, i) => ({block_id:'zero_' + i,title:'Zero ' + i,category:'zlp',compatible:true}));
  await page.route('**/api/catalog/align', route => route.fulfill({ json: { blocks: [
    {block_id:'auto_partition',title:'Partition',category:'partition',compatible:true},
    {block_id:'powerlaw_background',title:'Power law',category:'spectral',compatible:true},
    {block_id:'pearson_background',title:'Pearson',category:'zlp',compatible:true},
    ...zeros,
    {block_id:'fourier_kk_transform',title:'KK',category:'physics',compatible:true},
    {block_id:'eels_spatial_integrate',title:'Integrate',category:'integrate',compatible:true},
    {block_id:'zlp_energy_align',title:'Align',category:'geometry',compatible:true},
    {block_id:'export_sink',title:'导出篮',category:'output',compatible:true},
  ] } }));
  await page.getByRole('button', {name:'在 HAADF 对齐 后追加或分叉',exact:true}).click();
  await page.locator('#drawer-modal.open').waitFor();
  assert.deepEqual(await page.locator('#drawer-cat-tabs button').allTextContents(), ['图像处理','背底扣除','物理量计算']);
  assert.deepEqual(await page.locator('.drawer-add').allTextContents(), ['ZLP Align','积分','分区']);
  assert.equal(await page.getByRole('button', {name:/全部类别|全部选项|导出篮/}).count(), 0);
  await page.locator('#drawer-cat-tabs').getByRole('button', {name:'背底扣除',exact:true}).click();
  assert.equal(await page.locator('.drawer-add').count(), 9);
  assert.deepEqual(await page.locator('.drawer-section-title').allTextContents(), ['零峰','远端']);
  const body = page.locator('#drawer-modal .modal-body');
  assert.equal(await body.evaluate(el => el.scrollHeight > el.clientHeight), true);
  const far = page.locator('.drawer-add').filter({hasText:'C·E^(−r)'});
  await far.scrollIntoViewIfNeeded(); assert.equal(await far.isVisible(), true);
  assert.equal(await page.locator('.drawer-add').last().textContent(), 'C·E^(−r)');
  await page.locator('#drawer-cat-tabs').getByRole('button', {name:'物理量计算',exact:true}).click();
  assert.deepEqual(await page.locator('.drawer-add').allTextContents(), ['Fourier / KK']);
  assert.equal(requests.filter(([method]) => method !== 'GET').length, 0);
  assert.equal(await page.locator('#smith-promote-cat option[value="zlp"]').textContent(), '背底扣除 · 零峰');
  assert.equal(await page.locator('#smith-promote-cat option[value="geometry"]').textContent(), '图像处理');
  assert.equal(await page.locator('#smith-promote-cat option[value="integrate"], #smith-promote-cat option[value="partition"]').count(), 0);
});

test('multiple roots stack vertically and only branch-frontier blocks connect to the right endpoint after resize', async t => {
  const {page} = await openFixture(t, undefined, state => {
    state.nodes[4].block_id = 'cross_branch_compare';
    state.nodes[4].params_values.ref_node_ids = ['integrate'];
    state.nodes.push({...structuredClone(state.nodes[0]), node_id:'source_two'});
    state.nodes.push({...structuredClone(state.nodes[0]), node_id:'source_three'});
    state.nodes.push({...structuredClone(state.nodes[2]), node_id:'end',parent_id:'integrate',
      block_id:'export_sink',title:'导出篮',figures:[],params_values:{figure_keys:[]},params_schema:[]});
  });
  const check = async () => {
    await page.waitForFunction(() => document.querySelector('.workflow-endpoint.is-positioned'));
    const boxes = await page.evaluate(() => Object.fromEntries(Array.from(document.querySelectorAll('.workflow-node')).map(el => {
      const r=el.closest('.workflow-node-card').getBoundingClientRect(); return [el.dataset.nodeId,{x:r.x,y:r.y,width:r.width,height:r.height}];
    })));
    assert.ok(Math.abs(boxes.root.x - boxes.source_two.x) < 1);
    assert.ok(Math.abs(boxes.root.x - boxes.source_three.x) < 1);
    assert.ok(boxes.source_two.y > boxes.root.y + boxes.root.height);
    assert.ok(boxes.source_three.y > boxes.source_two.y + boxes.source_two.height);
    for(const [id,box] of Object.entries(boxes)) if(id !== 'end') assert.ok(boxes.end.x >= box.x + box.width + 90);
    assert.equal(await page.locator('.collector .edge-line').count(), 3);
    assert.equal(await page.locator('.collector .edge-hit').count(), 0);
    assert.equal(await page.locator('.tree-main .workflow-node[data-node-id="end"]').count(), 0);
    assert.equal(await page.locator('.workflow-endpoint strong').textContent(), '终点');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  };
  await check();
  for(const viewport of [{width:1024,height:768},{width:390,height:844},{width:1366,height:768}]) {
    await page.setViewportSize(viewport); await page.waitForTimeout(70); await check();
  }
});

test('plus endpoint creates the unified output directly and does not export until Play', async t => {
  const {page,requests} = await openFixture(t);
  await page.locator('#btn-add-endpoint').click();
  await page.waitForFunction(() => APP_STATE.nodes.some(n => n.is_endpoint));
  assert.equal(await page.locator('.workflow-node[aria-current="step"] strong').textContent(), '终点');
  assert.equal(requests.filter(([method,path]) => method === 'POST' && path === '/api/endpoints').length, 1);
  assert.equal(requests.filter(([method,path]) => method === 'POST' && path === '/api/play').length, 0);
  assert.equal(await page.locator('.workflow-endpoint .node-add').count(), 0);
  assert.equal(await page.locator('#export-slides-container').isVisible(), true);
  assert.equal(await page.getByLabel('文件名', {exact:true}).inputValue(), 'EELS');
});

test('deleting a processing branch excludes the global endpoint from confirmation and preserves it', async t => {
  const {page} = await openFixture(t, undefined, state => {
    state.nodes.push({...structuredClone(state.nodes[2]), node_id:'end',parent_id:'align',block_id:'export_sink',
                      title:'终点',figures:[],params_schema:[],params_values:{report_name:'keep',figure_keys:[]}});
  });
  await page.locator('#btn-delete-selected').click();
  const scope = await page.locator('#delete-affected').allTextContents();
  assert.ok(!scope.join(' ').includes('end'));
  await page.locator('#btn-confirm-delete').click();
  await page.waitForFunction(() => !APP_STATE.nodes.some(n => n.node_id === 'align'));
  assert.equal(await page.evaluate(() => APP_STATE.nodes.find(n => n.node_id === 'end').params_values.report_name), 'keep');
  assert.equal(await page.locator('.workflow-endpoint strong').textContent(), '终点');
});

test('new import start uploads its own file without a history selector and restores each root selection', async t => {
  const first='first.npy',second='second.npy';
  const { page,requests } = await openFixture(t, undefined, state => {
    state.active_dataset = { group_key: 'demo' };
    state.nodes[0].dataset = { group_key:'demo',combination:'eels',files:{eels:first,eels_json:'first.json'} };
  });
  await page.route('**/api/root-catalog', route => route.fulfill({ json: { blocks: [{
    block_id: 'ingest_synchronized', title: '导入', is_root: true, compatible: true, category: 'ingest'
  }] } }));
  await page.route('**/api/roots', async route => {
    const state = await page.evaluate(() => structuredClone(APP_STATE));
    state.nodes.push({ ...structuredClone(state.nodes[0]), node_id: 'source_two', can_delete: true });
    await route.fulfill({ json: { state, added_node_id: 'source_two' } });
  });
  let selection;
  await page.route('**/api/upload-files',route=>route.fulfill({json:{available:[second,'second.json'],temporary:true}}));
  await page.route('**/api/imports/resolve',route=>route.fulfill({json:{files:{eels:second,eels_json:'second.json'},
    available:[second,'second.json'],complete:true,missing:[]}}));
  await page.route('**/api/imports/apply', async route => {
    selection = route.request().postDataJSON();
    const state = await page.evaluate(() => structuredClone(APP_STATE));
    state.nodes.find(n => n.node_id === selection.node_id).dataset={group_key:'second',combination:'eels',files:selection.files};
    await route.fulfill({ json: { state,node_id:selection.node_id } });
  });
  await page.locator('#btn-add-root').click();
  await page.locator('#drawer-modal.open').waitFor();
  assert.equal(await page.locator('#drawer-modal-title').textContent(), '新增独立起点');
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => document.querySelector('.workflow-node[aria-current="step"]').dataset.nodeId === 'source_two');
  assert.equal(await page.locator('#btn-delete-selected').isVisible(), true);
  assert.equal(await page.evaluate(() => APP_STATE.nodes.find(n => n.node_id === 'source_two').parent_id), null);
  await page.getByLabel('上传EELS 数据',{exact:true}).setInputFiles({name:second,mimeType:'application/octet-stream',buffer:Buffer.from('UI bytes')});
  await page.waitForFunction(()=>!document.querySelector('#btn-apply-import').disabled);
  await page.locator('#btn-apply-import').click();
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'source_two').dataset.group_key === 'second');
  assert.equal(selection.node_id,'source_two');
  await page.locator('.workflow-node[data-node-id="root"]').click();
  assert.equal(await page.getByLabel('EELS 数据 文件',{exact:true}).inputValue(),first);
  await page.locator('.workflow-node[data-node-id="source_two"]').click();
  assert.equal(await page.getByLabel('EELS 数据 文件',{exact:true}).inputValue(),second);
  assert.equal(await page.locator('#dataset-select').count(),0);
  assert.equal(requests.some(([,url])=>url==='/api/select-dataset'),false);
  assert.deepEqual(await page.evaluate(() => APP_STATE.nodes.filter(n => n.is_root).map(n => n.dataset.group_key)), ['demo', 'second']);
});

test('toolbox fit windows are explicit and advanced solver controls stay folded with deletion accessible', async t => {
  const { page, requests } = await openFixture(t, undefined, state => {
    state.nodes[1].block_id = 'zlp_exppoly2';
    state.nodes[1].title = 'ExpPoly 2';
    state.nodes[1].params_values = { primary_windows: '', alternate_windows: 'legacy', show_sensitivity: true, max_nfev: 1000 };
    state.nodes[1].params_schema = [
      { name: 'primary_windows', label: '主拟合窗 (meV)', kind: 'text', tier: 'heavy', default: '' },
      { name: 'max_nfev', label: '最大函数评估次数', kind: 'number', tier: 'heavy', default: 1000, min_val: 1, step: 1, advanced: true },
    ];
  });
  assert.equal(await page.getByRole('group', { name: '替代拟合窗 (meV)', exact: true }).count(), 0);
  assert.equal(await page.getByLabel('显示窗口敏感性', { exact: true }).count(), 0);
  assert.equal(await page.locator('.advanced-params[open]').count(), 0);
  assert.equal(await page.getByLabel('最大函数评估次数', { exact: true }).isVisible(), false);
  assert.equal(await page.locator('#btn-delete-selected').isVisible(), true);
  const windows = page.getByRole('group', { name: '主拟合窗 (meV)', exact: true });
  assert.equal(await windows.locator('input').count(), 0);
  await windows.getByRole('button', { name: '＋ 区间' }).click();
  await windows.locator('input').nth(0).fill('-80');
  await windows.locator('input').nth(1).fill('-30');
  assert.equal(requests.filter(([m]) => m === 'PATCH').length, 0);
  await windows.locator('input').nth(1).press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.primary_windows?.[0]?.[0] === -80);
  await windows.getByRole('button', { name: '＋ 区间' }).click();
  await windows.locator('input').nth(2).fill('60');
  await windows.locator('input').nth(3).fill('145');
  await windows.locator('input').nth(3).press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.primary_windows.length === 2);
  assert.equal(await page.evaluate(() => APP_STATE.nodes[1].params_values.window_mode), 'manual');
  await page.locator('.advanced-params > summary').click();
  const max = page.getByLabel('最大函数评估次数', { exact: true });
  await max.fill('1200'); await max.press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.max_nfev === 1200);
  assert.equal(await page.locator('.advanced-params[open]').count(), 1);
  assert.equal(await page.locator('#btn-delete-selected').isVisible(), true);
});

test('fit exports sit directly under the live plots and are visible without scrolling', async t => {
  for (const block of ['zlp_exppoly2', 'pearson_background', 'powerlaw_background']) {
    const { page } = await openFixture(t, undefined, state => {
      linkedSpectrum(state);
      const node = state.nodes[1];
      node.block_id = block;
      node.figures = block === 'pearson_background' ? ['pearson_envelope_fit','pearson_signed_residual_1d'].map(s => figure(s)) :
        block === 'powerlaw_background' ? ['powerlaw_fit_diagnostic','powerlaw_net_spectrum'].map(s => figure(s)) : [];
    });
    const card = page.locator('#card-align');
    await card.locator('.haadf-marker').waitFor({state:'attached'});
    assert.equal(await card.locator('.fig-item, .empty-hint').count(), 0);
    for (const size of [{width:1366,height:768}, {width:1024,height:768}, {width:390,height:844}]) {
      await page.setViewportSize(size);
      await assertGalleryRows(page, '.haadf-point-view svg, .local-spectrum-plot, .local-residual-plot', [3]);
      const bottom = await card.evaluate(el => el.getBoundingClientRect().top + el.clientHeight);
      for (const slot of ['linked_haadf','linked_fit','linked_residual']) {
        const panel = card.locator('.linked-export[data-slot-id="'+slot+'"]');
        const chart = await panel.locator('svg').boundingBox();
        for (const button of await panel.locator('button').all()) {
          const b = await button.boundingBox();
          assert.ok(b.y >= chart.y + chart.height - 1 && b.y + b.height <= bottom &&
            b.x >= chart.x - 1 && b.x + b.width <= chart.x + chart.width + 1, JSON.stringify({size,slot,b,chart,bottom}));
        }
      }
    }
    assert.equal(await card.evaluate(el => el.scrollTop), 0);
  }
});

test('legacy JSON window arrays from a recipe display as editable numeric ranges without brackets', async t => {
  const { page } = await openFixture(t, undefined, state => {
    state.nodes[1].params_schema = [{ name: 'primary_windows', label: '主拟合窗 (meV)', kind: 'text', tier: 'heavy' }];
    state.nodes[1].params_values.primary_windows = [[-80, -30], [60, 145]];
  });
  const values = await page.getByRole('group', { name: '主拟合窗 (meV)' }).locator('input').evaluateAll(inputs => inputs.map(i => i.value));
  assert.deepEqual(values, ['-80', '-30', '60', '145']);
  assert.ok(values.every(value => !value.includes('[')));
});

test('background inspector has numeric windows but no mini images; plots remain in the main view', async t => {
  const { page } = await openFixture(t, undefined, state => {
    linkedSpectrum(state);
    const node = state.nodes[1];
    node.params_values.alternate_windows='legacy';
    node.window_editor.first_derivative=[1,2,0,-2,-1];
  });
  await page.locator('[data-curve="原始谱"]').waitFor();
  assert.equal(await page.locator('#node-inspector img, #node-inspector svg, #node-inspector canvas').count(),0);
  assert.equal(await page.locator('.fit-window-editor, .window-pick-plot').count(),0);
  assert.equal(await page.locator('.local-spectrum-plot').count(),1);
  assert.equal(await page.getByRole('group',{name:'主拟合窗 (meV)',exact:true}).locator('input').count(),4);
  assert.equal(await page.getByRole('group',{name:'替代拟合窗 (meV)',exact:true}).count(),0);
  assert.equal(await page.locator('#node-inspector svg').count(),0);
});

test('default and automatic selection explicitly clear manual overrides; invalid interval pairs do not submit', async t => {
  const { page, requests } = await openFixture(t, undefined, state => {
    const n = state.nodes[1];
    n.params_schema = [{ name: 'window_mode', label: '选窗方式', kind: 'select', options: ['manual','default','auto'].map(value => ({value,label:value})) },
                       { name: 'primary_windows', label: '主拟合窗 (meV)', kind: 'windows' }];
    n.params_values = { window_mode: 'manual', primary_windows: [[-30,30]], alternate_windows: [[-25,25]] };
  });
  const group = page.getByRole('group', { name: '主拟合窗 (meV)' });
  await group.locator('input').nth(0).fill('40'); await group.locator('input').nth(0).press('Enter');
  assert.equal(requests.filter(([m]) => m === 'PATCH').length, 0);
  await page.getByLabel('选窗方式', { exact: true }).selectOption('default');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.window_mode === 'default');
  assert.equal(await page.evaluate(() => APP_STATE.nodes[1].params_values.primary_windows), '');
  assert.deepEqual(await page.evaluate(() => APP_STATE.nodes[1].params_values.alternate_windows), [[-25,25]]);
  await page.getByLabel('选窗方式', { exact: true }).selectOption('auto');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.window_mode === 'auto');
});

test('vacuum dataset selector uploads through the trusted importer and chooses the recognized file', async t => {
  const { page } = await openFixture(t, undefined, state => {
    const n = state.nodes[1]; n.block_id = 'zlp_vacuum';
    n.params_schema = [{ name: 'vacuum_dataset_key', label: '导入真空零峰', kind: 'dataset', options: [{value:'',label:'选择'}] }];
    n.params_values = { vacuum_dataset_key: '' };
  });
  await page.route('**/api/nodes/align/params', async route => {
    const state = await page.evaluate(() => structuredClone(APP_STATE));
    Object.assign(state.nodes[1].params_values, route.request().postDataJSON().params);
    await route.fulfill({ json: { state } });
  });
  await page.route('**/api/upload-files', async route => {
    assert.match(route.request().headers()['content-type'], /multipart/);
    const state = await page.evaluate(() => structuredClone(APP_STATE));
    state.nodes[1].params_schema[0].options.push({value:'vacuum_source',label:'真空文件'});
    await route.fulfill({ json: { state, saved: ['Sequence Synchronized EELS 400.npy'],
      datasets: [{group_key:'vacuum_source', eels_file:'Sequence Synchronized EELS 400.npy', acq_mode:'Sequence',acq_id:400,modality:'EELS'}] } });
  });
  assert.equal(await page.getByLabel('上传真空零峰文件').getAttribute('accept'), '.npy,.json');
  await page.getByLabel('上传真空零峰文件').setInputFiles({
    name: 'Sequence Synchronized EELS 400.npy', mimeType: 'application/octet-stream', buffer: Buffer.from('UI fixture, not numerical data') });
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.vacuum_dataset_key === 'vacuum_source');
  assert.equal(await page.getByLabel('导入真空零峰', {exact:true}).inputValue(), 'vacuum_source');
  assert.equal(await page.evaluate(() => APP_STATE.nodes[1].params_values.ref_node_id), '');
});

test('Escape closes enlarged preview and restores focus to the image', async t => {
  const { page } = await openFixture(t);
  const image = page.locator('.fig-item:visible img').first();
  await image.click();
  assert.equal(await page.locator('#lightbox-modal').isVisible(), true);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#lightbox-modal').isVisible(), false);
  assert.equal(await image.evaluate(el => el === document.activeElement), true);
});

test('axes are independent multiple-choice checkboxes, including E', async t => {
  const { page } = await openFixture(t, undefined, state => {
    state.nodes[2].block_id = 'eels_spatial_integrate';
    state.nodes[2].params_schema = [{ name: 'axes', label: '积分轴', kind: 'axes', tier: 'heavy', options: ['x', 'y', 'q', 'E'].map(value => ({ value, label: value })) }];
    state.nodes[2].params_values = { axes: ['x', 'y'] };
  });
  await page.locator('.workflow-node[data-node-id="integrate"]').click();
  assert.equal(await page.locator('.block-title').textContent(), '积分');
  const group = page.getByRole('group', { name: '积分轴' });
  assert.equal(await group.locator('input:checked').count(), 2);
  await group.getByLabel('q', { exact: true }).check();
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'integrate').params_values.axes.includes('q'));
  await group.getByLabel('E', { exact: true }).check();
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'integrate').params_values.axes.length === 4);
  assert.equal(await group.locator('input:checked').count(), 4);
});

test('integral registration is discoverable and stays staged until manual execution', async t => {
  const { page, requests } = await openFixture(t, undefined, state => {
    const node = state.nodes[2];
    node.block_id = 'eels_spatial_integrate';
    node.params_values = {register_members:true, zlp_method:'voigt_mle'};
    node.params_schema = [
      {name:'register_members', label:'先对齐 EELS，再积分', kind:'checkbox', description:'新块默认开启，与叠谱同用 Pseudo-Voigt 泊松最大似然 + 4D 解耦。没有实测零峰时请关闭。'},
      {name:'zlp_method', label:'ZLP 配准算法', kind:'select', options:[
        {value:'voigt_mle', label:'Pseudo-Voigt 泊松最大似然 + 4D 解耦'},
        {value:'cross_correlation', label:'局部 ZLP 带互相关 (备用)'}
      ]},
    ];
    node.metrics = {'积分前对齐':'关闭（直接积分）'};
  }, 'integrate');
  const toggle = page.getByRole('checkbox', {name:'先对齐 EELS，再积分'});
  await toggle.waitFor();
  assert.equal(await toggle.isChecked(), true);
  assert.equal(await page.getByText(/新块默认开启/).isVisible(), true);
  const method = page.getByLabel('ZLP 配准算法', {exact:true});
  assert.equal(await method.inputValue(), 'voigt_mle');
  assert.equal(await page.getByText('上次执行：关闭（直接积分）', {exact:true}).isVisible(), true);
  await method.selectOption('cross_correlation');
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'integrate').params_values.zlp_method === 'cross_correlation');
  await toggle.uncheck();
  await method.waitFor({state:'hidden'});
  await toggle.check();
  await method.waitFor();
  assert.equal(await method.inputValue(), 'cross_correlation');
  assert.ok(!requests.some(([,url]) => url.endsWith('/execute')));
  await page.locator('.btn-execute').click();
  await page.waitForFunction(() => !APP_STATE.nodes.find(n => n.node_id === 'integrate').pending);
});

test('multihead compare shows input ports and real cross-branch connectors; titles centered', async t => {
  const { page } = await openFixture(t, undefined, state => {
    state.nodes[4].block_id = 'cross_branch_compare';
    state.nodes[4].input_ids = ['partition', 'integrate', 'root'];
    state.nodes[4].params_values.ref_node_ids = ['integrate', 'root'];
  });
  assert.equal(await page.locator('.node-inputs .input-port').count(), 3);
  assert.equal(await page.locator('.reference .edge-line').count(), 2);
  const centers = await page.locator('.workflow-node[data-node-id="align"]').evaluate(el => {
    const a = el.querySelector('strong').getBoundingClientRect();
    const b = el.closest('.workflow-node-card').getBoundingClientRect();
    return [a.x + a.width / 2, b.x + b.width / 2];
  });
  assert.ok(Math.abs(centers[0] - centers[1]) < 2);
});

test('image data and PPT automation checks are independent and survive node navigation', async t => {
  const {page,requests} = await openFixture(t);
  const row = page.locator('.fig-item[data-slot-id="row"]');
  const image = row.locator('input[data-target="image"]');
  const data = row.locator('input[data-target="data"]');
  const ppt = row.locator('input[data-target="ppt"]');
  let downloads = 0; page.on('download', () => downloads++);
  await image.check();
  await page.waitForFunction(() => APP_STATE.nodes[1].figures[1].image_checked);
  assert.equal(await data.isChecked(), false); assert.equal(await ppt.isChecked(), false);
  await data.check();
  await page.waitForFunction(() => APP_STATE.nodes[1].figures[1].data_checked);
  await image.uncheck();
  await page.waitForFunction(() => !APP_STATE.nodes[1].figures[1].image_checked);
  await page.locator('.workflow-node[data-node-id="root"]').click();
  await page.locator('.workflow-node[data-node-id="align"]').click();
  assert.equal(await data.isChecked(), true); assert.equal(await image.isChecked(), false);
  assert.equal(await ppt.isChecked(), false);
  assert.equal(downloads, 0);
  assert.equal(requests.some(([method,url]) => url === '/api/play' || url.includes('/figures/')), false);
  assert.equal(await page.locator('.params-panel input[data-target], .params-panel .figure-page').count(), 0);
});

test('failed automation checks and global settings restore the last acknowledged controls', async t => {
  const {page} = await openFixture(t);
  await page.route('**/api/nodes/align/check-figure', route => route.fulfill({status:400,json:{detail:'synthetic check failure'}}));
  const check = page.locator('.fig-item[data-slot-id="row"] input[data-target="data"]');
  await check.check();
  await page.waitForFunction(() => document.querySelector('#toast').textContent.includes('synthetic check failure'));
  assert.equal(await check.isChecked(), false);
  await page.locator('#export-options > summary').click();
  await page.route('**/api/export/settings', route => route.fulfill({status:400,json:{detail:'synthetic settings failure'}}));
  await page.getByLabel('全局数据导出格式').selectOption('mat');
  await page.waitForFunction(() => document.querySelector('#toast').textContent.includes('synthetic settings failure'));
  assert.equal(await page.getByLabel('全局数据导出格式').inputValue(), 'npy');
  assert.equal(await page.getByLabel('全局数据导出格式').isEnabled(), true);
});

test('each figure downloads MAT TXT NPY plus JSON without a terminal or PPT selection', async t => {
  const {page, requests} = await openFixture(t, {width:900,height:700}, state => {
    state.nodes[1].title = 'HAADF Align';
    state.nodes[1].figures.find(f => f.slot_id === 'row').title = 'Shift Trace';
  });
  const downloads = [];
  await page.route('**/api/nodes/align/figures/*/export?format=*', async route => {
    downloads.push(new URL(route.request().url()));
    const format = downloads.at(-1).searchParams.get('format');
    const image = ['png','svg'].includes(format);
    const filename = image ? `filename="EELS_Figure.${format}"` : format === 'mat' ?
      "filename*=utf-8''" + encodeURIComponent('HAADF_Align-位移.zip') : format === 'txt' ?
      'filename="EELS_Figure_txt.zip"' : 'filename="HAADF_Align-HAADF.zip"';
    await route.fulfill({headers:{'Content-Disposition':'attachment; ' + filename},
      contentType:image ? (format === 'png' ? 'image/png' : 'image/svg+xml') : 'application/zip',
      body:'Synthetic UI download; actual numerical roundtrips are Python tests'});
  });
  assert.equal(await page.locator('.figure-data-download').count(), 2);
  assert.equal(await page.locator('.figure-image-download').count(), 2);
  assert.deepEqual(await page.locator('.figure-data-download').allTextContents(), ['导出数据','导出数据']);
  await page.locator('#export-options > summary').click();
  assert.equal(await page.getByLabel('全局图片导出格式').inputValue(), 'png');
  assert.equal(await page.getByLabel('全局数据导出格式').inputValue(), 'npy');
  for (const format of ['npy','mat','txt']) {
    await page.getByLabel('全局数据导出格式').selectOption(format);
    await page.waitForFunction(value => APP_STATE.export_settings.data_format === value, format);
    const download = page.waitForEvent('download');
    await page.locator('.fig-toolbar[data-slot-id="row"] .figure-data-download').click();
    const names = {mat:'HAADF_Align-位移.zip', txt:'HAADF_Align-Shift_Trace.zip', npy:'HAADF_Align-HAADF.zip'};
    assert.equal((await download).suggestedFilename(), names[format]);
    assert.equal(downloads.at(-1).pathname, '/api/nodes/align/figures/row/export');
    assert.equal(downloads.at(-1).searchParams.get('format'), format);
  }
  for (const format of ['png','svg']) {
    await page.getByLabel('全局图片导出格式').selectOption(format);
    await page.waitForFunction(value => APP_STATE.export_settings.image_format === value, format);
    const download = page.waitForEvent('download');
    await page.locator('.fig-toolbar[data-slot-id="row"] .figure-image-download').click();
    assert.equal((await download).suggestedFilename(), `EELS_Figure.${format}`);
    assert.equal(downloads.at(-1).searchParams.get('format'), format);
  }
  assert.equal(requests.some(([method,url]) => url.endsWith('/check-figure') || url === '/api/play' || url === '/api/endpoints'), false);
  assert.equal(await page.locator('.fig-check-label input:checked').count(), 0);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
});

test('dirty figures cannot export before the automatic result is published', async t => {
  const {page,requests} = await openFixture(t, undefined, linkedSpectrum);
  const release = await holdAlignExecution(t, page);
  await dragFitWindow(page);
  await page.waitForFunction(() => APP_STATE.nodes[1].pending);
  await page.locator('.fig-toolbar[data-slot-id="linked_residual"] .figure-data-download').click();
  await page.waitForFunction(() => document.querySelector('#toast').textContent.includes('请等实时拟合完成'));
  assert.ok(!requests.some(([,url]) => url.includes('/export?')));
  release();
  await page.waitForFunction(() => !APP_STATE.nodes[1].pending);
});

test('figure download errors restore buttons', async t => {
  const {page} = await openFixture(t);
  let exports = 0, downloads = 0;
  page.on('download', () => downloads++);
  await page.route('**/api/nodes/align/figures/*/export?format=*', async route => {
    exports++;
    await route.fulfill({status:400,json:{detail:'synthetic export disk failure'}});
  });
  const button = page.locator('.fig-toolbar[data-slot-id="row"] .figure-data-download');
  await button.click();
  await page.waitForFunction(() => document.querySelector('#toast').textContent.includes('synthetic export disk failure'));
  assert.equal(await button.isEnabled(), true);
  assert.equal(exports, 1);
  assert.equal(downloads, 0);
});

test('released slots allow recipe checks, and live progress follows the executing node', async t => {
  const {page,requests} = await openFixture(t, undefined, state => {
    const n = state.nodes[1]; n.can_release = true; n.consumed = ['root'];
    n.figures = [{...n.figures[0],png_bytes:1024,data_bytes:1048576}];
    state.nodes.filter(node => node.parent_id === n.node_id).forEach(node => { node.parent_id = 'root'; });
  });
  // Release after selection: selecting an already released block requests a replay.
  await page.getByRole('button', {name:'释放当前块'}).click();
  await page.locator('.is-released .workflow-node[data-node-id="align"]').waitFor();
  assert.ok(await page.locator('.figure-image-download').isDisabled());
  assert.ok(await page.locator('.figure-data-download').isDisabled());
  assert.match(await page.locator('.fig-toolbar').innerText(),/1\.0 MiB/);
  await page.locator('.fig-toolbar input[data-target="image"]').check();
  await page.waitForFunction(() => APP_STATE.nodes[1].figures[0].image_checked);
  const stroke = c => page.locator('.workflow-edge.'+c+' .edge-line').first().evaluate(p => getComputedStyle(p).stroke);
  assert.notEqual(await stroke('is-unread'), await stroke('is-consumed'));
  assert.equal(await page.locator('.edge-current').count(), 0);
  assert.ok(!requests.some(([,url]) => url.endsWith('/fit-jobs') || url.endsWith('/execute')));
  const wait = Promise.withResolvers();
  await page.route('**/api/play', async route => {
    await wait.promise; await route.fallback();
  });
  await page.route('**/api/workflow/progress', route => route.fulfill({json:{progress:{
    current:'partition',nodes:[{node_id:'root',parent_id:null,title:'起点',released:true},
      {node_id:'partition',parent_id:'root',title:'分区',consumed:['root']}]}}}));
  await page.locator('#btn-play').click();
  try {
    await page.locator('#card-partition').waitFor();
    assert.ok(await page.locator('.is-running [data-node-id="partition"]').isVisible());
    assert.equal(await page.locator('.workflow-edge.is-consumed').count(),1);
    const pulse = page.locator('.workflow-edge[data-from="root"][data-to="partition"] .edge-current');
    const flow = await pulse.evaluate(p => {
      const animation = p.getAnimations()[0];
      const style = getComputedStyle(p);
      return { dash: style.strokeDasharray.split(',').map(parseFloat), width: parseFloat(style.strokeWidth),
        offsets: animation.effect.getKeyframes().map(frame => parseFloat(frame.strokeDashoffset)),
        duration: animation.effect.getTiming().duration, iterations: animation.effect.getTiming().iterations };
    });
    assert.equal(flow.dash.length, 2); // One dash and one gap, repeated uniformly along the path.
    assert.ok(flow.dash[0] > 2 * flow.width && flow.dash[1] > flow.width);
    assert.deepEqual(flow.offsets, [0, -(flow.dash[0] + flow.dash[1])]);
    assert.ok(flow.duration < 150);
    assert.equal(flow.iterations, Infinity);
    await page.emulateMedia({reducedMotion:'reduce'});
    assert.deepEqual(await pulse.evaluate(p => {
      const style = getComputedStyle(p);
      return [parseFloat(style.strokeDashoffset), style.strokeDasharray];
    }), [0, 'none']);
  } finally { wait.resolve(); }
  await page.waitForFunction(() => !document.querySelector('.workspace').inert);
});

test('manual execution drains the same streaks without restarting', async t => {
  const {page} = await openFixture(t);
  const wait = Promise.withResolvers();
  let executions = 0;
  await page.route('**/api/nodes/align/execute', async route => {
    executions++;
    await wait.promise;
    const state = fixture();
    state.nodes.push({...state.nodes[2], node_id:'new-branch', title:'新后继'});
    await route.fulfill({json:{state, update:{recomputed_nodes:['align'], skipped:{}}}});
  });
  await page.route('**/api/workflow/progress', route => route.fulfill({json:{progress:null}}));
  const selector = '.workflow-edge[data-from="root"][data-to="align"] .edge-current';
  const pulse = page.locator(selector);
  try {
    await page.locator('.btn-execute').click();
    await pulse.waitFor({state:'attached'});
    assert.equal(await pulse.evaluate(p => p.getAnimations()[0].effect.getTiming().iterations), Infinity);
    assert.equal(await page.locator('.workflow-edge:not([data-to="align"]) .edge-current, .is-running').count(), 0);
    const preserved = await pulse.evaluate((p, selector) => {
      const loop = p.getAnimations()[0];
      loop.pause();
      loop.currentTime = loop.effect.getTiming().duration * .75;
      const pitch = getComputedStyle(p).strokeDasharray.split(',').map(parseFloat).reduce((a, b) => a + b);
      layoutWorkflow();
      const observer = new MutationObserver(() => {
        if (p.classList.contains('is-flowing')) return;
        observer.disconnect();
        const tail = p.getAnimations()[0];
        window.currentDrain = { same: document.querySelector(selector) === p,
          offsets: tail.effect.getKeyframes().map(frame => parseFloat(frame.strokeDashoffset)),
          iterations: tail.effect.getTiming().iterations, length: p.getTotalLength(), pitch };
      });
      observer.observe(p, {attributes:true, attributeFilter:['class']});
      return document.querySelector(selector) === p && p.getAnimations()[0] === loop;
    }, selector);
    assert.equal(preserved, true);
  } finally { wait.resolve(); }
  const tail = await (await page.waitForFunction(() => window.currentDrain)).jsonValue();
  assert.ok(tail.same);
  assert.ok(Math.abs(tail.offsets[0] - tail.pitch * .25) < .01); // Retains the partially visible source dash.
  assert.ok(tail.offsets[1] < -tail.length);
  assert.equal(tail.iterations, 1);
  await page.locator('.workflow-edge[data-from="align"][data-to="new-branch"]').waitFor({state:'attached'});
  await pulse.waitFor({state:'detached'});
  assert.equal(await page.locator('.edge-current').count(), 0);
  assert.equal(executions, 1);
});

test('setting a checkpoint pins the selected result without invoking release', async t => {
  const {page,requests} = await openFixture(t, undefined, state => {
    Object.assign(state.nodes[1], {shape:[], can_checkpoint:true, can_release:true});
  });
  const waiting = Promise.withResolvers();
  const returned = Promise.withResolvers();
  let checkpointRequest;
  await page.route('**/api/nodes/align/checkpoint?enabled=true', async route => {
    checkpointRequest = route.request().method();
    waiting.resolve();
    await returned.promise;
    const state = fixture();
    Object.assign(state.nodes[0], {released:true}); // Upstream may retire, not the saved node.
    Object.assign(state.nodes[1], {shape:[], can_checkpoint:true, can_release:false, checkpoint:true, pinned:true, can_export:true});
    await route.fulfill({json:{state}});
  });
  const release = page.getByRole('button', {name:'释放当前块'});
  const save = page.getByRole('button', {name:'设为存档点'});
  page.once('dialog', dialog => dialog.accept());
  try {
    await save.click();
    await waiting.promise;
    assert.equal(await save.isDisabled(), true);
    assert.equal(await release.isDisabled(), true);
  } finally { returned.resolve(); }
  const flag = page.locator('[data-node-id="align"] .checkpoint-flag');
  await flag.waitFor();
  assert.match(await flag.getAttribute('title'), /已固定/);
  assert.equal(await page.locator('.is-released [data-node-id="align"]').count(), 0);
  assert.equal(await page.getByRole('button', {name:'解除存档'}).isEnabled(), true);
  assert.equal(await release.count(), 0);
  assert.equal(checkpointRequest, 'PUT');
  assert.ok(!requests.some(([,url]) => url.endsWith('/release')));
});

test('release action is only shown for an eligible resident leaf and keeps its recipe', async t => {
  const {page} = await openFixture(t, undefined, state => { state.nodes[2].can_release = true; });
  const button = page.getByRole('button', {name:'释放当前块'});
  assert.equal(await button.count(), 0);
  await page.locator('.workflow-node[data-node-id="integrate"]').click();
  await button.click();
  await page.waitForSelector('.is-released [data-node-id="integrate"]');
  assert.equal(await button.count(), 0);
  assert.equal(await page.locator('.workflow-node-card').count(),5);
});

test('Agent launcher shows a local entry hint to an unauthorized browser without a pairing form or unsolicited RPC', async t => {
  const {page,requests} = await openFixture(t, {width:390,height:760});
  await page.getByRole('button',{name:'Pi Agent 对话'}).click();
  const dialog=page.getByRole('dialog',{name:'Pi Agent 对话'});
  assert.ok(await dialog.isVisible());
  assert.match(await dialog.innerText(),/本机入口文件/);
  assert.equal(await page.locator('#pi-pair,#pi-pair-key').count(),0);
  assert.equal(await page.isVisible('#pi-form'),false);
  await page.keyboard.press('Escape');
  assert.equal(await dialog.isVisible(),false);
  assert.equal(await page.locator('.agent-composer,#btn-agent-compose').count(),0);
  assert.ok(!requests.some(([,url])=>url.startsWith('/api/pi/') || url.includes('compose-workflow')));
});

test('Pi guide edits survive a version conflict and can be reloaded', async t => {
  const {page} = await openFixture(t);
  let guide={revision:'r1',text:'- 扣背底 → 保留残差'}, busy=false;
  await page.route('**/api/pi/**', async route => {
    const path = new URL(route.request().url()).pathname;
    if(path.endsWith('/experience/edit')) {
      const edit=route.request().postDataJSON();
      if(edit.revision!==guide.revision) return route.fulfill({status:409,json:{detail:'经验已更新'}});
      guide={revision:'r2',text:edit.text}; return route.fulfill({json:guide});
    }
    const json=path.endsWith('/experience/read') ? guide : path.endsWith('/projects') ? {projects:[]} :
      {phase:busy?'working':'idle',busy,messages:[]};
    return route.fulfill({json});
  });
  await page.evaluate(()=>localStorage.setItem('pi-local-key','test-key')); // authorized by the local launcher
  await page.goto(origin+'/'); await page.click('#pi-toggle');
  await page.click('#pi-experience summary');
  const input=page.locator('#pi-guide');
  await input.fill('叠谱 → 保留掩膜'); await page.click('#pi-guide-save');
  await page.waitForFunction(()=>document.querySelector('#pi-guide-status').textContent==='已保存');
  assert.equal(guide.text,'叠谱 → 保留掩膜');
  guide={revision:'r3',text:'叠谱 → 保留坐标'};
  await input.fill('叠谱 → 待合并'); await page.click('#pi-guide-save');
  await page.waitForFunction(()=>document.querySelector('#pi-guide-status').textContent.includes('已更新'));
  assert.equal(await input.inputValue(),'叠谱 → 待合并');
  page.once('dialog',d=>d.accept()); await page.click('#pi-guide-load');
  await page.waitForFunction(()=>document.querySelector('#pi-guide').value==='叠谱 → 保留坐标');
  busy=true; await page.waitForFunction(()=>document.querySelector('#pi-guide').disabled);
});

test('Pi chat relays steering, shows actual node progress, and unlocks after stop', async t => {
  const {page} = await openFixture(t);
  const chat = {phase:'closed',busy:false,folder:'',messages:[]};
  const actions = [];
  await page.route('**/api/pi/**', async route => {
    const action = new URL(route.request().url()).pathname.split('/').at(-1);
    assert.equal(route.request().headers()['x-workbench-key'],'test-key');
    const body = route.request().postDataJSON() || {};
    if (action === 'open') Object.assign(chat,{folder:body.folder,phase:'idle',resumable:body.resumable});
    if (action === 'handoff') Object.assign(chat,{phase:'closed',terminal:{shell:'本机 shell',command:"pi --session '/test/a b.jsonl'"}});
    if (action === 'message') {
      actions.push(body.message);
      chat.messages.push({role:'user',text:body.message,files:[]});
      if(body.message==='说明结果') {
        chat.messages.push({role:'pi',text:'这是第一行。\n保留 <q> 轴。',files:[]});
        chat.playback={status:'done',total_started:1,steps:[{node:'job-sum',title:'离线积分'}]};
        Object.assign(chat,{phase:'idle',busy:false});
      } else Object.assign(chat,{phase:'working',busy:true});
    }
    if (action === 'stop') Object.assign(chat,{phase:'idle',busy:false});
    const progress = action==='state' && chat.busy ? {current:'align', nodes:fixture().nodes.map(
      ({node_id,parent_id,title,block_id})=>({node_id,parent_id,title,block_id}))} : null;
    await route.fulfill({json:action==='projects'?{projects:['/test/project']}:{...chat,progress}});
  });
  await page.evaluate(()=>localStorage.setItem('pi-local-key','test-key'));
  await page.goto(origin+'/'); await page.click('#pi-toggle');
  await page.fill('#pi-folder','/test/project');
  await page.check('#pi-resumable');
  page.once('dialog', dialog => dialog.accept());
  await page.click('#pi-open');
  await page.fill('#pi-message','执行'); await page.press('#pi-message','Shift+Enter');
  await page.locator('#pi-message').dispatchEvent('keydown',{key:'Enter',isComposing:true});
  assert.deepEqual(actions,[]);
  await page.keyboard.insertText('当前块'); await page.press('#pi-message','Enter');
  await page.waitForFunction(()=>document.querySelector('.workspace').inert);
  await page.locator('.workflow-node-card.is-running').first().waitFor({timeout:5000});
  await page.click('#pi-hide');
  await page.getByRole('button',{name:'返回 Agent 对话'}).click();
  assert.equal(await page.locator('#pi-log [data-role=user] p').innerText(),'执行\n当前块');
  await page.fill('#pi-message','保留 q'); await page.click('#pi-send');
  await page.waitForFunction(()=>document.querySelector('#pi-log').textContent.includes('保留 q'));
  await page.click('#pi-stop');
  await page.waitForFunction(()=>!document.querySelector('.workspace').inert);
  await page.fill('#pi-message','说明结果'); await page.press('#pi-message','Enter');
  await page.locator('#pi-log [data-role=pi]').waitFor();
  await page.keyboard.press('Escape');
  assert.match(await page.locator('#pi-playback').innerText(),/已完成[\s\S]*离线积分/);
  assert.equal(await page.locator('#tree-canvas-root [data-node-id="job-sum"]').count(),0);
  await page.click('#pi-toggle');
  assert.deepEqual(actions,['执行\n当前块','保留 q','说明结果']);
  assert.deepEqual(await page.locator('#pi-log article p').allTextContents(),[...actions,'这是第一行。\n保留 <q> 轴。']);
  await page.click('#pi-setup summary');
  page.once('dialog',d=>d.accept());
  await page.click('#pi-handoff');
  await page.locator('#pi-command').waitFor();
  assert.equal(await page.inputValue('#pi-command'),"pi --session '/test/a b.jsonl'");
  assert.ok(await page.isDisabled('#pi-send'));
});

test('global Play publishes pending nodes without a terminal or download', async t => {
  const {page,requests} = await openFixture(t, undefined, state => {
    state.nodes.forEach(n => { Object.assign(n, {pending:true,status:'pending',status_reason:'待执行'}); n.figures.forEach(f => f.checked=false); });
  });
  let downloads = 0;
  page.on('download', () => downloads++);
  await page.locator('#btn-play').click();
  await page.waitForFunction(() => APP_STATE.nodes.every(n => !n.pending));
  assert.equal(downloads, 0);
  assert.match(await page.locator('#toast').textContent(), /无终点，不导出/);
  assert.equal(requests.filter(([,url]) => url === '/api/play').length, 1);
});

test('export is a terminal node, and Play downloads the outputs without toolbar export buttons', async t => {
  const { page, requests } = await openFixture(t, undefined, state => {
    state.nodes.push({ ...state.nodes[2], node_id: 'out', parent_id: 'integrate', block_id: 'export_sink', title: '导出篮', figures: [],
      params_schema: [{ name: 'formats', label: '格式', kind: 'multiselect', tier: 'heavy', default: ['pptx'], options: ['pptx', 'png'].map(value => ({ value, label: value.toUpperCase() })) }],
      params_values: { formats: ['pptx'], figure_keys: [] } });
  });
  await page.locator('.workflow-node[data-node-id="out"]').click();
  assert.equal(await page.getByRole('button', { name: '在 终点 后追加或分叉' }).count(), 0);
  assert.equal(await page.locator('#export-slides-container').isVisible(), true);
  assert.equal(await page.locator('#btn-toggle-export').count(), 0);
  const download = page.waitForEvent('download');
  await page.locator('#btn-play').click();
  assert.equal((await download).suggestedFilename(), 'EELS_Outputs.zip');
  assert.ok(requests.some(([method, url]) => method === 'POST' && url === '/api/play'));
});

test('clicking a primary connection inserts one block on that edge, preserving siblings', async t => {
  const { page, requests } = await openFixture(t);
  const edge = page.locator('.edge-hit[data-from="align"][data-to="integrate"]');
  await edge.waitFor();
  const point = await edge.evaluate(path => {
    const p = path.getPointAtLength(path.getTotalLength() * .75);
    return new DOMPoint(p.x, p.y).matrixTransform(path.getScreenCTM()).toJSON();
  });
  assert.equal(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.classList.contains('edge-hit'), point), true,
    JSON.stringify(await page.evaluate(({ x, y }) => ({ point: { x, y }, element: document.elementFromPoint(x, y)?.outerHTML }), point)));
  await page.mouse.click(point.x, point.y);
  await page.locator('#drawer-modal.open').waitFor();
  assert.match(await page.locator('#drawer-modal-title').textContent(), /插入/);
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'integrate').parent_id === 'inserted');
  assert.equal(await page.evaluate(() => APP_STATE.nodes.find(n => n.node_id === 'partition').parent_id), 'align');
  assert.equal(await page.locator('.workflow-node.active').getAttribute('data-node-id'), 'inserted');
  assert.ok(requests.some(([method, url]) => method === 'POST' && url === '/api/edges/insert'));
  assert.equal(await page.locator('.edge-hit[data-from="inserted"][data-to="integrate"]').count(), 1);
});

test('reference connection supports keyboard insertion into only that comparison input', async t => {
  const { page } = await openFixture(t, undefined, state => {
    state.nodes[4].block_id = 'cross_branch_compare';
    state.nodes[4].params_values.ref_node_ids = ['integrate', 'root'];
    state.nodes[4].input_ids = ['partition', 'integrate', 'root'];
  });
  const edge = page.locator('.edge-hit[data-from="integrate"][data-to="compare"]');
  await edge.focus();
  await edge.press('Enter');
  await page.locator('#drawer-modal.open').waitFor();
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'compare').params_values.ref_node_ids.includes('inserted'));
  assert.deepEqual(await page.evaluate(() => APP_STATE.nodes.find(n => n.node_id === 'compare').params_values.ref_node_ids), ['inserted', 'root']);
  assert.equal(await page.evaluate(() => APP_STATE.nodes.find(n => n.node_id === 'compare').parent_id), 'partition');
});

test('extra area can be explicitly deleted with confirmation; current areas have no delete action', async t => {
  const { page, requests } = await openFixture(t, undefined, state => {
    state.nodes.push({ ...state.nodes[2], node_id: 'area1', parent_id: 'partition', title: 'area 1', block_id: 'partition_area', can_delete: false });
    state.nodes.push({ ...state.nodes[2], node_id: 'area3', parent_id: 'partition', title: 'area 3', block_id: 'partition_area', can_delete: true, delete_count: 1, unavailable: true });
  });
  await page.locator('.workflow-node[data-node-id="area1"]').click();
  assert.equal(await page.locator('#btn-delete-selected').isDisabled(), true);
  await page.locator('.workflow-node[data-node-id="area3"]').click();
  await page.locator('#btn-delete-selected').click();
  assert.equal(await page.locator('#delete-dialog').isVisible(), true);
  assert.match(await page.locator('#delete-message').textContent(), /area 3/);
  await page.locator('#btn-cancel-delete').click();
  assert.equal(requests.filter(([method]) => method === 'DELETE').length, 0);
  await page.locator('#btn-delete-selected').click();
  await page.locator('#btn-confirm-delete').click();
  await page.waitForFunction(() => !APP_STATE.nodes.some(n => n.node_id === 'area3'));
  assert.equal(await page.locator('.workflow-node[data-node-id="area1"]').count(), 1);
});

test('reviewed deletion asks inline and confirms immediately, including cross-branch dependents; no unlock writes', async t => {
  const { page, requests } = await openFixture(t, { width: 390, height: 844 }, state => {
    state.nodes[2].status = 'needs_review';
    state.nodes[2].status_reason = '需复核，但无需解除状态才能删除';
    state.nodes[4].block_id = 'cross_branch_compare';
    state.nodes[4].params_values.ref_node_ids = ['integrate'];
  }, 'integrate');
  let nativeDialogs = 0;
  page.on('dialog', async dialog => { nativeDialogs++; await dialog.dismiss(); });
  const before = await page.evaluate(() => structuredClone(APP_STATE));
  await page.locator('#btn-delete-selected').click();
  assert.equal(await page.locator('#delete-affected li').count(), 2);
  assert.match(await page.locator('#delete-affected').textContent(), /integrate/);
  assert.match(await page.locator('#delete-affected').textContent(), /compare/);
  assert.equal(await page.locator('#btn-cancel-delete').evaluate(el => el === document.activeElement), true);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#delete-dialog').isVisible(), false);
  assert.deepEqual(await page.evaluate(() => APP_STATE), before);
  assert.equal(await page.locator('#btn-delete-selected').evaluate(el => el === document.activeElement), true);
  assert.equal(requests.filter(([method]) => method !== 'GET').length, 0);
  await page.locator('#btn-delete-selected').click();
  const dialog = await page.locator('#delete-dialog').boundingBox();
  assert.ok(dialog.x >= 0 && dialog.x + dialog.width <= 390 && dialog.y + dialog.height <= 844);
  await page.locator('#btn-confirm-delete').click();
  await page.waitForFunction(() => !APP_STATE.nodes.some(n => n.node_id === 'integrate'));
  assert.equal(await page.locator('.workflow-node[data-node-id="compare"]').count(), 0);
  assert.equal(await page.locator('.workflow-node[data-node-id="partition"]').count(), 1);
  assert.equal(requests.filter(([method]) => method === 'DELETE').length, 1);
  assert.equal(requests.filter(([method]) => method === 'PATCH').length, 0);
  assert.equal(nativeDialogs, 0);
});

test('delete errors stay in the same confirmation dialog and can be retried without going back', async t => {
  const { page, requests } = await openFixture(t, undefined, () => {}, 'integrate');
  let first = true;
  await page.route('**/api/nodes/integrate', async route => {
    if (route.request().method() === 'DELETE' && first) {
      first = false;
      await route.fulfill({ status: 400, json: { detail: '测试删除失败' } });
    } else await route.fallback();
  });
  await page.locator('#btn-delete-selected').click();
  await page.locator('#btn-confirm-delete').click();
  await page.locator('#delete-error:not([hidden])').waitFor();
  assert.equal(await page.locator('#delete-error').textContent(), '测试删除失败');
  assert.equal(await page.locator('.workflow-node[data-node-id="integrate"]').count(), 1);
  assert.equal(await page.locator('#btn-confirm-delete').isEnabled(), true);
  // Repeated confirmation during one request cannot issue duplicate DELETEs.
  await page.evaluate(() => Promise.all([confirmNodeDeletion(), confirmNodeDeletion()]));
  await page.waitForFunction(() => !APP_STATE.nodes.some(n => n.node_id === 'integrate'));
  assert.equal(requests.filter(([method]) => method === 'DELETE').length, 1); // successful fallback request only
  assert.equal(await page.locator('#delete-dialog').isVisible(), false);
});

test('a scope changed by an earlier write is shown before deletion instead of silently deleting extra work', async t => {
  const { page, requests } = await openFixture(t, undefined, () => {}, 'integrate');
  await page.locator('#btn-delete-selected').click();
  await page.evaluate(() => {
    const state = structuredClone(APP_STATE);
    state.nodes.find(n => n.node_id === 'compare').params_values.ref_node_ids = ['integrate'];
    applyState(state);
  });
  await page.locator('#btn-confirm-delete').click();
  await page.locator('#delete-error:not([hidden])').waitFor();
  assert.match(await page.locator('#delete-error').textContent(), /删除范围/);
  assert.equal(await page.locator('#delete-affected li').count(), 2);
  assert.equal(requests.filter(([method]) => method === 'DELETE').length, 0);
  await page.locator('#btn-cancel-delete').click();
});

test('HAADF dropdown retains the selected axis through x-y-x updates', async t => {
  const { page } = await openFixture(t, undefined, state => {
    state.nodes[1].params_schema[0] = { name: 'align_dim', label: '对齐轴', kind: 'select', tier: 'heavy', default: 'x', options: ['y', 'x'].map(value => ({ value, label: value })) };
    state.nodes[1].params_values.align_dim = 'x';
  });
  const axis = page.getByLabel('对齐轴', { exact: true });
  assert.equal(await axis.inputValue(), 'x');
  await axis.selectOption('y');
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'align').params_values.align_dim === 'y');
  assert.equal(await axis.inputValue(), 'y');
  await axis.selectOption('x');
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'align').params_values.align_dim === 'x');
  assert.equal(await axis.inputValue(), 'x');
});

test('frame stack exposes the automatic pixel limit and stages the y drift direction', async t => {
  const { page, requests } = await openFixture(t, undefined, state => {
    const node = state.nodes[1];
    node.block_id = 'frame_stack';
    node.params_schema = [
      { name: 'max_shift', label: '最大搜索位移 (px；−1 自动)', kind: 'number', tier: 'heavy', min_val: -1, step: 1, default: -1 },
      { name: 'y_drift_direction', label: '原图 y 漂移方向', kind: 'select', tier: 'heavy', default: 'free',
        options: [{value:'free',label:'不限'}, {value:'up',label:'向上漂移'}, {value:'down',label:'向下漂移'}] },
    ];
    node.params_values = {max_shift:-1, y_drift_direction:'free'};
  });
  assert.equal(await page.getByLabel('最大搜索位移 (px；−1 自动)', { exact: true }).inputValue(), '-1');
  const drift = page.getByLabel('原图 y 漂移方向', { exact: true });
  assert.equal(await drift.inputValue(), 'free');
  await drift.selectOption('down');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.y_drift_direction === 'down');
  assert.equal(await drift.inputValue(), 'down');
  assert.equal(requests.filter(([method]) => method === 'PATCH').length, 1);
  assert.equal(requests.filter(([, url]) => url.endsWith('/execute')).length, 0);
});

test('partition count is numeric and commit-only; invalid and fractional counts never reach the API', async t => {
  const { page, requests } = await openFixture(t, undefined, state => {
    state.nodes[3].block_id = 'auto_partition';
    state.nodes[3].params_schema = [{ name: 'n_regions', label: '分区数', kind: 'number', tier: 'heavy', min_val: 2, max_val: 5, step: 1, default: 3 }];
    state.nodes[3].params_values.n_regions = 3;
  }, 'partition');
  const count = page.getByRole('spinbutton', { name: '分区数', exact: true });
  assert.equal(await count.inputValue(), '3');
  const patches = () => requests.filter(([method]) => method === 'PATCH').length;
  await count.fill('4');
  assert.equal(patches(), 0);
  await count.press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'partition').params_values.n_regions === 4);
  assert.equal(patches(), 1);
  for (const invalid of ['', '1', '6', '2.5']) {
    await count.fill(invalid); await count.press('Enter');
    assert.equal(patches(), 1);
    assert.equal(await count.evaluate(el => el.validity.valid), false);
  }
  await count.fill('2'); await count.press('Tab');
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'partition').params_values.n_regions === 2);
  assert.equal(patches(), 2);
});

test('numeric slider editing stays synchronized; unchanged topology retains the existing tree DOM', async t => {
  const { page, requests } = await openFixture(t);

  const number = page.getByLabel('检视行 数值', { exact: true });
  const slider = page.getByLabel('检视行', { exact: true });
  await slider.focus(); await slider.press('ArrowRight');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.inspect_row === 13);
  await number.fill('12'); await number.press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.inspect_row === 12);
  const tree = await page.locator('.tree-content').elementHandle();
  assert.equal(await slider.inputValue(), '12');
  await page.getByLabel('最大位移 (px) 数值', { exact: true }).fill('15');
  await page.getByLabel('最大位移 (px) 数值', { exact: true }).press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.max_shift === 15);
  assert.equal(await page.evaluate(el => el === document.querySelector('.tree-content'), tree), true);
  assert.equal(requests.filter(([method]) => method === 'PATCH').length, 3);
  const damping = page.getByLabel('阻尼 数值', { exact: true });
  await damping.fill('0.333'); await damping.press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.damping === 0.333);
  assert.equal(await damping.inputValue(), '0.333');
});

test('comparison floats at the midpoint when free; every input uses dashed nearest-side ports', async t => {
  const { page } = await openFixture(t, undefined, state => {
    state.nodes[4].block_id = 'cross_branch_compare';
    state.nodes[4].params_values.ref_node_ids = ['integrate'];
  });
  await page.addStyleTag({ content: '.tree-main .tree-children-list { gap: 160px; }' });
  await page.evaluate(() => layoutWorkflow());
  assert.equal(await page.locator('.tree-main .workflow-node[data-node-id="compare"]').count(), 0);
  const geometry = await page.evaluate(() => {
    const box = id => document.querySelector(`.workflow-node[data-node-id="${id}"]`).closest('.workflow-node-card').getBoundingClientRect();
    const [a, b, c] = ['partition', 'integrate', 'compare'].map(box);
    return { target: [(a.x + a.width / 2 + b.x + b.width / 2) / 2, (a.y + a.height / 2 + b.y + b.height / 2) / 2],
      actual: [c.x + c.width / 2, c.y + c.height / 2], parent: APP_STATE.nodes[4].parent_id };
  });
  assert.equal(geometry.parent, 'partition');
  geometry.target.forEach((value, i) => assert.ok(Math.abs(value - geometry.actual[i]) < 1, JSON.stringify(geometry)));
  assert.equal(await page.locator('.comparison-link').count(), 2);
  const ports = await page.locator('.comparison-link .edge-hit').evaluateAll(paths => paths.map(p => [p.dataset.fromPort, p.dataset.toPort]));
  assert.deepEqual(ports.sort(), [['bottom', 'top'], ['top', 'bottom']].sort());
  assert.equal(await page.locator('.comparison-link.parent').count(), 1);
});

test('multiple floating comparisons, nested comparison and downstream nodes never overlap after resize or reference edits', async t => {
  const { page } = await openFixture(t, undefined, state => {
    const compare = state.nodes[4];
    compare.block_id = 'cross_branch_compare';
    compare.params_values.ref_node_ids = ['integrate', 'root'];
    for (let i = 0; i < 5; i++) state.nodes.push({ ...compare, node_id: 'compare' + i, params_values: { ref_node_ids: ['integrate'] } });
    state.nodes.push({ ...state.nodes[2], node_id: 'downstream', parent_id: 'compare' });
    state.nodes.push({ ...compare, node_id: 'nested', parent_id: 'downstream', params_values: { ref_node_ids: ['compare0'] } });
  });
  const assertSeparate = async () => {
    await page.waitForFunction(() => document.querySelectorAll('.floating-comparison.is-positioned').length === 7);
    const boxes = await page.locator('.workflow-node-card').evaluateAll(cards => cards.map(card => card.getBoundingClientRect().toJSON()));
    for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j];
      assert.ok(!(a.x < b.right && a.right > b.x && a.y < b.bottom && a.bottom > b.y), JSON.stringify({ i, j, a, b }));
    }
    assert.equal(await page.locator('.workflow-node').count(), 12);
    await assertFits(page);
  };
  await assertSeparate();
  assert.equal(await page.locator('.floating-comparison[data-comparison-id="compare"] .workflow-node[data-node-id="downstream"]').count(), 1);
  const mainBefore = await page.locator('.tree-main').boundingBox();
  await page.evaluate(() => {
    const state = structuredClone(APP_STATE);
    state.nodes.find(n => n.node_id === 'compare').params_values.ref_node_ids = ['root'];
    applyState(state);
  });
  await assertSeparate();
  assert.deepEqual(await page.locator('.tree-main').boundingBox(), mainBefore);
  await page.setViewportSize({ width: 1024, height: 768 });
  await page.evaluate(() => layoutWorkflow());
  await assertSeparate();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => layoutWorkflow());
  await assertSeparate();
});

test('floating comparison main input remains insertable and reduced-motion disables entrance animation', async t => {
  const { page } = await openFixture(t, undefined, state => {
    state.nodes[4].block_id = 'cross_branch_compare';
    state.nodes[4].params_values.ref_node_ids = ['integrate'];
  });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  assert.equal(await page.locator('.floating-comparison > .workflow-node-card').evaluate(el => getComputedStyle(el).animationName), 'none');
  const edge = page.locator('.comparison-link.parent .edge-hit');
  await edge.focus(); await edge.press('Enter');
  await page.locator('#drawer-modal.open').waitFor();
  await page.locator('.drawer-add').click();
  await page.waitForFunction(() => APP_STATE.nodes.find(n => n.node_id === 'compare').parent_id === 'inserted');
  assert.equal(await page.locator('.floating-comparison[data-comparison-id="compare"]').count(), 1);
  assert.equal(await page.locator('.comparison-link .edge-hit[data-from="integrate"]').count(), 1);
});

test('nodes without figures or parameters still have usable actions and review warnings', async t => {
  const { page } = await openFixture(t, undefined, state => {
    state.nodes[0].figures = [];
    state.nodes[0].status = 'needs_review';
    state.nodes[0].status_reason = '测试警告，不得隐藏';
  });
  await page.locator('.workflow-node[data-node-id="root"]').click();
  assert.equal(await page.locator('.empty-hint').count(), 1);
  assert.equal(await page.locator('.status-strip').isVisible(), true);
  assert.match(await page.locator('.status-strip').textContent(), /测试警告/);
  assert.equal(await page.locator('.btn-snap-plus').isVisible(), true);
});

async function waitForPreviewPoint(page, y, x) {
  await page.waitForFunction(([y,x]) => {
    const point = document.querySelector('.spectrum-view')?.exportIndices();
    return point?.y === y && point?.x === x;
  }, [y,x]);
}

function linkedSpectrum(state) {
  const n = state.nodes[1]; n.block_id = 'zlp_exppoly2'; n.spectrum_preview = true; n.live_fit = true;
  n.figures = [];
  n.linked_figures = ['linked_haadf','linked_fit','linked_residual'].map(slot_id => ({slot_id,title:slot_id}));
  n.params_schema = [{name:'primary_windows',label:'主拟合窗 (meV)',kind:'windows'}];
  n.params_values = {primary_windows:[[-60,-20],[20,60]],window_mode:'manual'};
  n.window_editor = {mode:'manual',primary:[[-60,-20],[20,60]],alternate:[],x:[-100,-99,0,99,100],y:[1,2,50,2,1]};
}
async function svgPoint(locator, x, y) {
  return locator.evaluate((svg, p) => { const point = svg.createSVGPoint(); point.x=p.x; point.y=p.y;
    const transformed = point.matrixTransform(svg.getScreenCTM()); return {x:transformed.x,y:transformed.y}; }, {x,y});
}

async function dragFrom(page, {x,y}, dx, dy, ctrl = false) {
  if (ctrl) await page.keyboard.down('Control');
  await page.mouse.move(x,y); await page.mouse.down(); await page.mouse.move(x+dx,y+dy,{steps:4}); await page.mouse.up();
  if (ctrl) await page.keyboard.up('Control');
}

for (const block of ['pearson_background','zlp_toolbox_pearson','zlp_exppoly2']) {
  test(`${block}: axis navigation zooms fit and residual independently without editing windows`, async t => {
  const {page,requests} = await openFixture(t, undefined, state => {
    linkedSpectrum(state); state.nodes[1].block_id = block;
  });
  const main = page.locator('.local-spectrum-plot'); await main.locator('.plot-frame').waitFor(); await main.press('Enter');
  const handle = main.locator('[data-window="0"][data-side="0"]'), homeX = Number(await handle.getAttribute('x'));
  const lower = page.locator('.local-residual-plot'), residual = lower.locator('[data-curve="残差"]');
  const calls = requests.length;
  assert.equal(await page.locator('.axis-controls, .axis-drag').count(),0);
  const band = await svgPoint(main,219,137); // inside [-60,-20]
  const residualHome = await residual.getAttribute('d');
  await dragFrom(page,band,22,0,true);
  assert.notEqual(Number(await handle.getAttribute('x')),homeX,'Ctrl inside the band must zoom');
  assert.equal(await handle.getAttribute('aria-valuenow'),'-60');
  await main.press('Space'); assert.equal(Number(await handle.getAttribute('x')),homeX);
  const start = await svgPoint(main,333,137); // between the two editable bands
  await dragFrom(page,start,30,-10);
  assert.ok(Number(await handle.getAttribute('x')) > homeX);
  assert.equal(await handle.getAttribute('aria-valuenow'),'-60');
  assert.equal(await residual.getAttribute('d'),residualHome,'Main pan and zoom leave residual alone');
  const ticks = plot => plot.locator('.plot-y-tick').allTextContents();
  const residualY = await ticks(lower), mainY = await ticks(main), before = await residual.getAttribute('d');
  const anchor = await svgPoint(main,333,137);
  await dragFrom(page,anchor,45,10,true);
  assert.equal(await residual.getAttribute('d'),before,'Horizontal main zoom leaves residual X alone');
  assert.deepEqual(await ticks(lower),residualY,'residual Y remains independent');
  assert.deepEqual(await ticks(main),mainY,'horizontal zoom must leave the main Y axis alone');
  const horizontal = await residual.getAttribute('d');
  await dragFrom(page,anchor,-5,-60,true);
  assert.notDeepEqual(await ticks(main),mainY,'vertical zoom changes the main Y axis');
  assert.equal(await residual.getAttribute('d'),horizontal,'Vertical main zoom leaves residual alone');
  const rawBefore = await main.locator('[data-curve="原始谱"]').getAttribute('d');
  await dragFrom(page,await svgPoint(lower,333,137),40,0,true);
  assert.notEqual(await residual.getAttribute('d'),horizontal);
  assert.equal(await main.locator('[data-curve="原始谱"]').getAttribute('d'),rawBefore,'Residual zoom leaves main alone');
  await lower.press('Space');
  assert.equal(await residual.getAttribute('d'),residualHome);
  assert.equal(await main.locator('[data-curve="原始谱"]').getAttribute('d'),rawBefore,'Space restores only the selected plot');
  assert.equal(requests.length,calls);
  });
}

test('axis navigation locks the dominant direction and keeps the pointer anchor, preserving original export', async t => {
  const {page,requests} = await openFixture(t, undefined, state => Object.assign(state.nodes[1].figures[1],
    {has_curve_view:true,curve_layout:{size:[800,500],frame:[99,35,656,390]},curve_xlim:[3,0],curve_xlabel:'ΔE (meV)',fit_bands:[[.32,.67]]}));
  const item = page.locator('.fig-item[data-slot-id="row"]'), chart = item.locator('.curve-chart'), ink = chart.locator('svg');
  let loads = 0;
  await page.route('**/figures/row/curve', route => { loads++; return route.fulfill({json:{
    xlim:[3,0],ylim:[1,100],log_y:true,x_label:'ΔE (meV)',y_label:'counts',bands:[[1,2,'#aabbcc']],
    x:[3,2,1,0],series:[{label:'实测',color:'blue',dashed:false,y:[2,null,3,8]}],
  }}); });
  const home = await item.locator('img').getAttribute('src');
  const frame = chart.locator('.plot-frame'); await chart.scrollIntoViewIfNeeded();
  const b = await frame.boundingBox();
  const at = (fx,fy) => ({x:b.x+b.width*fx,y:b.y+b.height*fy});
  await dragFrom(page,at(.5,.2),18,0); // unmodified pan remains excluded inside a shaded fit interval
  assert.equal(loads,0); assert.equal(await item.locator('dialog[open]').count(),0);
  const p = at(.18,.73), viewBox = async () => (await ink.getAttribute('viewBox')).split(' ').map(Number);
  await dragFrom(page,p,40,16,true); await ink.waitFor({state:'attached'});
  const z = await viewBox();
  assert.ok(z[2]<1 && z[1]===0 && z[3]===1,'mostly right drag zooms only X');
  assert.ok(Math.abs((.18-z[0])/z[2]-.18)*b.width<1 && Math.abs((.73-z[1])/z[3]-.73)*b.height<1,'off-center anchor stays put');
  assert.deepEqual(await frame.boundingBox(),b,'same plot rectangle before and after the first drag');
  assert.equal(await item.locator('dialog[open]').count(),0,'release is not a click to enlarge');
  assert.equal((await ink.locator('path').getAttribute('d')).match(/M/g).length,2,'NaN breaks the line');
  await dragFrom(page,p,-25,0,true);
  const left = await viewBox();
  assert.ok(left[2]>z[2] && left[1]===0 && left[3]===1,'left drag zooms out only X');
  await page.keyboard.down('Control');
  await page.mouse.move(p.x,p.y); await page.mouse.down();
  await page.mouse.move(p.x+2,p.y-18); // select Y, then travel farther sideways
  await page.mouse.move(p.x+50,p.y-25); await page.mouse.up(); await page.keyboard.up('Control');
  const up = await viewBox();
  assert.ok(up[3]<1 && up[0]===left[0] && up[2]===left[2],'up locks Y even when the gesture turns');
  assert.ok(Math.abs((.73-up[1])/up[3]-.73)*b.height<1,'vertical zoom keeps the off-center pointer anchor');
  await dragFrom(page,p,3,17,true);
  const down = await viewBox();
  assert.ok(down[3]>up[3] && down[0]===up[0] && down[2]===up[2],'down drag zooms out only Y');
  await chart.click(); await item.locator('dialog[open]').waitFor();
  const panStart = await svgPoint(chart,180,130), beforePan = await viewBox();
  await dragFrom(page,panStart,-25,20); assert.notDeepEqual(await viewBox(),beforePan);
  await page.keyboard.press('Escape');
  await page.route('**/figures/row/export?*', route => route.fulfill({body:'original PNG fixture'}));
  const download = page.waitForRequest(r=>r.url().includes('/row/export?'));
  await item.locator('.figure-image-download').click();
  assert.equal(new URL((await download).url()).search,'?format=png');
  assert.equal(await item.locator('img').getAttribute('src'),home);
  const crop = item.locator('.plot-crop input'), prior = await viewBox();
  await crop.first().fill('4'); await crop.first().press('Enter'); assert.deepEqual(await viewBox(),prior,'invalid crop keeps last view');
  await crop.first().fill('1'); await crop.last().fill('2'); await crop.last().press('Enter');
  const cropped = await viewBox(); assert.ok(Math.abs(cropped[2]-1/3)<1e-10,'absolute crop on a descending axis');
  await dragFrom(page,at(.5,.2),18,0,true); assert.ok((await viewBox())[2]<cropped[2],'Ctrl zooms even on a shaded band');
  await item.locator('.curve-surface').press('Space'); assert.deepEqual(await viewBox(),cropped);
  assert.equal(await item.locator('dialog[open]').count(),0);
  assert.equal(loads,1); assert.equal(requests.filter(([m])=>m==='PATCH').length,0);
});

test('published automatic fit windows reappear left of the previous fit home and can be dragged to manual', async t => {
  const {page,requests} = await openFixture(t, undefined, state => {
    linkedSpectrum(state);
    const n = state.nodes[1];
    n.params_values.primary_windows = n.window_editor.primary = [[35,70]];
    n.params_values.display_from_fit_start = true;
    n.params_schema.push({name:'window_mode',label:'选窗方式',kind:'select',options:['manual','auto'].map(value=>({value,label:value}))});
  }, 'root');
  const auto = [[-55,-20],[-10,25]], x = Array.from({length:201},(_,i)=>i-100);
  await page.route('**/api/nodes/align/spectrum', route => route.fulfill({json:{
    x, axes:[], indices:{}, energy_unit:'meV', display:{lo:35,hi:100}, // e.g. last published display before selecting auto
    curves:{'原始谱':x.map(v=>1+Math.abs(v))},
  }}));
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const raw = page.locator('.local-spectrum-plot');
  const handle = raw.locator('[data-window="0"][data-side="0"]');
  await handle.waitFor(); assert.equal(await handle.getAttribute('aria-valuenow'),'35');
  await page.route('**/api/nodes/align/execute', async route => {
    await route.fulfill({json:{state:await page.evaluate(auto => {
      const state = structuredClone(APP_STATE), n = state.nodes[1];
      n.pending = false;
      n.window_editor = n.params_values.window_mode === 'auto' ? {mode:'auto',primary:auto} :
        {mode:'manual',primary:n.params_values.primary_windows};
      return state;
    }, auto)}});
  });
  const mode = page.getByLabel('选窗方式',{exact:true});
  await mode.selectOption('auto');
  await page.waitForFunction(() => APP_STATE.nodes[1].window_editor?.mode === 'auto' && !APP_STATE.nodes[1].pending);
  await handle.waitFor();
  assert.equal(await raw.locator('.fit-window-band').count(),2);
  assert.equal(await handle.getAttribute('aria-valuenow'),'-55');
  const start = await svgPoint(raw,Number(await handle.getAttribute('x'))+6,120);
  await page.mouse.click(start.x,start.y);
  assert.equal(requests.filter(([m])=>m==='PATCH').length,1,'A click must not leave automatic mode');
  const patched = page.waitForRequest(r=>r.method()==='PATCH');
  await dragFrom(page,start,18,0);
  const {window_mode,primary_windows} = (await patched).postDataJSON().params;
  assert.equal(window_mode,'manual');
  assert.equal(await mode.inputValue(),'manual');
  assert.ok(primary_windows[0][0]>-55 && primary_windows[0][0]<-20);
  assert.equal(primary_windows[0][1],-20);
  assert.deepEqual(primary_windows[1],auto[1]);
});

test('initial display guides mark the finite data edges independently in each enlarged plot', async t => {
  const {page} = await openFixture(t, undefined, linkedSpectrum, 'root');
  const x = Array.from({length:201},(_,i)=>100-i);
  await page.route('**/align/spectrum', route => route.fulfill({json:{x, indices:{}, axes:[], energy_unit:'meV', curves:{
    '原始谱':x.map(e=>e >= -80 && e !== 0 ? Math.abs(e) : null),
    '残差':x.map(e=>e <= 70 && e >= -55 ? 1 : null),
  }}}));
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const raw = page.locator('.local-spectrum-plot'), residual = page.locator('.local-residual-plot');
  const ink = raw.locator('[data-curve="原始谱"]');
  const normal = await ink.getAttribute('d');
  await raw.press('Enter');
  for (const [plot, expected] of [[raw,[-80,100]],[residual,[-55,70]]]) {
    const handles = plot.locator('[data-display-range]');
    assert.deepEqual(await handles.evaluateAll(nodes=>nodes.map(n=>Number(n.getAttribute('aria-valuenow')))),expected);
    const bounds = await displayGuidePositions(plot);
    assert.ok(bounds[0]>48 && bounds[1]<618,'Guides are inside the plot frame without dropping an edge channel');
  }
  await page.keyboard.press('Escape');
  assert.equal(await ink.getAttribute('d'),normal,'Opening and closing the enlarged view does not crop the plot');
});

const displayGuidePositions = plot => plot.locator('.display-range-boundary').evaluateAll(lines=>lines.map(line=>Number(line.getAttribute('x1'))));

test('enlarged linked spectra use icon tools and draggable disjoint display ranges without writing parameters', async t => {
  const {page,requests} = await openFixture(t, undefined, linkedSpectrum);
  const raw = page.locator('.local-spectrum-plot'), residual = page.locator('.local-residual-plot');
  const view = page.locator('.spectrum-view');
  await raw.locator('.plot-frame').waitFor();
  const chrome = view.locator('.fig-toolbar, .plot-crop');
  assert.ok((await chrome.all()).length >= 5 && await chrome.first().isVisible());
  await residual.press('Enter');
  assert.equal(await view.locator('.fig-toolbar:visible, .plot-crop:visible').count(),0);
  assert.deepEqual(await raw.locator('.fit-window-label').allTextContents(),['-60 meV','-20 meV','20 meV','60 meV']);
  assert.deepEqual(await residual.locator('.display-range-label').allTextContents(),['-100 meV','100 meV']);
  const displayButton = page.getByRole('button',{name:'增加残差显示区间'});
  const fitButton = page.getByRole('button',{name:'增加拟合区间'});
  assert.equal(await displayButton.textContent(),''); assert.equal(await fitButton.textContent(),'');
  const initial = await displayGuidePositions(residual);
  assert.equal(initial.length,2);
  assert.ok(initial[0]>48 && initial[1]<618,'A full trace has a small margin on both ends');
  const rawInk = await raw.locator('[data-curve="原始谱"]').getAttribute('d');
  const trace = residual.locator('[data-curve="残差"]'), ink = await trace.getAttribute('d');
  await dragFrom(page,await svgPoint(residual,initial[0],140),60,0);
  const edge = residual.locator('[data-display-range="0"][data-side="0"]');
  const value = await edge.getAttribute('aria-valuenow');
  assert.ok(Number(value)>-100);
  assert.deepEqual(await displayGuidePositions(raw),initial);
  assert.equal(await trace.getAttribute('d'),ink,'Display crop clips rather than resampling the curve');
  assert.equal(await raw.locator('[data-curve="原始谱"]').getAttribute('d'),rawInk);
  const beforeZoom = await displayGuidePositions(residual);
  await dragFrom(page,await svgPoint(residual,beforeZoom[0],140),38,0,true);
  assert.equal(await edge.getAttribute('aria-valuenow'),value,'Ctrl changes the view, not the display interval');
  assert.notDeepEqual(await displayGuidePositions(residual),beforeZoom);
  await residual.press('Space');
  assert.deepEqual(await displayGuidePositions(residual),beforeZoom);
  await displayButton.click();
  const rects = await trace.evaluate(path=>{
    const id = path.getAttribute('clip-path').slice(5,-1);
    return [...document.getElementById(id).children].map(r=>[r.x.baseVal.value,r.x.baseVal.value+r.width.baseVal.value]);
  });
  assert.equal(rects.length,2);
  assert.ok(rects[0][0]>48 && rects[0][1]<rects[1][0],'Disjoint intervals leave unpainted space');
  assert.equal(await residual.locator('.display-range-boundary').count(),4);
  await page.evaluate(()=>renderActiveNode());
  await residual.locator('.display-range-boundary').nth(3).waitFor({state:'attached'});
  assert.equal(await displayButton.isVisible(),true,'Selected pane survives a live redraw');
  assert.equal(requests.filter(([m,url])=>m==='PATCH' || url.endsWith('/execute')).length,0);
  await raw.focus();
  await page.getByRole('button',{name:'增加原谱显示区间'}).click();
  assert.equal(await raw.locator('.display-range-boundary').count(),4,'Initially full range can split into two');
  const patched = page.waitForRequest(r=>r.method()==='PATCH');
  await fitButton.click();
  const params = (await patched).postDataJSON().params;
  assert.equal(params.window_mode,'manual');
  assert.deepEqual(params.primary_windows.slice(0,2),[[-60,-20],[20,60]]);
  assert.equal(params.primary_windows.length,3);
  assert.ok(params.primary_windows[2][0]<params.primary_windows[2][1]);
  await page.waitForFunction(()=>!APP_STATE.nodes[1].pending && APP_STATE.nodes[1].window_editor.primary.length===3);
  await raw.locator('[data-window="2"][data-side="0"]').waitFor();
  assert.equal(await residual.locator('[data-window]').count(),0);
  await page.getByRole('button',{name:'关闭放大（Esc）'}).press('Escape');
  await chrome.first().waitFor();
  assert.equal(await view.locator('[data-display-range]').count(),0);
});

test('spectrum marks take priority over intervals, drag along the trace and delete without editing windows', async t => {
  const {page,requests} = await openFixture(t,undefined,linkedSpectrum,'root');
  const x = Array.from({length:201},(_,i)=>i-100);
  await page.route('**/align/spectrum', route => route.fulfill({json:{x, indices:{}, axes:[], energy_unit:'meV',
    display:{energy_unit:'eV',x_factor:.001}, curves:{'原始谱':x.map(v=>(v>=-42 && v<=-40)?null:200+v),'残差':x.map(()=>1)},
  }}));
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const raw = page.locator('.local-spectrum-plot'), residual = page.locator('.local-residual-plot');
  await raw.locator('.plot-frame').waitFor(); await raw.press('Enter');
  assert.deepEqual(await raw.locator('.fit-window-label').allTextContents(),['-0.06 eV','-0.02 eV','0.02 eV','0.06 eV']);
  const [left,right] = await displayGuidePositions(raw);
  const at = e => left+(e+100)/200*(right-left);
  const pos = await svgPoint(raw,at(-39.8),160);
  await page.mouse.move(pos.x,pos.y);
  assert.doesNotMatch(await raw.textContent(),/鼠标：/);
  await page.evaluate(() => document.querySelector('.spectrum-view').setDisplayRanges('spectrum',[[-39,100]]));
  const mark = page.getByRole('button',{name:'标记曲线点'});
  await mark.click(); await page.mouse.click(pos.x,pos.y);
  assert.equal(await mark.getAttribute('aria-pressed'),'false');
  const marker = raw.locator('.spectrum-point-marker');
  assert.equal(await marker.locator('text').textContent(),'-39 meV','Missing channels are skipped');
  const guide = await marker.evaluate(group=>{
    const dot = group.querySelector('.spectrum-marker-dot'), line = group.querySelector('line');
    return ['cx','cy'].map(k=>dot.getAttribute(k)).concat(['x1','x2','y1','y2','stroke-dasharray'].map(k=>line.getAttribute(k)));
  });
  assert.deepEqual(guide.slice(2),[guide[0],guide[0],guide[1],'290','4 3']);
  assert.equal(await residual.locator('.spectrum-point-marker').count(),0);
  await dragFrom(page,await svgPoint(raw,333,150),22,0,true);
  assert.equal(await marker.locator('text').textContent(),'-39 meV');
  assert.notEqual(await marker.locator('.spectrum-marker-dot').getAttribute('cx'),guide[0],'Marker tracks the absolute energy while zooming');
  await raw.press('Space');
  const fitHandle = raw.locator('[data-window="0"][data-side="1"]');
  await fitHandle.click({position:{x:4,y:60}});
  assert.equal(await page.getByRole('button',{name:'删除选中拟合区间'}).isVisible(),true);
  const dot = await svgPoint(raw,Number(guide[0]),Number(guide[1]));
  await page.mouse.click(dot.x,dot.y);
  assert.equal(await marker.getAttribute('aria-pressed'),'true','Clicking the dot on a display edge and inside a fit band selects only the dot');
  assert.equal(await raw.locator('.selected-plot-range').count(),0);
  const removeMark = page.getByRole('button',{name:'删除选中标记点'});
  assert.equal(await removeMark.isVisible(),true);
  const target = await svgPoint(raw,at(-25),Number(guide[1]));
  await dragFrom(page,dot,target.x-dot.x,0);
  assert.ok(Math.abs(parseFloat(await marker.locator('text').textContent())+25)<=1);
  assert.notEqual(await marker.locator('.spectrum-marker-dot').getAttribute('cy'),guide[1],'The dot follows the curve rather than the pointer Y');
  assert.equal(await marker.getAttribute('aria-pressed'),'true');
  await page.keyboard.press('Delete');
  assert.equal(await marker.count(),0);
  await mark.click(); await page.mouse.click(pos.x,pos.y);
  await removeMark.click();
  assert.equal(await marker.count(),0);
  assert.equal(await raw.locator('[data-display-range="0"][data-side="0"]').getAttribute('aria-valuenow'),'-0.039');
  assert.equal(await fitHandle.getAttribute('aria-valuenow'),'-0.02');
  assert.equal(requests.filter(([m,url])=>m==='PATCH' || url.endsWith('/execute')).length,0);
});

test('display crop rescales retained data and both range types can be deleted; sidebar edits stay display-only', async t => {
  const {page,requests} = await openFixture(t,undefined,linkedSpectrum,'root');
  const x = Array.from({length:201},(_,i)=>i-100), raw = x.map(e=>e < -85 ? 5000 : 10+Math.abs(e)/10);
  await page.route('**/align/spectrum', route=>route.fulfill({json:{x, indices:{}, axes:[], energy_unit:'meV',
    curves:{'原始谱':raw,'拟合谱':raw.map(v=>v-1),'残差':x.map(()=>1)}}}));
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const main = page.locator('.local-spectrum-plot'), lower = page.locator('.local-residual-plot');
  const high = async () => Math.max(...(await main.locator('.plot-y-tick').allTextContents()).map(Number));
  await main.locator('.plot-frame').waitFor();
  assert.ok(await high() > 1000);
  await main.press('Enter');
  const residualInk = await lower.locator('[data-curve="残差"]').getAttribute('d');
  await dragFrom(page,await svgPoint(main,(await displayGuidePositions(main))[0],142),60,0);
  assert.ok(await high() < 100,'Discarded high-intensity channels must not set the Y scale');
  assert.equal(await lower.locator('[data-curve="残差"]').getAttribute('d'),residualInk);
  const displayEdge = main.locator('[data-display-range="0"][data-side="0"]');
  const croppedStart = await displayEdge.getAttribute('aria-valuenow');
  await page.getByRole('button',{name:'增加原谱显示区间'}).click();
  assert.equal(await main.locator('.display-range-boundary').count(),4);
  const extraX = Number(await main.locator('.display-range-boundary').first().getAttribute('x1'));
  const extra = await svgPoint(main,extraX,235);
  await page.mouse.click(extra.x,extra.y);
  await page.getByRole('button',{name:'删除选中显示区间'}).click();
  assert.equal(await main.locator('.display-range-boundary').count(),2);
  assert.equal(await displayEdge.getAttribute('aria-valuenow'),croppedStart);
  assert.equal(requests.filter(([m])=>m==='PATCH').length,0);

  const fitSecond = await svgPoint(main,48+(40+100)/200*570,105);
  await page.mouse.click(fitSecond.x,fitSecond.y);
  await page.getByRole('button',{name:'删除选中拟合区间'}).waitFor();
  const patched = page.waitForRequest(r=>r.method()==='PATCH');
  await page.keyboard.press('Delete');
  assert.deepEqual((await patched).postDataJSON().params,{window_mode:'manual',primary_windows:[[-60,-20]]});
  await page.waitForFunction(()=>!APP_STATE.nodes[1].pending && APP_STATE.nodes[1].window_editor.primary.length===1);
  await page.getByRole('button',{name:'关闭放大（Esc）'}).press('Escape');
  await page.getByText('显示裁剪区间',{exact:true}).click();
  const residualRanges = page.getByRole('group',{name:'残差显示区间 (meV)',exact:true});
  const start = residualRanges.getByRole('spinbutton').first();
  await start.fill('-10'); await start.press('Enter');
  const clip = lower.locator('clipPath rect');
  assert.ok(Number(await clip.getAttribute('x'))>48);
  assert.ok(await high() < 100,'Sidebar and enlarged crop use the same display ranges');
  await residualRanges.getByRole('button',{name:'删除残差显示区间 (meV)区间',exact:true}).click();
  assert.equal(Number(await clip.getAttribute('x')),48,'Deleting the final display range restores the whole view');
  assert.equal(requests.filter(([m])=>m==='PATCH').length,1,'Only fit-window deletion writes parameters');
});

test('independent residual crop, narrow Shift handle and fit refresh preserve absolute axes after Ctrl zoom', async t => {
  const {page} = await openFixture(t, undefined, state => {
    linkedSpectrum(state);
    const n = state.nodes[1]; n.window_editor.primary = n.params_values.primary_windows = [[-40,-39.9]];
    n.params_values.display_from_fit_start = true;
  });
  const raw = page.locator('.local-spectrum-plot'), residual = page.locator('.local-residual-plot');
  await raw.locator('.plot-frame').waitFor();
  const handle = raw.locator('[data-window="0"][data-side="1"]');
  const xTicks = plot => plot.locator('.plot-x-tick').allTextContents();
  const yTicks = plot => plot.locator('.plot-y-tick').allTextContents();
  const crop = page.locator('.residual-pane .plot-crop input');
  const rawTicks = await xTicks(raw);
  await crop.first().fill('10'); await crop.last().fill('50'); await crop.last().press('Enter');
  await raw.press('Enter');
  assert.deepEqual(await xTicks(raw),rawTicks); assert.notDeepEqual(await xTicks(residual),rawTicks);
  const cropped = await xTicks(residual);
  const pointer = async () => svgPoint(raw, Number(await handle.getAttribute('x'))+4,133);
  await dragFrom(page,await pointer(),30,0,true);
  assert.equal(await handle.getAttribute('aria-valuenow'),'-39.9'); assert.deepEqual(await xTicks(residual),cropped);
  const x = await xTicks(raw), y = await yTicks(residual);
  assert.notDeepEqual(x,rawTicks);
  let serial = 0;
  await page.route('**/api/nodes/align/spectrum', route => {
    const axis = Array.from({length:201},(_,i)=>i-100);
    return route.fulfill({json:{x:axis, indices:{y:18,x:24}, axes:[{name:'y',size:36},{name:'x',size:48}],
      haadf:{data_url:figure('haadf').data_url,width:48,height:36,x_axis:'x',y_axis:'y'}, energy_unit:'meV', display:{lo:-30, hi:100},
      warnings:[`new fit ${++serial}`], curves:{'原始谱':axis.map(Math.abs),'拟合谱':axis,'残差':axis.map(v=>v*1e4)}}});
  });
  const applied = page.waitForRequest(r=>r.url().endsWith('/params') && r.method()==='PATCH');
  const start = await pointer();
  const fromX = Number(await handle.getAttribute('x')), scale = await raw.evaluate(svg=>svg.getScreenCTM().a);
  await page.keyboard.down('Shift'); await dragFrom(page,start,25,0); await page.keyboard.up('Shift');
  const [[a,b]] = (await applied).postDataJSON().params.primary_windows;
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => !APP_STATE.nodes[1].pending);
  await raw.press('Enter');
  assert.ok(a>-40 && Math.abs(b-a-.1)<1e-5,'Shift on the boundary moves both edges by the same energy');
  await page.waitForFunction(()=>document.querySelector('.spectrum-status').textContent.includes('new fit') && !document.querySelector('.plot-title').textContent.includes('预拟合'));
  assert.deepEqual(await xTicks(raw),x);
  assert.notDeepEqual(await yTicks(residual),y,'Automatic residual Y recovers if the new trace is entirely outside its old frame');
  const residualY = await residual.locator('[data-curve="残差"]').getAttribute('d');
  assert.ok([...residualY.matchAll(/[ML]([\d.-]+),([\d.-]+)/g)].some(([,x,y]) => x>=48 && x<=618 && y>=33 && y<=290),
    'The fitted residual actually has points inside the cropped plot');
  const moved = Number(await handle.getAttribute('x'));
  assert.ok(Math.abs((moved-fromX)*scale-25)<1.5,'fit boundary stays under the pointer in the zoomed coordinates');
  await page.evaluate(()=>renderActiveNode()); await handle.waitFor();
  assert.deepEqual(await xTicks(raw),x); assert.deepEqual(await xTicks(residual),cropped);
  await dragFrom(page,await svgPoint(residual,300,130),22,0,true); assert.notDeepEqual(await xTicks(residual),cropped);
  await residual.press('Space'); assert.deepEqual(await xTicks(residual),cropped); assert.deepEqual(await xTicks(raw),x);
  assert.deepEqual(await crop.evaluateAll(ns=>ns.map(n=>n.value)),['10','50']);
});

test('narrow calibrated spectrum shows numeric slider and absolute interval in meV while PATCH stays in eV', async t => {
  const {page} = await openFixture(t, undefined, state => {
    const n = state.nodes[1]; n.energy_axis = {native:'eV',display:'meV'};
    n.params_schema = [{name:'zoom_halfwidth',label:'显示半宽',kind:'slider',min_val:.1,max_val:1,step:.1,default:.5},
      {name:'range_ev',label:'能窗 eV（起点..终点）',kind:'text',default:'-0.02..0.015'}];
  });
  const number = page.getByLabel('显示半宽 (meV) 数值'); assert.equal(await number.inputValue(),'500');
  const range = page.getByLabel('能窗 meV（起点..终点）'); assert.equal(await range.inputValue(),'-20..15');
  const patch = () => page.waitForRequest(r=>r.method()==='PATCH' && r.url().endsWith('/params'));
  let req = patch(); await number.fill('622'); await number.press('Enter');
  assert.equal((await req).postDataJSON().params.zoom_halfwidth,.622);
  await page.waitForFunction(()=>APP_STATE.nodes[1].params_values.zoom_halfwidth===.622);
  req = patch(); await range.fill('-15..12'); await range.press('Tab');
  assert.equal((await req).postDataJSON().params.range_ev,'-0.015..0.012');
});

test('fit windows show channel-scale digits; focus and editing other bounds preserve the original precision', async t => {
  const raw = [[-60.123456, -20.765432], [20.345678, 20.349121]];
  const {page} = await openFixture(t, undefined, state => {
    linkedSpectrum(state);
    const node = state.nodes[1];
    node.energy_axis = {native:'eV',display:'meV',channel_step:.00024};
    node.window_editor.primary = node.params_values.primary_windows = raw;
  });
  const lo = page.getByLabel('主拟合窗 (meV) 第1段起点'), hi = page.getByLabel('主拟合窗 (meV) 第1段终点');
  assert.equal(await lo.inputValue(), '-60.1');
  assert.equal(await hi.inputValue(), '-20.8');
  assert.equal(await hi.getAttribute('title'), '-20.765432');
  assert.equal(await page.getByLabel('主拟合窗 (meV) 第2段起点').inputValue(), '20.346');
  assert.equal(await page.getByLabel('主拟合窗 (meV) 第2段终点').inputValue(), '20.349');
  await page.locator('.fit-window-label').first().waitFor();
  assert.equal(await page.locator('.fit-window-label').first().textContent(), '-60.1–-20.8 meV');
  await lo.press('Enter'); await lo.press('Tab');
  assert.deepEqual(await page.evaluate(() => APP_STATE.nodes[1].params_values.primary_windows), raw);
  await lo.fill('-61.06'); await lo.press('Enter'); await lo.press('ArrowUp');
  assert.equal(await lo.inputValue(), '-60.8');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.primary_windows[0][0] === -60.82);
  assert.deepEqual(await page.evaluate(() => APP_STATE.nodes[1].params_values.primary_windows), [[-60.82, raw[0][1]], raw[1]]);
});

test('wide-spectrum windows and energy parameters round trip displayed eV to recipe meV', async t => {
  const {page} = await openFixture(t, undefined, state => {
    linkedSpectrum(state); const n = state.nodes[1]; n.energy_axis = {native:'meV',display:'eV'};
    n.params_schema.push({name:'energy_scale_mev',label:'能量数值尺度 (meV)',kind:'number',default:100});
  });
  const scale = page.getByLabel('能量数值尺度 (eV)',{exact:true});
  assert.equal(await scale.inputValue(),'0.1');
  const param = () => page.waitForRequest(r=>r.url().endsWith('/params') && r.method()==='PATCH');
  let request = param(); await scale.fill('.25'); await scale.press('Enter');
  assert.equal((await request).postDataJSON().params.energy_scale_mev,250);
  await page.waitForFunction(()=>APP_STATE.nodes[1].params_values.energy_scale_mev===250);
  const start = page.getByLabel('主拟合窗 (eV) 第1段起点'); assert.equal(await start.inputValue(),'-0.06');
  await start.fill('-.064'); await start.press('Enter'); await start.press('ArrowUp');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.primary_windows[0][0] === -63);
  assert.deepEqual(await page.evaluate(() => APP_STATE.nodes[1].params_values.primary_windows),[[-63,-20],[20,60]]);
});

async function assertScientificYTicksClear(plot) {
  const { name, canvasLeft, labelLeft, labelRight, ticks } = await plot.evaluate(svg => {
    const label = svg.querySelector('.plot-y-label').getBoundingClientRect();
    return {
      name: svg.getAttribute('aria-label'),
      canvasLeft: new DOMPoint(svg.viewBox.baseVal.x, 0).matrixTransform(svg.getScreenCTM()).x,
      labelLeft: label.left, labelRight: label.right,
      ticks: Array.from(svg.querySelectorAll('.plot-y-tick'), n => ({
        text: n.textContent, left: n.getBoundingClientRect().left,
      })),
    };
  });
  assert.ok(labelLeft > canvasLeft, `${name}: axis name must remain inside the viewBox (${labelLeft} vs ${canvasLeft})`);
  assert.ok(ticks.some(tick => /e[+-]\d+/.test(tick.text)), 'Fixture must show scientific notation');
  for (const tick of ticks) assert.ok(tick.left > labelRight, `Y tick ${tick.text} must clear the axis name`);
}

test('scientific y ticks clear axis names in linked spectra, residuals and HAADF', async t => {
  const {page} = await openFixture(t, {width:640,height:720}, linkedSpectrum, 'root');
  const raw = [1e105, 3e105, 2e105];
  await page.route('**/api/nodes/align/spectrum', route => route.fulfill({json:{
    x:[-100, 0, 100], energy_unit:'meV', indices:{x:24,y:18}, axes:[], note:'Scientific ticks fixture',
    curves:{'原始谱':raw, '拟合谱':raw, '残差':[-2e-105, 1e-105, -4e-105]},
    haadf:{data_url:figure('haadf').data_url, width:48, height:36, x_axis:'x', y_axis:'y',
      y_coord:{offset:-4e-120, scale:1e-121}, y_label:'y (nm)'},
  }}));
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const main = page.locator('.local-spectrum-plot');
  await main.locator('.plot-y-tick').first().waitFor();
  for (const zoomed of [false, true]) {
    if (zoomed) await main.press('Enter');
    for (const plot of [main, page.locator('.local-residual-plot'), page.locator('.haadf-point-view svg')]) {
      await assertScientificYTicksClear(plot);
    }
  }
});

test('fit and residual use independent SVG viewports with fit windows confined to the main plot', async t => {
  const {page, requests} = await openFixture(t, undefined, linkedSpectrum);
  await page.locator('[data-curve="原始谱"]').waitFor();
  const main = page.locator('.local-spectrum-plot'), residual = page.locator('.local-residual-plot');
  assert.equal(await residual.count(), 1);
  assert.equal(await residual.isVisible(), true);
  assert.equal(await main.locator('[data-curve="残差"]').count(), 0);
  assert.equal(await residual.locator('[data-curve="残差"]').count(), 1);
  for (const plot of [main, residual]) {
    assert.equal(await plot.locator('.plot-frame').count(), 1);
    assert.equal(await plot.locator('.plot-x-label').count(), 1);
    assert.equal(await plot.evaluate(svg => getComputedStyle(svg).overflow), 'hidden');
  }
  assert.equal(await residual.locator('[data-window], .fit-window-boundary').count(), 0);
  assert.deepEqual(await main.locator('.plot-key .plot-legend').allTextContents(), ['原始谱', '拟合谱']);
  assert.deepEqual(await residual.locator('.plot-key .plot-legend').allTextContents(), ['残差']);
  for (const plot of [main, residual]) {
    const corner = await plot.evaluate(svg => {
      const frame = svg.querySelector('.plot-frame').getBoundingClientRect();
      const key = svg.querySelector('.plot-key');
      const bounds = key.getBoundingClientRect();
      return { x:(bounds.right - frame.left)/frame.width, y:(bounds.top - frame.top)/frame.height,
        bottom:bounds.bottom <= frame.bottom, pointer:getComputedStyle(key).pointerEvents };
    });
    assert.ok(corner.x > .95 && corner.x < 1 && corner.y >= 0 && corner.y < .1 && corner.bottom, JSON.stringify(corner));
    assert.equal(corner.pointer, 'none');
  }
  const frame = await main.locator('.plot-frame').evaluate(rect => ({
    top:Number(rect.getAttribute('y')), bottom:Number(rect.getAttribute('y')) + Number(rect.getAttribute('height')),
  }));
  const windows = await main.locator('[data-window], .fit-window-boundary').evaluateAll(nodes => nodes.map(n => ({
    top:Number(n.getAttribute(n.tagName === 'line' ? 'y1' : 'y')),
    bottom:n.tagName === 'line' ? Number(n.getAttribute('y2')) : Number(n.getAttribute('y')) + Number(n.getAttribute('height')),
  })));
  assert.equal(windows.length, 10);
  assert.ok(windows.every(window => window.top === frame.top && window.bottom === frame.bottom));
  const mainBox = await main.boundingBox(), residualBox = await residual.boundingBox();
  assert.ok(mainBox.x + mainBox.width <= residualBox.x && mainBox.y === residualBox.y, 'Normal view places the spectra side by side');
  for (const x of [48, 618]) {
    const a = await svgPoint(main, x, 33), b = await svgPoint(residual, x, 33);
    assert.ok(Math.abs((a.x - mainBox.x) - (b.x - residualBox.x)) < 1, 'Both plots keep the same energy scale');
  }
  const before = await main.locator('.fit-window-boundary').first().getAttribute('x1');
  const residualCurve = residual.locator('[data-curve="残差"]'), residualBefore = await residualCurve.getAttribute('d');
  const from = await svgPoint(residual, 160, 65), to = await svgPoint(residual, 220, 65);
  await page.mouse.move(from.x, from.y); await page.mouse.down();
  await page.mouse.move(to.x, to.y, {steps:6}); await page.mouse.up();
  assert.equal(await main.locator('.fit-window-boundary').first().getAttribute('x1'),before,'Residual pan leaves fit X alone');
  assert.notEqual(await residualCurve.getAttribute('d'),residualBefore,'Residual pan still moves the residual');
  assert.equal(await main.locator('[data-window="0"][data-side="0"]').getAttribute('aria-valuenow'),'-60');
  assert.equal(requests.filter(([method]) => method === 'PATCH').length, 0);
});

test('a captured fit-window drag stops editing below the fit frame, including on release', async t => {
  const {page, requests} = await openFixture(t, undefined, linkedSpectrum);
  const main = page.locator('.local-spectrum-plot'), residual = page.locator('.local-residual-plot');
  const handle = main.locator('[data-window="0"][data-side="0"]');
  await handle.waitFor(); await main.press('Enter');
  const [left,right] = await displayGuidePositions(main);
  const x = Number(await handle.getAttribute('x'))+4;
  const start = await svgPoint(main, x, 120);
  const inside = await svgPoint(main, x+(right-left)/20, 120);
  const outside = await svgPoint(residual, 480, 80);
  await page.mouse.move(start.x,start.y); await page.mouse.down(); await page.mouse.move(inside.x,inside.y);
  const lastInside = Number(await handle.getAttribute('aria-valuenow'));
  assert.ok(Math.abs(lastInside + 50) < 0.1);
  await page.mouse.move(outside.x,outside.y);
  assert.equal(Number(await handle.getAttribute('aria-valuenow')), lastInside, 'Moving over residual must not edit the fit');
  await page.mouse.up();
  await page.waitForFunction(value => APP_STATE.nodes[1].params_values.primary_windows[0][0] === value, lastInside);
  assert.equal(requests.filter(([m,url]) => m === 'PATCH' && url.endsWith('/params')).length, 1);
});

test('residual pixels stay independent of the fit layer after an extreme model redraw', async t => {
  const {page} = await openFixture(t, undefined, linkedSpectrum);
  const main = page.locator('.local-spectrum-plot'), residual = page.locator('.local-residual-plot');
  await residual.locator('[data-curve="残差"]').waitFor({state:'attached'});
  await page.route('**/api/nodes/align/spectrum', async route => {
    const x = [-100,-75,-50,-25,0,25,50,75,100], fit = x.map((_,i) => i%2 ? 1e12 : -1e12);
    await route.fulfill({json:{x, indices:{}, axes:[], energy_unit:'meV', warnings:['Extreme model fixture'],
      curves:{'原始谱':x.map(Math.abs), '拟合谱':fit, '残差':fit.map((v,i) => Math.abs(x[i])-v)}}});
  });
  await page.evaluate(() => document.querySelector('.spectrum-view').previewWindows([[-50,-20],[20,50]]));
  await page.waitForFunction(() => document.querySelector('.spectrum-status').textContent.includes('Extreme model fixture'));
  for (const zoomed of [false,true]) {
    if (zoomed) await main.press('Enter');
    const before = await residual.screenshot();
    // Compare actual browser pixels, not path attributes or bounding boxes. Hiding all
    // fit ink leaves layout, the residual, and any overflow from other elements unchanged.
    await main.evaluate(svg => { svg.style.visibility = 'hidden'; });
    const withoutFit = await residual.screenshot();
    await main.evaluate(svg => { svg.style.visibility = ''; });
    assert.ok(before.equals(withoutFit), `Fit ink painted into residual (zoom=${zoomed})`);
  }
  const verticalLines = await residual.locator('path').evaluateAll(paths => paths.filter(path => {
    const bounds = path.getBBox(), frame = path.ownerSVGElement.querySelector('.plot-frame').getBBox();
    return bounds.width === 0 && bounds.height >= frame.height;
  }).length);
  assert.equal(verticalLines, 0, 'No full-height vertical lines that look like fit boundaries below matching energy ticks');
});

for (const viewport of [{width:1366,height:768}, {width:640,height:720}]) {
  test(`linked enlargement shows live HAADF, EELS and residual together (${viewport.width}px)`, async t => {
    const {page, requests} = await openFixture(t, viewport, linkedSpectrum);
    await page.locator('.haadf-marker').waitFor();
    const image = page.locator('.haadf-point-view svg'), main = page.locator('.local-spectrum-plot');
    const residual = page.locator('.local-residual-plot');
    for (const [source, type] of [[main, 'spectrum'], [image, 'image'], [residual, 'residual']]) {
      await source.dblclick({position:{x:10,y:10}});
      assert.equal(await page.locator('.spectrum-view').getAttribute('data-zoom'), type);
      for (const plot of [image, main, residual]) assert.equal(await plot.isVisible(), true);
      if (type === 'spectrum') await page.screenshot({path:`/tmp/eels-linked-fit-zoom-${viewport.width}.png`});
      const dialog = await page.locator('.spectrum-view').boundingBox();
      const imageBox = await image.boundingBox(), mainBox = await main.boundingBox(), residualBox = await residual.boundingBox();
      for (const bounds of [imageBox, mainBox, residualBox]) {
        assert.ok(bounds.width > 100 && bounds.height > 60, 'Each linked plot remains usable');
        assert.ok(bounds.x >= dialog.x && bounds.x + bounds.width <= dialog.x + dialog.width);
        assert.ok(bounds.y >= dialog.y && bounds.y + bounds.height <= dialog.y + dialog.height);
      }
      assert.ok(imageBox.x + imageBox.width <= mainBox.x, 'HAADF stays beside the corresponding EELS');
      assert.ok(mainBox.y + mainBox.height <= residualBox.y, 'Residual stays below the main spectrum');
      for (const x of [48, 618]) {
        const a = await svgPoint(main, x, 33), b = await svgPoint(residual, x, 33);
        assert.ok(Math.abs(a.x - b.x) < 1, 'Enlarged energy axes stay aligned');
      }
      const previous = await page.locator('[data-curve="原始谱"]').getAttribute('d');
      await image.focus(); await image.press('ArrowRight');
      await page.waitForFunction(before => document.querySelector('[data-curve="原始谱"]').getAttribute('d') !== before, previous);
      assert.equal(await residual.locator('[data-curve="残差"]').count(), 1);
      await page.getByRole('button', {name:'关闭放大（Esc）'}).focus();
      await page.keyboard.press('Escape');
      assert.equal(await source.evaluate(svg => svg === document.activeElement), true);
    }
    // Enter uses the same linked enlargement, including when entered from residual.
    await residual.focus(); await residual.press('Enter');
    assert.equal(await image.isVisible(), true);
    assert.equal(await main.isVisible(), true);
    await page.keyboard.press('Escape');
    assert.equal(requests.filter(([method]) => method === 'PATCH').length, 0);
  });
}

test('a paused ExpPoly4 fit keeps the residual pane through missing, valid and all-null responses', async t => {
  const {page} = await openFixture(t, undefined, state => {
    linkedSpectrum(state);
    Object.assign(state.nodes[1], {block_id:'zlp_exppoly4', unavailable:true, status:'needs_review'});
  }, 'root');
  const raw = [2,10,4], result = {indices:{y:17,x:92}, axes:[], x:[-100,0,100], energy_unit:'meV',
    haadf:{data_url:figure('guide').data_url,width:100,height:40,x_axis:'x',y_axis:'y'}};
  const samples = [
    {warnings:['拟合暂停 / 未配置，仅显示原谱'],curves:{'原始谱':raw}},
    {warnings:['有效拟合测试'],curves:{'原始谱':raw,'拟合谱':[1,8,6],'残差':[1,2,-2]}},
    {warnings:['局部缺测'],curves:{'原始谱':raw,'拟合谱':[null,null,null],'残差':[null,null,null]}},
  ];
  let sample = 0;
  await page.route('**/api/nodes/align/spectrum', route => route.fulfill({json:{...result,...samples[sample]}}));
  await page.locator('.workflow-node[data-node-id="align"]').click();
  const main = page.locator('.local-spectrum-plot'), lower = page.locator('.local-residual-plot');
  const waitForSample = () => page.locator('.spectrum-status').filter({hasText:samples[sample].warnings[0]}).waitFor();
  await waitForSample();
  for (const zoom of [false,true]) {
    if (zoom) await lower.press('Enter');
    assert.equal(await lower.isVisible(), true, 'Missing fit result must not collapse the residual pane');
    const heights = async () => [(await main.boundingBox()).height,(await lower.boundingBox()).height];
    const initial = await heights();
    assert.ok(initial.every(h=>h>0));
    for (sample of [1,2,0]) {
      await page.evaluate(()=>document.querySelector('.spectrum-view').refresh()); await waitForSample();
      assert.deepEqual(await heights(), initial, 'Changing fit availability must not resize either plot');
      assert.equal(await main.locator('[data-curve="原始谱"]').count(),1);
      assert.equal(await lower.locator('[data-curve="残差"]').count(),sample===1?1:0);
      assert.equal(await lower.locator('.residual-notice').isVisible(),sample!==1);
      assert.equal(await main.locator('.fit-window-boundary').count(),4);
      assert.equal(await lower.locator('.fit-window-boundary').count(),0);
    }
  }
  await page.keyboard.press('Escape');
});

test('non-fit enlargement without HAADF or residual keeps a single full-width live spectrum', async t => {
  const {page, requests} = await openFixture(t, undefined, state => {
    Object.assign(state.nodes[1], {block_id:'zlp_energy_align',spectrum_preview:true});
  });
  await page.locator('[data-curve="原始谱"]').waitFor();
  await page.route('**/api/nodes/align/spectrum', route => route.fulfill({json:{
    indices:{}, axes:[], x:[-1,0,1], energy_unit:'meV', curves:{'原始谱':[1,2,1]}, warnings:['Single spectrum fixture'],
  }}));
  await page.evaluate(() => document.querySelector('.spectrum-view').refresh());
  await page.waitForFunction(() => document.querySelector('.spectrum-status').textContent.includes('Single spectrum fixture'));
  const main = page.locator('.local-spectrum-plot');
  await main.focus(); await main.press('Enter');
  assert.equal(await page.locator('.haadf-point-view').isVisible(), false);
  assert.equal(await page.locator('.local-residual-plot').isVisible(), false);
  assert.equal(await page.locator('[data-curve="残差"]').count(), 0);
  const bounds = await main.boundingBox(), plots = await page.locator('.linked-spectrum-plots').boundingBox();
  assert.ok(Math.abs(bounds.width - plots.width) < 1, 'No empty HAADF column is reserved');
  await page.keyboard.press('Escape');
  assert.equal(await main.evaluate(svg => svg === document.activeElement), true);
  assert.equal(requests.filter(([method]) => method === 'PATCH').length, 0);
});

test('HAADF marker selects a local spectrum while point requests never mutate scientific parameters', async t => {
  const {page,requests} = await openFixture(t, undefined, linkedSpectrum);
  await page.locator('.haadf-marker').waitFor();
  const image = page.getByRole('img', {name:'HAADF 局部谱位置图'});
  const from = await svgPoint(image,24.5,18.5), to = await svgPoint(image,8.5,5.5);
  const before = await page.locator('[data-curve="原始谱"]').getAttribute('d');
  await page.mouse.move(from.x,from.y); await page.mouse.down();
  await page.mouse.move(to.x,to.y,{steps:8}); await page.mouse.up();
  await waitForPreviewPoint(page, 5, 8);
  assert.match(await page.locator('.haadf-marker').getAttribute('transform'), /8.5,5.5/);
  assert.notEqual(await page.locator('[data-curve="原始谱"]').getAttribute('d'),before);
  const lowerLeft = await svgPoint(image,.5,35.5);
  await page.mouse.click(lowerLeft.x,lowerLeft.y);
  await waitForPreviewPoint(page, 35, 0);
  assert.equal(await page.locator('.haadf-marker').getAttribute('transform'),'translate(0.5,35.5)');
  assert.equal(requests.filter(([m,url]) => m==='PATCH' && url.endsWith('/params')).length,0);
  assert.equal(await page.locator('[data-curve]').count(),3);
  assert.equal(await page.locator('.haadf-point-view').isVisible(),true);
  await page.screenshot({path:'/tmp/eels-linked-haadf-spectrum.png'});
});

for (const zoomed of [false, true]) {
  test(`HAADF dragging refreshes background spectra before movement stops (zoomed=${zoomed})`, async t => {
    const {page, requests} = await openFixture(t, undefined, linkedSpectrum);
    await page.locator('.haadf-marker').waitFor();
    const image = page.getByRole('img', {name:'HAADF 局部谱位置图'});
    if (zoomed) { await image.focus(); await page.keyboard.press('Enter'); }
    const from = await svgPoint(image, 24.5, 18.5), to = await svgPoint(image, 8.5, 5.5);
    await page.evaluate(() => {
      window.pointPreviewUpdates = [];
      const spectrum = document.querySelector('.local-spectrum-plot');
      let previous = spectrum.querySelector('[data-curve="原始谱"]').getAttribute('d');
      new MutationObserver(() => {
        const current = spectrum.querySelector('[data-curve="原始谱"]').getAttribute('d');
        if (current !== previous) window.pointPreviewUpdates.push({
          marker:document.querySelector('.haadf-marker').getAttribute('transform'),
          curves:[...spectrum.closest('.spectrum-panel').querySelectorAll('[data-curve]')].map(n => n.dataset.curve),
        });
        previous = current;
      }).observe(spectrum, {childList:true});
    });
    await page.mouse.move(from.x, from.y); await page.mouse.down();
    await page.mouse.move(to.x, to.y, {steps:80});
    const intermediate = await page.evaluate(() => pointPreviewUpdates.filter(update =>
      update.marker !== 'translate(8.5,5.5)'));
    assert.ok(intermediate.length >= 2, 'EELS must refresh repeatedly during continuous pointer movement');
    assert.ok(intermediate.every(update => update.curves.join(',') === '原始谱,拟合谱,残差'));
    await page.mouse.up();
    await waitForPreviewPoint(page, 5, 8);
    assert.match(await page.locator('.haadf-marker').getAttribute('transform'), /8.5,5.5/);
    assert.deepEqual(await page.evaluate(() => APP_STATE.nodes[1].params_values.primary_windows), [[-60,-20],[20,60]]);
    assert.equal(requests.filter(([method]) => method === 'PATCH').length, 0);
  });
}

test('slow HAADF previews stay single-flight and retain only the latest pending position', {timeout:10000}, async t => {
  const {page, requests} = await openFixture(t, undefined, linkedSpectrum);
  await page.locator('.haadf-marker').waitFor();
  const held = [], arrivals = [];
  await page.route('**/api/nodes/align/spectrum', route => { held.push(route); arrivals.shift()?.(route); });
  const nextRoute = () => new Promise(resolve => arrivals.push(resolve));
  const image = page.getByRole('img', {name:'HAADF 局部谱位置图'});
  const move = async (x, y) => { const p = await svgPoint(image, x + .5, y + .5); await page.mouse.move(p.x, p.y); };
  const firstArrival = nextRoute();
  await move(10, 10); await page.mouse.down();
  const first = await firstArrival;
  await move(15, 12); await page.waitForTimeout(110);
  await move(30, 22); await page.waitForTimeout(110);
  assert.equal(held.length, 1, 'Pointer moves must not abort or overlap a slow preview');
  assert.deepEqual(await page.locator('.spectrum-view').evaluate(v => v.exportIndices()), {y:18,x:24},
    'The displayed curve still belongs to the last response, not the moving cursor');
  const secondArrival = nextRoute();
  await first.fallback();
  await waitForPreviewPoint(page, 10, 10);
  assert.match(await page.locator('.haadf-marker').getAttribute('transform'), /30.5,22.5/);
  assert.equal(await page.getByLabel('局部谱 x 索引').inputValue(), '30');
  const second = await secondArrival;
  assert.deepEqual(second.request().postDataJSON(), {y:22, x:30});
  await move(35, 26);
  const thirdArrival = nextRoute();
  await second.fallback();
  const third = await thirdArrival;
  assert.deepEqual(third.request().postDataJSON(), {y:26, x:35});
  await third.fallback();
  await waitForPreviewPoint(page, 26, 35);
  assert.match(await page.locator('.haadf-marker').getAttribute('transform'), /35.5,26.5/);
  await page.unroute('**/api/nodes/align/spectrum');
  await page.mouse.up();
  assert.equal(requests.filter(([method]) => method === 'PATCH').length, 0);
});

for (const scale of ['linear', 'asinh', 'log']) {
  test(`fit overlay keeps the zero-loss spectrum scale and clips out-of-range curves (${scale})`, async t => {
    // Exercise the viewer alone; unrelated workbench controls must not gate this regression.
    const context = await browser.newContext();
    t.after(() => context.close());
    const page = await context.newPage(), errors = [], requests = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => { if (request.url().includes('/api/')) requests.push(request.method()); });
    t.after(() => assert.deepEqual(errors, []));
    await page.route('**/spectrum-fixture', route => route.fulfill({contentType:'text/html',
      body:'<!doctype html><meta charset="utf-8"><script src="/static/js/plot-viewport.js"></script><script src="/static/js/fit-windows.js"></script><script src="/static/js/spectrum-view.js"></script>'}));
    const x = Array.from({length:9}, (_, i) => i - 4);
    const raw = [null, 0, -10, 20, 1000, 20, -10, 0, null];
    let fit = raw.map(v => v === null ? null : v * .8);
    await page.route('**/api/nodes/fit/spectrum', route => route.fulfill({json:{
      x, energy_unit:'meV', indices:{}, axes:[], warnings:['Synthetic clipping regression'],
      display:{scale}, curves:{'原始谱':raw, '拟合谱':fit,
        '残差':raw.map((v, i) => v === null ? null : v - fit[i])},
    }}));
    await page.goto(origin + '/spectrum-fixture');
    await page.evaluate(() => document.body.appendChild(SpectrumView.create({node_id:'fit'}, () => {
      throw new Error('Display-only previews must not commit parameters');
    })));
    await page.waitForFunction(() => document.querySelector('.spectrum-status').textContent.includes('Synthetic clipping'));
    const original = page.locator('[data-curve="原始谱"]');
    const originalPath = await original.getAttribute('d');
    const rawTicks = () => page.locator('.local-spectrum-plot .plot-y-tick').allTextContents();
    const originalTicks = await rawTicks();
    const oldFit = await page.locator('[data-curve="拟合谱"]').getAttribute('d');

    fit = raw.map((v, i) => v === null ? null : (i % 2 ? 1 : -1) * 1e9);
    await page.evaluate(() => document.querySelector('.spectrum-view').previewWindows([[-3,-2],[2,3]]));
    await page.waitForFunction(previous => document.querySelector('[data-curve="拟合谱"]').getAttribute('d') !== previous, oldFit);
    assert.equal(await original.getAttribute('d'), originalPath, 'The model must not rescale the measured ZLP');
    assert.deepEqual(await rawTicks(), originalTicks);

    for (const [name, top, height] of [['原始谱',33,257], ['拟合谱',33,257], ['残差',33,257]]) {
      const clip = await page.locator(`[data-curve="${name}"]`).evaluate(path => {
        const match = /^url\(#(.+)\)$/.exec(path.getAttribute('clip-path') || '');
        const rect = match && document.getElementById(match[1])?.querySelector('rect');
        return rect ? ['x','y','width','height'].map(key => Number(rect.getAttribute(key))) : null;
      });
      assert.deepEqual(clip, [48,top,570,height], `${name} must stay inside its own axes`);
    }
    const modelTop = await page.locator('[data-curve="拟合谱"]').evaluate(path => path.getBBox().y);
    assert.ok(modelTop < 33, 'Out-of-range model coordinates remain intact, only rendering is clipped');
    assert.ok(await page.locator('[data-curve="残差"]').getAttribute('d'), 'Signed residuals remain visible separately');
    assert.equal(requests.filter(method => method === 'PATCH').length, 0);

    await page.evaluate(() => document.querySelector('.spectrum-view').clearPreviewWindows());
    await page.waitForFunction(() => !document.querySelector('.plot-title').textContent.includes('预拟合'));
    assert.equal(await original.getAttribute('d'), originalPath, 'Formal refresh must use the same ZLP-based scale');
  });
}

test('q-axis import shows one calibrated E-q map linked to HAADF, never q-indexed curves', async t => {
  const {page, requests} = await openFixture(t, undefined, state => {
    Object.assign(state.nodes[0], {spectrum_preview:true, axes:['y','x','q','E'], shape:[36,48,7,201]});
  }, 'root');
  const map = page.getByRole('img', {name:'局部 E–q 强度图'});
  await map.locator('.eq-map-raster').waitFor();
  assert.equal(await page.locator('.local-eq-map').count(), 1);
  assert.equal(await page.locator('.spectrum-view .axis-controls:visible').count(), 0);
  assert.equal(await page.locator('[data-curve], .fit-window-band').count(), 0);
  assert.equal(await page.locator('.spectrum-position-controls input[data-axis="q"]').count(), 0);
  assert.equal(await page.locator('.spectrum-position-controls input').count(), 2);
  assert.match(await map.locator('.plot-x-label').textContent(), /meV/);
  assert.match(await map.locator('.plot-y-label').textContent(), /q.*1\/Å/);
  await assertScientificYTicksClear(map);
  assert.equal(await map.locator('.eq-map-colorbar').count(), 1);
  const before = await map.locator('.eq-map-raster').getAttribute('href');
  const image = page.getByRole('img', {name:'HAADF 局部谱位置图'});
  const at = await svgPoint(image, 8.5, 5.5);
  await page.mouse.click(at.x, at.y);
  await waitForPreviewPoint(page, 5, 8);
  assert.notEqual(await map.locator('.eq-map-raster').getAttribute('href'), before);
  assert.equal(requests.filter(([m]) => m === 'PATCH').length, 0);
  await map.focus(); await map.press('Enter');
  assert.equal(await image.isVisible(), true);
  assert.equal(await map.isVisible(), true);
  assert.equal(await page.locator('.local-residual-plot').isVisible(), false);
  await page.keyboard.press('Escape');
  await page.screenshot({path:'/tmp/eels-import-eq-map.png'});
});

test('q-E-only import displays its map without HAADF or redundant index controls', async t => {
  const {page} = await openFixture(t, undefined, state => {
    Object.assign(state.nodes[0], {spectrum_preview:true, axes:['q','E'], shape:[1,1]});
  }, 'root');
  await page.locator('.eq-map-raster').waitFor();
  assert.equal(await page.locator('.haadf-point-view').isVisible(), false);
  assert.equal(await page.locator('.linked-spectrum-plots.without-haadf').count(), 1);
  assert.equal(await page.locator('.spectrum-position-controls input, [data-curve]').count(), 0);
  assert.equal(await page.locator('.plot-x-tick').count(), 1);
  assert.equal(await page.locator('.plot-y-tick').count(), 1);
});

test('fit-window boundaries stay thin when zoomed and focused while drag targets remain wide', async t => {
  const {page,requests} = await openFixture(t, undefined, linkedSpectrum);
  await page.locator('.fit-window-boundary').first().waitFor({state:'attached'});
  const svg = page.locator('.local-spectrum-plot');
  const handle = page.locator('.fit-window-handle').first();
  for (const zoomed of [false, true]) {
    if (zoomed) { await svg.focus(); await page.keyboard.press('Enter'); }
    const boundaries = await page.locator('.fit-window-boundary').evaluateAll(lines => lines.map(line => {
      const hit = line.previousElementSibling, style = getComputedStyle(line);
      return {width:style.strokeWidth, effect:style.vectorEffect, events:style.pointerEvents,
        x:Number(line.getAttribute('x1')), endX:Number(line.getAttribute('x2')),
        hitX:Number(hit.getAttribute('x')), hitWidth:Number(hit.getAttribute('width')),
        hitFill:getComputedStyle(hit).fill};
    }));
    assert.equal(boundaries.length, 4);
    for (const boundary of boundaries) {
      assert.equal(boundary.width, '1px');
      assert.equal(boundary.effect, 'non-scaling-stroke');
      assert.equal(boundary.events, 'none');
      assert.equal(boundary.endX, boundary.x);
      assert.equal(boundary.hitFill, 'rgba(0, 0, 0, 0)');
      assert.equal(boundary.hitWidth, 8);
      assert.equal(boundary.x, boundary.hitX + boundary.hitWidth / 2);
    }
    await handle.focus();
    assert.deepEqual(await handle.evaluate(hit => [getComputedStyle(hit).stroke,
      getComputedStyle(hit.nextElementSibling).stroke, getComputedStyle(hit.nextElementSibling).strokeWidth]),
      ['none', 'rgb(15, 23, 42)', '1px']);
  }
  assert.deepEqual(await page.evaluate(() => APP_STATE.nodes[1].params_values.primary_windows), [[-60,-20],[20,60]]);
  assert.equal(requests.filter(([method]) => method === 'PATCH').length, 0);
});

test('absolute windows translate, resize, and keep numeric focus through Enter and repeated arrow updates', async t => {
  const {page} = await openFixture(t, undefined, linkedSpectrum);
  await page.locator('.haadf-marker').waitFor();
  const input = page.getByLabel('主拟合窗 (meV) 第1段起点');
  const handle = await input.elementHandle();
  await input.fill('-65'); await input.press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.primary_windows[0][0]===-65);
  await input.press('ArrowUp'); await input.press('ArrowUp'); await input.press('ArrowUp');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.primary_windows[0][0]===-62 && !APP_STATE.nodes[1].pending);
  assert.equal(await page.evaluate(el=>el.isConnected && document.activeElement===el,handle),true);
  await page.locator('.fit-window-band').first().waitFor();
  const svg=page.getByRole('img',{name:'局部 EELS、拟合谱及绝对能量拟合窗'});
  const at = e=>48+(e+100)/200*570;
  const from=await svgPoint(svg,at(-40),190),to=await svgPoint(svg,at(-30),190);
  await page.mouse.move(from.x,from.y); await page.mouse.down(); await page.mouse.move(to.x,to.y,{steps:10}); await page.mouse.up();
  await page.waitForFunction(() => Math.abs(APP_STATE.nodes[1].params_values.primary_windows[0][0]+52)<.1 && !APP_STATE.nodes[1].pending);
  await page.locator('.fit-window-band').first().waitFor();
  let values=await page.evaluate(()=>APP_STATE.nodes[1].params_values.primary_windows[0]);
  assert.ok(Math.abs(values[1]+10)<.1);
  assert.ok(Math.abs(Number(await input.inputValue())+52)<.1);
  // Resize from the invisible hit area, not directly on the one-pixel boundary.
  const start=await svgPoint(svg,at(values[1])+3,120),end=await svgPoint(svg,at(0)+3,120);
  await page.mouse.move(start.x,start.y);await page.mouse.down();await page.mouse.move(end.x,end.y,{steps:6});await page.mouse.up();
  await page.waitForFunction(() => Math.abs(APP_STATE.nodes[1].params_values.primary_windows[0][1])<.1 && !APP_STATE.nodes[1].pending);
  await page.locator('.fit-window-band').last().waitFor();
  assert.equal(await page.locator('[data-curve]').count(),3);
  assert.equal(await page.locator('.fit-window-band').count(),2);
});

test('unified ZLP protection brush adds one physical interval without changing automatic fit windows', async t => {
  const {page,requests} = await openFixture(t,undefined,state=>{
    linkedSpectrum(state);
    const n = state.nodes[1];
    n.block_id = 'zlp_fit';
    n.params_values.window_mode = 'auto';
    n.params_values.primary_windows = '';
    n.window_editor.protected = [[32,40]];
    n.window_editor.quiet = [[55,60]];
    n.window_editor.upper = [[33,39]];
    n.params_schema.push({name:'protect_windows',label:'信号保护区 (meV)',section:'能量区间',kind:'windows',default:''});
  });
  const svg=page.locator('.local-spectrum-plot');
  await svg.locator('[data-region="protect_windows"]').waitFor();
  assert.equal(await svg.locator('[data-region="quiet_windows"]').count(),1);
  assert.equal(await svg.locator('[data-region="upper_windows"]').count(),1);
  assert.equal(await page.locator('.local-residual-plot [data-region]').count(),0);
  const select=page.getByRole('button',{name:'框选信号保护区 (meV)'});
  await select.click();
  await page.keyboard.press('Escape');
  assert.equal(await select.getAttribute('aria-pressed'),'false');
  await select.click();
  const a=await svgPoint(svg,48+.7*570,180), b=await svgPoint(svg,48+.6*570,180);
  const pending=page.waitForRequest(r=>r.method()==='PATCH',{timeout:3000});
  await page.mouse.move(a.x,a.y); await page.mouse.down(); await page.mouse.move(b.x,b.y,{steps:4});
  assert.equal(requests.filter(([m])=>m==='PATCH').length,0);
  await page.mouse.up();
  const patch=(await pending).postDataJSON().params;
  assert.deepEqual(Object.keys(patch),['protect_windows']);
  const [[lo,hi]]=patch.protect_windows;
  assert.ok(Math.abs(lo-20)<1 && Math.abs(hi-40)<1);
});

test('window dragging requests local prefits; release stages the full fit once', async t => {
  const {page,requests}=await openFixture(t,undefined,linkedSpectrum);
  const previews=[];page.on('request',req=>{if(req.url().endsWith('/spectrum'))previews.push(req.postDataJSON());});
  await page.locator('[data-curve="原始谱"]').waitFor();
  const svg=page.locator('.local-spectrum-plot'),at=e=>48+(e+100)/200*570;
  const from=await svgPoint(svg,at(-40),190),to=await svgPoint(svg,at(-30),190);
  await page.mouse.move(from.x,from.y);await page.mouse.down();await page.mouse.move(to.x,to.y,{steps:8});
  await page.waitForTimeout(2200);
  assert.equal(requests.filter(([m])=>m==='PATCH').length,0);
  assert.ok(previews.some(body=>Array.isArray(body.primary_windows)));
  assert.ok(!requests.some(([,url])=>url.endsWith('/execute')));
  assert.equal(await page.evaluate(()=>APP_STATE.nodes[1].params_values.primary_windows[0][0]),-60);
  const patch = page.waitForRequest(req => req.method() === 'PATCH', {timeout:1200});
  await page.mouse.up(); await patch;
  await page.waitForFunction(()=>Math.abs(APP_STATE.nodes[1].params_values.primary_windows[0][0]+50)<.1);
  assert.equal(requests.filter(([m])=>m==='PATCH').length,1);
});

test('a new automatic fit shows the input trace before candidate discovery and never starts a fit just by opening', async t => {
  const {page,requests} = await openFixture(t,undefined,state => {
    linkedSpectrum(state);
    const n = state.nodes[1];
    Object.assign(n,{pending:true, fit_input_only:true, fit_waiting:true, window_editor:null, linked_figures:[]});
    Object.assign(n.params_values,{window_mode:'auto',primary_windows:''});
  },'root');
  const candidates = Promise.withResolvers();
  const request = page.waitForRequest(r=>r.url().endsWith('/fit-windows'));
  await page.route('**/align/fit-windows', async route => { await candidates.promise; await route.fulfill({json:{primary:[[-60,-20],[20,60]]}}); });
  try {
    await page.locator('.workflow-node[data-node-id="align"]').click();
    await request;
    await page.locator('[data-curve="原始谱"]').waitFor();
    assert.equal(await page.locator('[data-curve="残差"], .fit-window-band').count(),0);
    assert.equal(await page.getByRole('button',{name:'使用当前参数开始拟合'}).isEnabled(),true);
    assert.ok(!requests.some(([,u])=>/\/(fit-jobs|execute)$/.test(u)));
  } finally { candidates.resolve(); }
  await page.locator('.fit-window-band').first().waitFor();
  assert.equal(await page.getByLabel('主拟合窗 (meV) 第1段起点').inputValue(),'-60');
  assert.ok(!requests.some(([m,u])=>m==='PATCH' || /\/(fit-jobs|execute)$/.test(u)));
  await dragFitWindow(page);
  await page.waitForFunction(()=>!APP_STATE.nodes[1].fit_input_only && APP_STATE.nodes[1].params_values.window_mode==='manual');
  assert.equal(requests.filter(([,u])=>u.endsWith('/execute')).length,1);
  await page.getByRole('button',{name:'使用当前参数开始拟合'}).waitFor({state:'detached'});
});

test('a fit waits for explicitly executed upstream instead of replaying it', async t => {
  const {page,requests} = await openFixture(t, undefined, state => {
    linkedSpectrum(state);
    Object.assign(state.nodes[1], {pending:true, live_fit_blocker:'上游待执行：导入', status_reason:'上游待执行：导入'});
  });
  assert.equal(await page.locator('.btn-execute').count(), 0);
  assert.match(await page.locator('.status-strip').textContent(), /上游待执行/);
  await page.evaluate(async () => { await Live.schedule(); await Live.drained(); });
  assert.ok(!requests.some(([,url]) => url.endsWith('/fit-jobs') || url.endsWith('/execute')));
  await page.locator('.workflow-node[data-node-id="root"]').click();
  assert.equal(await page.locator('.btn-execute').isEnabled(), true);
});

for (const withOverview of [false,true]) {
  test(`fit window release keeps fit and residual visible during staging and publication (overview=${withOverview})`, {timeout:10000}, async t => {
    const {page,requests} = await openFixture(t,undefined,state => {
      linkedSpectrum(state);
      Object.assign(state.nodes[1],{block_id:'zlp_toolbox_pearson',geometry_editor:withOverview});
    },'root');
    const allowDraft = Promise.withResolvers(), allowPublished = Promise.withResolvers();
    const awaitingPublished = Promise.withResolvers();
    const x = Array.from({length:201},(_,i)=>i-100), raw = x.map(v=>100+Math.abs(v));
    let reads = 0;
    await page.route('**/align/spectrum',async route => {
      const body = route.request().postDataJSON(), draft = Object.hasOwn(body,'primary_windows');
      const first = ++reads === 1;
      if (draft) await allowDraft.promise;
      else if (!first) { awaitingPublished.resolve(); await allowPublished.promise; }
      const curves = {'原始谱':raw};
      // Leave a genuine no-result response in one case to check that the old
      // curves are not mistaken for new science once the server has answered.
      if (first || draft || withOverview) {
        curves['拟合谱'] = raw.map(v=>v+(first ? 1 : 2)); curves['残差'] = x.map(()=>first ? -1 : -2);
      }
      await route.fulfill({json:{x, indices:{}, axes:[], energy_unit:'meV', preview_only:draft,
        warnings:first || draft ? [] : ['新版正式曲线'], curves}}).catch(() => {}); // obsolete drafts can be aborted
    });
    const finishFit = await holdAlignExecution(t,page);
    try {
      await page.locator('.workflow-node[data-node-id="align"]').click();
      const main = page.locator('.local-spectrum-plot'), fit = main.locator('[data-curve="拟合谱"]');
      const residual = page.locator('.local-residual-plot [data-curve="残差"]');
      await residual.waitFor({state:'attached'});
      if (withOverview) await main.press('Enter');
      const oldFit = await fit.getAttribute('d'), oldResidual = await residual.getAttribute('d');
      const executing = page.waitForRequest(r=>r.url().endsWith('/align/execute'));
      await dragFitWindow(page);
      await executing;
      assert.equal(await fit.count(),1,'Staging must not clear the main fit');
      assert.equal(await residual.count(),1,'Staging must not clear the residual');
      finishFit();
      await awaitingPublished.promise;
      assert.equal(await fit.count(),1,'Fetching the published trace must not clear the main fit');
      assert.equal(await residual.count(),1,'Fetching the published trace must not clear the residual');
      assert.equal(await fit.getAttribute('d'),oldFit);
      assert.equal(await residual.getAttribute('d'),oldResidual);
      assert.equal(await page.locator('.spectrum-view[data-zoom]').count(),Number(withOverview));
      allowPublished.resolve();
      await page.getByText('新版正式曲线',{exact:true}).waitFor();
      if (withOverview) assert.notEqual(await fit.getAttribute('d'),oldFit);
      else assert.equal(await page.locator('[data-curve="拟合谱"],[data-curve="残差"]').count(),0,'Real missing results stay missing');
      assert.equal(requests.filter(([m])=>m==='PATCH').length,1);
      assert.equal(requests.filter(([,u])=>u.endsWith('/align/execute')).length,1);
    } finally { finishFit(); allowPublished.resolve(); allowDraft.resolve(); }
  });
}

test('a released fit window schedules exactly one full fit without a click', async t => {
  const {page,requests} = await openFixture(t, undefined, linkedSpectrum);
  await dragFitWindow(page);
  await page.waitForFunction(() => APP_STATE.nodes[1].metrics['更新版本'] === 1);
  assert.equal(requests.filter(([,url]) => url.endsWith('/execute')).length, 1);
});

test('HAADF gives the local preview priority without replacing the fit worker', {timeout:10000}, async t => {
  const {page} = await openFixture(t, undefined, linkedSpectrum);
  const actions = [], started = Promise.withResolvers(), done = Promise.withResolvers();
  let runs = 0;
  await page.route('**/align/fit-jobs/*', async route => {
    actions.push(route.request().postDataJSON().action);
    await route.fulfill({json:{ok:true}});
  });
  await page.route('**/align/execute', async route => {
    runs++; started.resolve(); await done.promise; await route.fallback();
  });
  await page.evaluate(() => patchNodeParam('align', {primary_windows:[[-62,-20],[20,60]]}));
  try {
    await started.promise;
    const p = await svgPoint(page.getByRole('img', {name:'HAADF 局部谱位置图'}), 4.5, 6.5);
    await page.mouse.move(p.x,p.y); await page.mouse.down();
    await waitForPreviewPoint(page,6,4);
    assert.deepEqual(actions, ['pause']);
    await Promise.all([page.waitForResponse(r => r.url().includes('/fit-jobs/') && r.request().postDataJSON().action === 'resume'), page.mouse.up()]);
    assert.deepEqual(actions, ['pause','resume']);
  } finally { done.resolve(); }
  await page.waitForFunction(() => !APP_STATE.nodes[1].pending);
  assert.equal(runs,1);
});

test('a new edit cancels an in-flight fit before its replacement; stale reply is ignored', {timeout:10000}, async t => {
  const {page} = await openFixture(t, undefined, linkedSpectrum);
  const started = Promise.withResolvers(), cancelled = Promise.withResolvers(), finish = Promise.withResolvers();
  let runs = 0;
  await page.route('**/align/fit-jobs/*', async route => {
    if (route.request().postDataJSON().action === 'cancel') cancelled.resolve();
    await route.fulfill({json:{ok:true}});
  });
  await page.route('**/align/execute', async route => {
    if (++runs !== 1) return route.fallback();
    started.resolve(); await finish.promise;
    const stale = fixture(); stale.nodes = stale.nodes.slice(0,1);
    await route.fulfill({json:{state:stale}});
  });
  await page.evaluate(() => patchNodeParam('align',{max_shift:11}));
  try {
    await started.promise;
    await page.evaluate(() => patchNodeParam('align',{max_shift:12}));
    await cancelled.promise;
    await page.evaluate(() => patchNodeParam('align',{max_shift:13}));
    assert.equal(runs,1);
  } finally { finish.resolve(); }
  await page.waitForFunction(() => APP_STATE.nodes[1]?.metrics['更新版本'] === 1);
  assert.equal(await page.evaluate(() => APP_STATE.nodes[1].params_values.max_shift),13);
  assert.equal(runs,2);
});

async function dragFitWindow(page, fromEnergy = -40, toEnergy = -30) {
  await page.locator('[data-curve="原始谱"]').waitFor();
  const svg = page.locator('.local-spectrum-plot');
  const guides = await displayGuidePositions(svg);
  const [left,right] = guides.length === 2 ? guides : [48,618];
  const at = e => left + (e + 100) / 200 * (right-left);
  const from = await svgPoint(svg, at(fromEnergy), 190), to = await svgPoint(svg, at(toEnergy), 190);
  await page.mouse.move(from.x, from.y); await page.mouse.down();
  await page.mouse.move(to.x, to.y, {steps: 8}); await page.mouse.up();
}
async function assertFitDraft(page, start) {
  assert.ok(Math.abs(Number(await page.locator('[data-window="0"][data-side="0"]').getAttribute('aria-valuenow')) - start) < .1);
  assert.ok(Math.abs(Number(await page.getByLabel('主拟合窗 (meV) 第1段起点').inputValue()) - start) < .1);
  await page.waitForFunction(() => document.querySelector('.local-spectrum-plot .plot-title')?.textContent.includes('预拟合'));
}

test('switching blocks during a slow parameter write keeps the new selection and staged windows', async t => {
  const {page,requests} = await openFixture(t, undefined, linkedSpectrum);
  let release;
  const gate = new Promise(resolve => {release = resolve;});
  await page.route('**/align/params', async route => {await gate; await route.fallback();});
  await dragFitWindow(page);
  await page.locator('.workflow-node[data-node-id="integrate"]').click();
  release();
  await page.waitForFunction(() => APP_STATE.nodes[1].pending);
  assert.equal(await page.locator('.workflow-node.active').getAttribute('data-node-id'),'integrate');
  assert.ok(!requests.some(([,url]) => url.endsWith('/execute') || url.includes('/fit-jobs')));
  await page.locator('.workflow-node[data-node-id="align"]').click();
  await page.waitForFunction(() => !APP_STATE.nodes[1].pending);
  assert.equal(await page.getByLabel('主拟合窗 (meV) 第1段起点').inputValue(), '-50');
});

test('fit handle keyboard changes commit and execute without a pointer release', async t => {
  const {page, requests} = await openFixture(t, undefined, linkedSpectrum);
  await page.locator('[data-curve="原始谱"]').waitFor();
  const handle = page.locator('[data-window="0"][data-side="0"]');
  await handle.focus(); await handle.press('ArrowRight');
  await page.waitForFunction(() => APP_STATE.nodes[1].metrics['更新版本'] === 1);
  assert.equal(requests.filter(([m]) => m === 'PATCH').length, 1);
  assert.equal(await page.evaluate(() => APP_STATE.nodes[1].params_values.primary_windows[0][0]), -59);
});

test('switching nodes preserves committed fit windows without writing twice', async t => {
  const {page,requests}=await openFixture(t,undefined,linkedSpectrum);
  const release = await holdAlignExecution(t, page);
  await page.locator('[data-curve="原始谱"]').waitFor();
  const input=page.getByLabel('主拟合窗 (meV) 第1段起点');await input.fill('-65');await input.press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes[1].pending);
  await page.locator('.workflow-node[data-node-id="integrate"]').click();
  await page.waitForFunction(()=>document.querySelector('.workflow-node[aria-current="step"]').dataset.nodeId==='integrate');
  assert.equal(await page.evaluate(()=>APP_STATE.nodes[1].params_values.primary_windows[0][0]),-65);
  assert.equal(requests.filter(([m])=>m==='PATCH').length,1);
  release();
  await page.evaluate(() => Live.drained());
  assert.equal(requests.filter(([m])=>m==='PATCH').length,1);
});

test('clicking a fit window without dragging creates no draft and keeps the selection mode', async t => {
  const {page, requests} = await openFixture(t, undefined, state => {
    linkedSpectrum(state);
    state.nodes[1].params_values.window_mode = 'split'; state.nodes[1].window_editor.mode = 'split';
  });
  await page.locator('[data-curve="原始谱"]').waitFor();
  const svg = page.locator('.local-spectrum-plot'), at = e => 48 + (e + 100) / 200 * 570;
  const band = await svgPoint(svg, at(-40), 190);
  await page.mouse.move(band.x, band.y); await page.mouse.down(); await page.mouse.up();
  // One screen pixel of jitter while pressing is still a click.
  await page.mouse.down(); await page.mouse.move(band.x + 1, band.y); await page.mouse.up();

  await page.waitForTimeout(2300);
  assert.equal(requests.filter(([m]) => m === 'PATCH').length, 0);
  assert.equal(await page.evaluate(() => APP_STATE.nodes[1].params_values.window_mode), 'split');
  assert.doesNotMatch(await page.locator('.local-spectrum-plot .plot-title').textContent(), /预拟合/);
  // A real drag still edits the window.
  await dragFitWindow(page);
  await page.waitForFunction(() => Math.abs(APP_STATE.nodes[1].params_values.primary_windows[0][0] + 50) < .1);
  assert.equal(await page.evaluate(() => APP_STATE.nodes[1].params_values.window_mode), 'manual');
});

test('choosing default windows discards a queued manual draft instead of being overridden by it', async t => {
  const {page} = await openFixture(t, undefined, state => {
    const n = state.nodes[1];
    n.live_fit = true;
    n.params_schema = [{ name: 'window_mode', label: '选窗方式', kind: 'select', options: ['manual','default','auto'].map(value => ({value,label:value})) },
                       { name: 'primary_windows', label: '主拟合窗 (meV)', kind: 'windows' }];
    n.params_values = { window_mode: 'manual', primary_windows: [[-30,30]], alternate_windows: '' };
  });
  const patches = []; page.on('request', req => { if (req.method() === 'PATCH') patches.push(req.postDataJSON().params); });
  const group = page.getByRole('group', { name: '主拟合窗 (meV)' });
  await group.locator('input').nth(0).fill('-20'); await group.locator('input').nth(0).press('Enter');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.window_mode === 'manual' && APP_STATE.nodes[1].params_values.primary_windows[0][0] === -20);
  await page.getByLabel('选窗方式', { exact: true }).selectOption('default');
  await page.waitForFunction(() => APP_STATE.nodes[1].params_values.window_mode === 'default' && !APP_STATE.nodes[1].pending);
  assert.deepEqual(patches.map(p => p.window_mode), ['manual','default']);
  assert.equal(await page.evaluate(() => APP_STATE.nodes[1].params_values.window_mode), 'default');

});

test('loading another graph does not execute its nodes or replay old parameter writes', async t => {
  const {page} = await openFixture(t, undefined, linkedSpectrum);
  const release = await holdAlignExecution(t, page);
  const writes = [];
  page.on('request', req => {
    const path = new URL(req.url()).pathname;
    if (path.endsWith('/params') || path.endsWith('/execute')) writes.push(path);
  });
  await Promise.all([page.waitForRequest('**/align/execute'), dragFitWindow(page)]);
  await page.evaluate(() => { const next = structuredClone(APP_STATE); next.nodes = next.nodes.slice(0,1); applyState(next); });
  release();
  await page.evaluate(() => Live.drained());
  assert.equal(await page.evaluate(() => APP_STATE.nodes.length), 1);
  assert.deepEqual(writes, ['/api/nodes/align/params', '/api/nodes/align/execute']);
});

test('single-figure export recovers after an earlier reported write failure', async t => {
  const {page} = await openFixture(t);
  await page.route('**/api/nodes/align/params', route => route.fulfill({status:400,json:{detail:'synthetic earlier write failure'}}), {times:1});
  assert.equal(await page.evaluate(() => patchNodeParam('align', {cmap:'magma'}, true)), false);
  let exports = 0;
  await page.route('**/api/nodes/align/figures/row/export?*', route => {
    exports++; return route.fulfill({contentType:'application/zip',body:'Synthetic figure export'});
  });
  const download = page.waitForEvent('download');
  await page.locator('.fig-item[data-slot-id="row"] .figure-data-download').click(); await download;
  assert.equal(exports, 1);
});

test('an incompatible drawer entry can be added and edited but not executed', async t => {
  const {page,requests} = await openFixture(t);
  await page.route('**/api/catalog/align', route => route.fulfill({json:{blocks:[
    {block_id:'frame_stack', title:'叠谱', category:'geometry', compatible:false, compatibility_reason:'需要 t 轴'}]}}));
  await page.route('**/api/nodes', async route => {
    const state = await page.evaluate(() => structuredClone(APP_STATE));
    state.nodes.push({...state.nodes[2], node_id:'bad', block_id:'frame_stack', parent_id:'align',
      execution_blocker:'需要 t 轴', status:'blocked', status_reason:'需要 t 轴', pending:true, figures:[]});
    await route.fulfill({json:{state, added_node_id:'bad'}});
  });
  await page.locator('.btn-snap-plus').click();
  await page.locator('.drawer-item.incompatible .drawer-add').click();
  await page.waitForFunction(() => ACTIVE_NODE_ID === 'bad');
  assert.equal(await page.locator('.btn-execute').isDisabled(), true);
  assert.match(await page.locator('.status-strip').textContent(), /需要 t 轴/);
  assert.ok(!requests.some(([,url]) => url.endsWith('/execute')));
});

test('tree clear is confirmed, preserves upload controls, and does not reset a demo tree', async t => {
  const {page,requests}=await openFixture(t);
  await page.locator('#btn-clear-tree').click();
  assert.equal(await page.locator('#delete-affected li').count(),5);
  await page.locator('#btn-cancel-delete').click();assert.equal(await page.locator('.workflow-node').count(),5);
  await page.locator('#btn-clear-tree').click();await page.locator('#btn-confirm-delete').click();
  await page.waitForFunction(()=>APP_STATE.nodes.length===0);
  assert.equal(await page.locator('#dataset-controls').isVisible(),true);
  assert.equal(await page.locator('#btn-clear-tree').isDisabled(),true);
  assert.equal(await page.locator('#btn-replace-selected').isDisabled(),true);
  assert.equal(await page.locator('#btn-delete-selected').isDisabled(),true);
  assert.equal(requests.filter(([m,url])=>m==='POST'&&url==='/api/workflow/clear').length,1);
  assert.equal(requests.some(([,url])=>url.includes('reset')),false);
});

test('tree delete-selected can remove the primary import with its confirmed dependents', async t => {
  const {page,requests}=await openFixture(t,undefined,()=>{},'root');
  await page.locator('#btn-delete-selected').click();
  assert.equal(await page.locator('#delete-affected li').count(),5);
  await page.locator('#btn-confirm-delete').click();await page.waitForFunction(()=>APP_STATE.nodes.length===0);
  assert.equal(requests.filter(([m,url])=>m==='DELETE'&&url==='/api/nodes/root').length,1);
  assert.equal(await page.locator('#dataset-controls').isVisible(),true);
});

test('workshop keeps edited code when reopened or when a slow generation returns', async t => {
  const {page} = await openFixture(t);
  const pending = [];
  await page.route('**/api/agent/forge-template', route => { pending.push(route); });
  const editor = page.locator('#smith-code-editor'), generate = page.locator('#btn-smith-generate');
  await page.getByRole('button', {name: '工坊'}).click();
  await page.waitForFunction(() => document.getElementById('btn-smith-generate').disabled);
  await pending[0].fulfill({json: {code: 'generated 1'}});
  await page.waitForFunction(() => document.getElementById('smith-code-editor').value === 'generated 1');
  await editor.fill('edited by hand');
  await page.locator('#btn-close-smith').click();
  await page.getByRole('button', {name: '工坊'}).click();
  assert.equal(await editor.inputValue(), 'edited by hand');
  assert.equal(pending.length, 1);
  await generate.click();
  await page.waitForFunction(() => document.getElementById('btn-smith-generate').disabled);
  await editor.fill('edited while generating');
  await pending[1].fulfill({json: {code: 'generated 2'}});
  await page.waitForFunction(() => !document.getElementById('btn-smith-generate').disabled);
  assert.equal(await editor.inputValue(), 'edited while generating');
  await generate.click();
  await page.waitForFunction(() => document.getElementById('btn-smith-generate').disabled);
  await pending[2].fulfill({json: {code: 'generated 3'}});
  await page.waitForFunction(() => document.getElementById('smith-code-editor').value === 'generated 3');
});

test('per-role uploads are explicit, JSON is optional, and applying replaces the selected root', async t => {
  const {page}=await openFixture(t,undefined,state=>{state.nodes[0].dataset={group_key:'demo'};},'root');
  const uploads=[], resolutions=[];let available=[], applied;
  await page.route('**/api/upload-files',async route=>{
    const names=[...route.request().postDataBuffer().toString('utf8').matchAll(/filename="([^"]+)"/g)].map(m=>m[1]);
    uploads.push(names);available=[...new Set([...available,...names])];
    await route.fulfill({json:{available,saved:names}});
  });
  await page.route('**/api/imports/resolve',async route=>{
    const body=route.request().postDataJSON();resolutions.push(body);
    const selected=body.files;
    await route.fulfill({json:{files:selected,available,combination:body.combination,
      complete:!!selected.eels&&!!selected.haadf,missing:[],warnings:['ch/px metadata warning retained']}});
  });
  await page.route('**/api/imports/apply',async route=>{
    applied=route.request().postDataJSON();const state=await page.evaluate(()=>structuredClone(APP_STATE));
    state.nodes[0].dataset={group_key:'new',combination:'paired',files:applied.files};
    await route.fulfill({json:{state,node_id:'root'}});
  });
  const upload=name=>({name,mimeType:'application/octet-stream',buffer:Buffer.from('synthetic UI bytes')});
  await page.getByLabel('上传EELS 数据',{exact:true}).setInputFiles(upload('arbitrary.npy'));
  await page.waitForFunction(()=>document.querySelector('[aria-label="EELS 数据 文件"]').value==='arbitrary.npy');
  assert.equal(await page.locator('#btn-apply-import').isDisabled(),true);
  assert.doesNotMatch(await page.locator('#import-status').textContent(),/未找到|唯一|浏览器/);
  await page.getByLabel('上传HAADF 数据',{exact:true}).setInputFiles(upload('arbitrary image.dm4'));
  await page.waitForFunction(()=>!document.querySelector('#btn-apply-import').disabled);
  assert.equal(await page.getByLabel('HAADF JSON 文件',{exact:true}).count(),0);
  assert.equal(resolutions.at(-1).allow_uncalibrated,true);
  assert.equal(resolutions.at(-1).new_root,false);
  assert.equal(resolutions.at(-1).anchor,undefined);
  assert.deepEqual(uploads,[['arbitrary.npy'],['arbitrary image.dm4']]);
  await page.locator('#btn-apply-import').click();
  await page.waitForFunction(()=>APP_STATE.nodes[0].dataset.group_key==='new');
  assert.equal(applied.node_id,'root');assert.equal(applied.new_root,false);
  assert.equal(await page.locator('.workflow-node').count(),5);
});

test('JSON uses its own role uploader and never becomes the HAADF data file', async t => {
  const {page}=await openFixture(t,undefined,()=>{},'root');let last,available=[];
  await page.route('**/api/upload-files',async route=>{
    available.push(...[...route.request().postDataBuffer().toString('utf8').matchAll(/filename="([^"]+)"/g)].map(m=>m[1]));
    await route.fulfill({json:{available}});
  });
  await page.route('**/api/imports/resolve',async route=>{
    last=route.request().postDataJSON();
    await route.fulfill({json:{files:last.files,available,complete:false,missing:[],warnings:[]}});
  });
  await page.getByLabel('上传HAADF JSON',{exact:true}).setInputFiles({name:'calibration.json',mimeType:'application/json',buffer:Buffer.from('{}')});
  await page.waitForFunction(()=>document.querySelector('[aria-label="HAADF JSON 文件"]').value==='calibration.json');
  assert.equal(last.files.haadf_json,'calibration.json');assert.equal(last.files.haadf,undefined);
  assert.equal(await page.getByLabel('上传HAADF 数据',{exact:true}).getAttribute('accept'),'.npy,.dm4');
});

for(const dm4Role of ['eels','haadf'])test(`mixed-format import (${dm4Role} DM4) shows only its own index and optional NPY JSON`, async t => {
  const {page}=await openFixture(t,undefined,state=>{state.nodes[0].dataset={group_key:'demo'};},'root');
  const npyRole=dm4Role==='eels'?'haadf':'eels';
  const names=Object.fromEntries(['eels','haadf'].map(role=>[role,`Sequence Synchronized ${role.toUpperCase()} 997.${role===dm4Role?'dm4':'npy'}`]));
  const selected={...names,[npyRole+'_json']:names[npyRole].replace('.npy','.json')};
  const available=Object.values(selected);let applied;
  await page.route('**/api/upload-files',route=>route.fulfill({json:{saved:available,available,datasets:[]}}));
  await page.route('**/api/imports/resolve',async route=>{
    const body=route.request().postDataJSON();assert.equal(body.file_format,undefined);
    await route.fulfill({json:{files:selected,available,complete:true,missing:[],warnings:[]}});
  });
  await page.route('**/api/imports/apply',async route=>{
    applied=route.request().postDataJSON();const state=await page.evaluate(()=>structuredClone(APP_STATE));
    const dataset={group_key:'mixed',combination:'paired',files:selected,acq_mode:'Sequence',acq_id:997,modality:'EELS'};
    state.nodes[0].dataset=dataset;state.nodes[0].params_values={dm4_dataset:applied.dm4_dataset,haadf_dm4_dataset:applied.haadf_dm4_dataset};
    state.active_dataset=dataset;
    await route.fulfill({json:{state,node_id:'root',datasets:[dataset]}});
  });
  await page.getByLabel('上传EELS 数据',{exact:true}).setInputFiles({name:names.eels,mimeType:'application/octet-stream',buffer:Buffer.from('synthetic UI bytes')});
  await page.waitForFunction(()=>!document.querySelector('#btn-apply-import').disabled);
  assert.equal(await page.locator('#import-format').count(),0);
  assert.equal(await page.locator('#import-file-roles select').count(),3);
  assert.equal(await page.getByLabel(npyRole.toUpperCase()+' JSON 文件',{exact:true}).count(),1);
  assert.equal(await page.getByLabel(dm4Role.toUpperCase()+' JSON 文件',{exact:true}).count(),0);
  assert.equal(await page.locator('#import-uncalibrated, #import-new-root').count(),0);
  assert.equal(await page.locator('#import-primary-index-label').evaluate(el=>el.hidden),dm4Role!=='eels');
  assert.equal(await page.locator('#import-haadf-index-label').evaluate(el=>el.hidden),dm4Role!=='haadf');
  await page.locator('#import-dm4-summary').click();
  const active=dm4Role==='eels'?'import-dm4-index':'import-haadf-index';
  const inactive=dm4Role==='eels'?'import-haadf-index':'import-dm4-index';
  // Hidden indices from another format do not invalidate or leak into this import.
  await page.locator('#'+inactive).evaluate(el=>{el.value='-7';el.dispatchEvent(new Event('change'));});
  await page.waitForFunction(()=>!document.querySelector('#btn-apply-import').disabled);
  await page.locator('#'+active).fill('-1');await page.locator('#'+active).dispatchEvent('change');
  assert.equal(await page.locator('#btn-apply-import').isDisabled(),true);
  await page.locator('#'+active).fill('3');await page.locator('#'+active).dispatchEvent('change');
  await page.waitForFunction(()=>!document.querySelector('#btn-apply-import').disabled);
  await page.locator('#btn-apply-import').click();await page.waitForFunction(()=>APP_STATE.nodes[0].dataset.group_key==='mixed');
  assert.deepEqual(applied.files,selected);
  assert.equal(applied.dm4_dataset,dm4Role==='eels'?3:0);
  assert.equal(applied.haadf_dm4_dataset,dm4Role==='haadf'?3:0);
});

test('linked plots have scientific frames, ticks and labels; calibrated high-loss energy displays in eV', async t => {
  const {page}=await openFixture(t,undefined,linkedSpectrum);
  await page.locator('[data-curve="原始谱"]').waitFor();
  await page.route('**/api/nodes/align/spectrum',async route=>{
    await route.fulfill({json:{indices:{y:18,x:24},axes:[{name:'y',size:36,value:18},{name:'x',size:48,value:24}],
      x:[400000,500000,600000],energy_unit:'meV',curves:{'原始谱':[100,80,60],'拟合谱':[99,81,59],'残差':[1,-1,1]},
      display:{x_factor:.001,energy_unit:'eV',x_label:'能量损失 ΔE (eV)',y_label:'Intensity (counts)',residual_label:'Residual (counts)',scale:'linear',lo:400000,hi:600000},
      note:'calibrated UI fixture',haadf:{data_url:figure('haadf').data_url,width:48,height:36,x_axis:'x',y_axis:'y',
      x_coord:{offset:4,scale:.2,unit:'nm'},y_coord:{offset:2,scale:.5,unit:'nm'},x_label:'空间 X (nm)',y_label:'空间 Y (nm)'}}});
  });
  await page.evaluate(()=>document.querySelector('.spectrum-view').refresh());
  await page.waitForFunction(()=>document.querySelector('.plot-x-label')?.textContent.includes('(eV)'));
  assert.equal(await page.locator('.plot-frame').count(),3);
  assert.ok((await page.locator('.plot-x-tick').allTextContents()).includes('400'));
  assert.ok((await page.locator('.plot-y-tick').count())>3);
  assert.ok((await page.locator('.haadf-point-view').textContent()).includes('(nm)'));
  assert.equal((await page.locator('.plot-y-label').allTextContents()).some(value=>value.includes('asinh')),false);
  await page.screenshot({path:'/tmp/eels-linked-axes.png'});
});

function directoryQueue(ids=[129,130], complete=true) {
  const groups=ids.map(id=>{
    const files={eels:`Sequence Synchronized EELS ${id}.npy`,eels_json:id===129?`Sequence Synchronized EELS ${id}.json`:'',
      haadf:complete?`Sequence Synchronized HAADF ${id}.dm4`:''};
    return {group_id:'cached_'+id,acq_id:String(id),label:'Sequence '+id,status:complete?'waiting_batch':'needs_files',
      batch_status:'pending',dataset_key:'',selection:{files,available:Object.values(files).filter(Boolean),
        combination:'paired',complete,missing:complete?[]:['haadf'],warnings:[]}};
  });
  return {groups,total:groups.length,ready_count:complete?groups.length:0,execution_supported:false};
}

test('upload-directory entry stages every number and keeps the queue pending without applying or running', async t => {
  const {page,requests}=await openFixture(t,undefined,state=>{state.nodes[0].dataset={group_key:'demo'};},'root');
  const folder=await fs.mkdtemp(path.join(require('node:os').tmpdir(),'eels-all-numbers-'));
  t.after(()=>fs.rm(folder,{recursive:true,force:true}));
  const queue=directoryQueue(),names=queue.groups.flatMap(g=>g.selection.available);
  await Promise.all([...names,'ignore.txt'].map(name=>fs.writeFile(path.join(folder,name),'UI bytes')));
  let uploaded;
  await page.route('**/api/imports/upload-directory',async route=>{
    uploaded=[...route.request().postDataBuffer().toString('utf8').matchAll(/filename="([^"]+)"/g)].map(m=>m[1]);
    await route.fulfill({json:{queue,temporary:true}});
  });
  const original=await page.evaluate(()=>structuredClone(APP_STATE));
  const picker=page.waitForEvent('filechooser');await page.locator('#import-data-entry').click();
  const chooser=await picker;assert.equal(await chooser.element().getAttribute('id'),'import-folder-input');
  await chooser.setFiles(folder);
  await page.waitForFunction(()=>document.querySelector('#import-cached-group').options.length===2);
  assert.deepEqual(uploaded.map(name=>path.posix.basename(name)).sort(),names.slice().sort());
  assert.ok(uploaded.every(name=>name.includes('/')));
  assert.equal(uploaded.some(name=>name.endsWith('ignore.txt')),false);
  assert.equal(await page.locator('#import-cached-group-label').isVisible(),true);
  assert.match(await page.locator('#import-status').textContent(),/已缓存 2 组/);
  await page.getByLabel('当前缓存编号',{exact:true}).selectOption('cached_130');
  assert.equal(await page.getByLabel('EELS 数据 文件',{exact:true}).inputValue(),'Sequence Synchronized EELS 130.npy');
  assert.deepEqual(await page.evaluate(()=>APP_STATE),original);
  assert.equal(requests.some(([,url])=>url==='/api/imports/apply'||url==='/api/play'),false);
});

test('incomplete directory groups stay cached quietly and per-role selectors remain available', async t => {
  const {page}=await openFixture(t,undefined,()=>{},'root');
  const folder=await fs.mkdtemp(path.join(require('node:os').tmpdir(),'eels-incomplete-'));
  t.after(()=>fs.rm(folder,{recursive:true,force:true}));
  const name='Sequence Synchronized EELS 129.npy';await fs.writeFile(path.join(folder,name),'UI bytes');
  await page.route('**/api/imports/upload-directory',route=>route.fulfill({json:{queue:directoryQueue([129],false)}}));
  await page.locator('#import-folder-input').setInputFiles(folder);
  await page.waitForFunction(()=>document.querySelector('[aria-label="EELS 数据 文件"]').value.includes('129'));
  assert.equal(await page.locator('#btn-apply-import').isDisabled(),true);
  assert.equal(await page.locator('#import-cached-group-label').isVisible(),false);
  assert.doesNotMatch(await page.locator('#import-status').textContent(),/未找到|唯一|补传|浏览器/);
  assert.equal(await page.getByRole('button',{name:'上传HAADF 数据文件',exact:true}).isEnabled(),true);
});

test('interactive spectrum double-click enlarges the live SVG and keeps window dragging and drafts through redraw', async t => {
  const {page}=await openFixture(t,undefined,linkedSpectrum);
  const svg=page.locator('.local-spectrum-plot');
  await page.locator('[data-curve="原始谱"]').waitFor();
  const original=await svg.elementHandle(), smallScale=await svg.evaluate(el=>el.getScreenCTM().a);
  await svg.dblclick({position:{x:10,y:10}});
  assert.equal(await page.locator('.spectrum-view').getAttribute('data-zoom'),'spectrum');
  assert.equal(await page.evaluate(el=>el===document.querySelector('.local-spectrum-plot'),original),true);
  const enlarged = await svg.evaluate(el=>el.getScreenCTM().a);
  assert.ok(enlarged > smallScale * 1.35, `Enlargement must still make the plotted content meaningfully larger: ${smallScale} → ${enlarged}`);
  const release = await holdAlignExecution(t, page);
  await dragFitWindow(page);
  await page.waitForFunction(() => APP_STATE.nodes[1].pending);
  await assertFitDraft(page,-50);
  await page.evaluate(()=>applyState(structuredClone(APP_STATE)));
  await page.locator('[data-curve="原始谱"]').waitFor();
  assert.equal(await page.locator('.spectrum-view').getAttribute('data-zoom'),'spectrum');
  await assertFitDraft(page,-50);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('.spectrum-view').getAttribute('data-zoom'),null);
  assert.equal(await svg.evaluate(el=>el===document.activeElement),true);
  release();
});

test('HAADF double-click enlargement keeps local position controls live without scientific writes', async t => {
  const {page,requests}=await openFixture(t,undefined,linkedSpectrum);
  const image=page.locator('.haadf-point-view svg');
  await page.locator('.haadf-marker').waitFor();
  const marker = await page.locator('.haadf-marker').elementHandle();
  await image.dblclick();
  assert.equal(await page.locator('.spectrum-view').getAttribute('data-zoom'),'image');
  const input=page.getByLabel('局部谱 x 索引');
  await input.fill('8');await input.press('Enter');
  await page.waitForFunction(()=>document.querySelector('.haadf-marker').getAttribute('aria-valuetext').includes('x=8'));
  assert.equal(await marker.evaluate(el => el === document.querySelector('.haadf-marker')), true);
  await page.getByRole('button',{name:'关闭放大（Esc）'}).click();
  assert.equal(await page.locator('.spectrum-view').getAttribute('data-zoom'),null);
  assert.equal(requests.filter(([method])=>method==='PATCH').length,0);
});

test('task status stays at inspector top while matching and parameter contents scroll', async t => {
  const {page}=await openFixture(t,undefined,()=>{},'root');
  let pending;
  await page.route('**/api/imports/resolve',route=>{pending=route;});
  await page.route('**/api/upload-files',route=>route.fulfill({json:{available:['synthetic.npy']}}));
  await page.getByLabel('上传EELS 数据',{exact:true}).setInputFiles({name:'synthetic.npy',mimeType:'application/octet-stream',buffer:Buffer.from('UI bytes')});
  await page.waitForFunction(()=>document.querySelector('#import-status').textContent.includes('正在匹配'));
  assert.equal(await page.locator('#project-status').getAttribute('aria-busy'),'true');
  assert.equal(await page.locator('#project-progress').isVisible(),true);
  assert.equal(await page.locator('#project-progress').getAttribute('value'),null);
  const before=await page.locator('#project-status').boundingBox();
  await page.locator('.params-panel').evaluate(el=>{el.scrollTop=el.scrollHeight;});
  assert.deepEqual(await page.locator('#project-status').boundingBox(),before);
  assert.equal(await page.locator('#node-inspector > :first-child').getAttribute('id'),'project-status');
  await pending.fulfill({json:{files:{},available:[],complete:false,missing:['eels'],warnings:[]}});
  await page.waitForFunction(()=>document.querySelector('#project-progress').hidden);
  assert.equal(await page.locator('#import-status').textContent(),'就绪');
});

test('directory queue survives page reload without staging files again or decoding a source', async t => {
  const cache=directoryQueue();
  const {page,requests}=await openFixture(t,undefined,state=>{state.import_queue=cache;},'root');
  assert.equal(await page.getByLabel('当前缓存编号',{exact:true}).locator('option').count(),2);
  await page.reload();
  await page.waitForFunction(()=>document.querySelector('#import-cached-group').options.length===2);
  await page.getByLabel('当前缓存编号',{exact:true}).selectOption('cached_130');
  assert.equal(await page.getByLabel('EELS 数据 文件',{exact:true}).inputValue(),'Sequence Synchronized EELS 130.npy');
  assert.equal(requests.some(([,url])=>url.includes('upload-directory')||url==='/api/imports/apply'),false);
});

test('one cached directory group applies explicitly to the current root without creating a batch run', async t => {
  const cache=directoryQueue([129]);
  const {page,requests}=await openFixture(t,undefined,state=>{state.import_queue=cache;},'root');
  let applied;
  await page.route('**/api/imports/apply',async route=>{
    applied=route.request().postDataJSON();const state=await page.evaluate(()=>structuredClone(APP_STATE));
    state.nodes[0].dataset={group_key:'applied-directory',combination:'paired',files:applied.files};
    await route.fulfill({json:{state,node_id:'root'}});
  });
  await page.locator('#btn-apply-import').click();
  await page.waitForFunction(()=>APP_STATE.nodes[0].dataset?.group_key==='applied-directory');
  assert.equal(applied.group_id,'cached_129');assert.equal(applied.allow_uncalibrated,true);
  assert.equal(applied.new_root,false);assert.equal(applied.node_id,'root');
  assert.equal(applied.anchor,undefined);
  assert.equal(await page.locator('.workflow-node').count(),5);
  assert.equal(requests.some(([,url])=>url==='/api/play'),false);
});
