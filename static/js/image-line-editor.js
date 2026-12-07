/* Channel edges belong to the INPUT grid, even when previewing a cropped result. */
let nextOverviewClip = 0;
window.ImageLineEditor = function (box, msg, bar, node, guide, commit) {
  const p = node.params_values, clip = node.block_id === 'eels_image_clip';
  const segmented = p.background_scope === 'q_segments', search = guide.search_window;
  const overview = guide.background_overview && !segmented;
  const prefix = guide.search_reference ? 'reference_' : '';
  const keys = ['lo','hi'].map(side => `${prefix}search_${side}_pct`);
  const specs = search ? keys.map(key => node.params_schema.find(spec => spec.name === key)) : [];
  const labels = ['寻峰起点', '寻峰终点'];
  const searchStep = i => specs[i].step ?? .1;
  const axis = guide.axis, grid = guide.grid, dim = grid.find(g => g.axis === axis);
  const n = dim.size, vertical = grid.length === 2 && grid[0].axis === axis;
  const k = Number(p.n_regions), svg = (tag, attrs) => {
    const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [key,v] of Object.entries(attrs)) el.setAttribute(key,v);
    return el;
  };
  const button = (label, action) => {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'btn'; b.textContent = label;
    b.onclick = action; bar.append(b);
  };
  const pairs = lines => lines.filter((_,i)=>i%2===0).map((a,i)=>[a,lines[2*i+1]]);
  const send = lines => segmented ? commit({background_q_ranges:pairs(lines)}) :
    commit(clip ? {ranges:{...p.ranges,[axis]:lines}} : {cuts:lines});
  let cuts;
  if (search) {
    cuts = keys.map(key => Number(p[key]));
  } else if (segmented) {
    const ranges = sortedQRanges(p.background_q_ranges, n);
    if (!ranges) { msg.textContent = `q 轴有 ${n} 个通道，当前边界无效，请在参数栏修正。`; return; }
    cuts = ranges.flat();
  } else if (!overview) {
    cuts = clip ? [...(p.ranges?.[axis] || [0,n])] : p.cuts?.length ? [...p.cuts] : Array.from({length:k-1},(_,i)=>Math.floor((i+1)*n/k));
    button(clip ? '还原此轴' : '重置边界', () => {
      if (clip) { const ranges = {...p.ranges}; delete ranges[axis]; commit({ranges}); }
      else commit({cuts:[]});
    });
    if (cuts.some((v,i)=>!Number.isInteger(v) || v < (clip?0:1) || v > n-(clip?0:1) || (i && v<=cuts[i-1]))) {
      msg.textContent = `${axis} 轴有 ${n} 个通道，当前边界无效。请重置边界、更改分段数或切换维度。`; return;
    }
  }
  const w=500,h=240, fixedLabel = values => Object.entries(values).map(([a,i])=>`${a}=${i}`).join(', ');
  let fixed = fixedLabel(guide.fixed), describe, contrast = guide.contrast, status = guide.status;
  const overviewTitle = '残差 E–q 总图', statusText = () => status ? `；${status}` : '';
  const value=(g,i) => g.values?.[i] ?? g.offset+i*g.scale;
  const coord=(g,i) => Number(value(g,i).toPrecision(6));
  const energyGrid = guide.background_overview && grid[1]?.axis === 'E' ? grid[1] : null;
  const description = grid.map((g,i)=>`${grid.length===1 || i===1?'横':'纵'}轴 ${g.axis}: ${coord(g,0)}…${coord(g,g.size-1)} ${g.unit}`).join('；');
  const canvas=svg('svg',{viewBox:search || energyGrid ? `-25 -8 ${w+50} ${h+52}` : `-10 -8 ${w+20} ${h+16}`,
    'aria-label':search ? '校准前 EELS 寻峰区间编辑器' : overview ? overviewTitle : energyGrid ? `${overviewTitle}（q 选区编辑）` : '输入网格手动直线编辑器'});
  const back = svg('g',{}), overlay = svg('g',{}); canvas.append(back,overlay); box.append(canvas);
  const energyClipId = energyGrid && guide.image ? `eq-overview-energy-${nextOverviewClip++}` : null;
  const energyPaint = energyClipId ? {'clip-path':`url(#${energyClipId})`} : {};
  const raster = guide.image && svg('image',{href:guide.image,width:w,height:h,preserveAspectRatio:'none',...energyPaint});
  if (raster) back.append(raster);
  else {
    let [lo,hi] = PlotViewport.extent(guide.profile);
    if (!Number.isFinite(lo)) [lo,hi]=[0,1];
    else if (lo===hi) {const pad=Math.max(1,Math.abs(lo)*.05);lo-=pad;hi+=pad;}
    let move=true,d='';
    guide.profile.forEach((v,i)=>{if (!Number.isFinite(v)) {move=true;return;}
      d+=`${move?'M':'L'}${(i+.5)*w/n},${h*(hi-v)/(hi-lo)}l0,0 `;move=false;});
    back.append(svg('rect',{width:w,height:h,fill:'#fafafa',stroke:'#555'}),svg('path',{d,fill:'none',stroke:'#475569','stroke-linecap':'round'}));
  }
  function caption(parent,x,y,value,attrs={}) {
    const text=svg('text',{x,y,'font-size':15,'text-anchor':'middle',fill:'#334155','pointer-events':'none',...attrs});
    text.textContent=value; parent.append(text);
  }
  if (search || energyGrid) {
    const g = energyGrid || dim, size = g.size;
    const ticks = [...new Set([0,Math.floor((size-1)/2),size-1])];
    for (const i of ticks) {
      const x=(i+.5)*w/size;
      back.append(svg('path',{d:`M${x},${h}v4`,stroke:'#555'}));
      caption(back,x,h+19,coord(g,i),{'text-anchor':size===1?'middle':i===0?'start':i===size-1?'end':'middle'});
    }
    caption(back,w/2,h+38,`能量损失 ΔE (${g.unit})`);
    if (search && !guide.profile.some(Number.isFinite)) caption(back,w/2,h/2,'此位置无有效 EELS 信号');
  }
  if (energyClipId) {
    const defs = svg('defs',{}), mask = svg('clipPath',{id:energyClipId,'data-energy-clip':''});
    defs.append(mask); canvas.prepend(defs);
    const g = energyGrid, units = new Map([['eV',1000],['meV',1]]), gridKey = JSON.stringify(grid);
    const rect = ([a,b]) => svg('rect',{x:w*a/g.size,y:0,width:w*(b-a)/g.size,height:h});
    let recolor, selectedColumns = [[0,g.size]];
    const showContrast = () => {
      if (contrast && !recolor) recolor = overviewContrast(raster,g.size,grid[0].size,{width:w,height:h,...energyPaint},svg);
      recolor?.(contrast,selectedColumns);
    };
    box.updateOverview = next => {
      if (JSON.stringify(next.grid) !== gridKey || !next.image) return false;
      fixed = fixedLabel(next.fixed); contrast = next.contrast; status = next.status;
      raster.setAttribute('href',next.image);
      showContrast(); describe?.(); return true;
    };
    box.drawEnergyRanges = (ranges,unit) => {
      const factor = g.unit === unit ? 1 : units.get(g.unit)/units.get(unit);
      // Use calibrated channel centers, including descending or gapped input grids.
      const visible = [];
      if (!ranges || !Number.isFinite(factor)) visible.push([0,g.size]);
      else for (let i=0,start=-1; i<=g.size; i++) {
        const e = i<g.size ? value(g,i)*factor : NaN;
        if (ranges.some(([a,b]) => a<=e && e<=b)) { if (start<0) start=i; }
        else if (start>=0) { visible.push([start,i]); start=-1; }
      }
      selectedColumns = visible;
      mask.replaceChildren(...visible.map(rect)); showContrast();
    };
  }
  if (overview) {
    canvas.setAttribute('data-readonly', '');
    describe = () => { msg.textContent = `${overviewTitle}${fixed?' ('+fixed+')':''}；${description}${statusText()}`; };
    describe(); return;
  }
  let active=null, initial, anchor, searchBusy=false;
  const coordinateSize = search ? 100 : n;
  const limits = i => search ? [Math.max(specs[i].min_val ?? 0, i ? cuts[0]+searchStep(i) : 0),
    Math.min(specs[i].max_val ?? 100, i ? 100 : cuts[1]-searchStep(i))] :
    segmented ? [i ? cuts[i-1]+i%2 : 0,
    i+1<cuts.length ? cuts[i+1]-(1-i%2) : n] :
    [i ? cuts[i-1]+1 : clip?0:1, i+1<cuts.length ? cuts[i+1]-1 : clip?n:n-1];
  const spansForCuts = () => segmented ? pairs(cuts) : clip ? [cuts] : [0,...cuts].map((a,i)=>[a,[...cuts,n][i]]);
  describe = () => {
    msg.textContent=search ? `${guide.search_reference?'绑定参考':'待校准'}输入谱${fixed?' ('+fixed+')':''} · 寻峰窗` +
      (cuts[0]>=cuts[1]?'；起点须小于终点':'') :
      `${energyGrid ? overviewTitle : `输入 ${guide.title}`}${fixed?' ('+fixed+')':''}；${description}；${axis} ${segmented?'扣除选区':'通道'} ${spansForCuts().map(([a,b])=>`[${a}, ${b})`).join('、') || '未添加'}${statusText()}`;
  };
  function draw() {
    describe();
    overlay.replaceChildren();
    if (search && cuts[0]<cuts[1]) overlay.append(svg('rect',{x:w*cuts[0]/100,y:0,width:w*(cuts[1]-cuts[0])/100,
      height:h,fill:'#2563eb22','pointer-events':'none','data-search-band':''}));
    if (segmented) for (const [a,b] of spansForCuts()) {
      overlay.append(svg('rect',{width:w,y:a*h/n,height:(b-a)*h/n,fill:'#21d4dd50','pointer-events':'none','data-q-region':'',...energyPaint}));
    }
    cuts.forEach((v,i)=>{
      const pos = v/coordinateSize*(vertical?h:w), d = vertical ? `M0,${pos}H${w}` : `M${pos},0V${h}`;
      const color = search ? (i ? '#b45309' : '#1d4ed8') : '#21d4dd';
      overlay.append(svg('path',{d,stroke:color,'stroke-width':2,'vector-effect':'non-scaling-stroke','pointer-events':'none'}));
      if (search) caption(overlay,pos+(v>70?-4:4),19+i*20,`${i?'终点':'起点'} ${Number(v.toPrecision(6))}%`,
        {'text-anchor':v>70?'end':'start',fill:color,stroke:'#fff','stroke-width':3,'paint-order':'stroke'});
      // Touching edges stay independently draggable.
      const hitPath = search && cuts[0]===cuts[1] ? `M${pos},${i?h/2:0}v${h/2}` :
        segmented && cuts[i-1]===v ? `M${w/2},${pos}H${w}` :
        segmented && cuts[i+1]===v ? `M0,${pos}H${w/2}` : d;
      const [lo,hi] = limits(i);
      const label = search ? `${guide.search_reference?'参考':''}${labels[i]} (%)` :
        segmented ? `q 选区 ${Math.floor(i/2)+1} ${i%2?'终点':'起点'}（拖动）` : `${axis} 边界 ${i+1}`;
      const hit=svg('path',{d:hitPath,stroke:'transparent','stroke-width':14,'data-line':i,tabindex:0,role:'slider',
        'aria-label':label,'aria-valuenow':v,'aria-valuemin':lo,'aria-valuemax':hi,'vector-effect':'non-scaling-stroke'});
      hit.style.cursor=vertical?'ns-resize':'ew-resize';overlay.append(hit);
    });
  }
  function set(i,v) {
    const [lo,hi]=limits(i);
    if (lo>hi) return false;
    const bounded=Math.max(lo,Math.min(hi,v)), next=search ? Number(bounded.toPrecision(12)) : bounded;
    if (next===cuts[i]) return false;
    cuts[i]=next; draw(); return true;
  }
  function coordinate(e) {
    const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform(canvas.getScreenCTM().inverse());
    return coordinateSize*(vertical?pt.y/h:pt.x/w);
  }
  const finish = i => {
    if (!search) return send(cuts);
    searchBusy=true;
    return Promise.resolve(commit({[keys[i]]:cuts[i]})).finally(()=>{searchBusy=false;});
  };
  if (search) box.drawSearch = values => {
    if (active!==null) return;
    const focused=overlay.contains(document.activeElement) ? document.activeElement.dataset.line : undefined;
    cuts=keys.map(key=>Number(values[key])); draw();
    if (focused!==undefined) overlay.querySelector(`[data-line="${focused}"]`)?.focus({preventScroll:true});
  };
  canvas.onpointerdown=e=>{
    if(e.button || active!==null || searchBusy || e.target.dataset.line===undefined)return;
    active=Number(e.target.dataset.line);initial=cuts[active];anchor=coordinate(e);
    canvas.setPointerCapture(e.pointerId);e.preventDefault();
  };
  function move(e) {
    const q=coordinate(e);
    if (search) {
      if (q===anchor && cuts[active]===initial) return;
      const step=searchStep(active);
      set(active, initial+Math.round((q-anchor)/step)*step);
    } else set(active, Math.round(segmented ? initial+q-anchor : q));
  }
  canvas.onpointermove=e=>{if(active!==null)move(e);};
  canvas.onpointerup=e=>{if(active===null)return;const i=active;move(e);active=null;if(cuts[i]!==initial)finish(i);};
  canvas.onlostpointercapture=canvas.onpointercancel=()=>{if(active!==null){cuts[active]=initial;active=null;draw();}};
  canvas.onkeydown=e=>{
    if(e.target.dataset.line===undefined || searchBusy || !['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return;
    e.preventDefault();const i=Number(e.target.dataset.line), step=search ? searchStep(i) : 1;
    const increase = search ? ['ArrowRight','ArrowUp'].includes(e.key) : ['ArrowRight','ArrowDown'].includes(e.key);
    if (set(i,cuts[i]+(increase?step:-step))) {
      if (search) overlay.querySelector(`[data-line="${i}"]`)?.focus({preventScroll:true});
      finish(i);
    }
  };
  draw();
};

// Color only the visible columns, reusing the input plane and palette on every drag.
function overviewContrast(raster, width, height, attrs, svg) {
  const layer = svg('foreignObject',{...attrs,class:'eq-overview-contrast',display:'none','pointer-events':'none'});
  const canvas = document.createElement('canvas');
  canvas.width = width; canvas.height = height;
  canvas.style.cssText = 'display:block;width:100%;height:100%;image-rendering:pixelated';
  layer.append(canvas); raster.after(layer);
  const ctx = canvas.getContext('2d'), count = width*height;
  if (!ctx) return () => {};
  const pixels = ctx.createImageData(width,height), values = new Float64Array(count), scratch = new Float64Array(count);
  const decode = encoded => {
    const raw = atob(encoded), bytes = new Uint8Array(raw.length);
    for (let i=0;i<bytes.length;i++) bytes[i] = raw.charCodeAt(i);
    return bytes;
  };
  let frame = 0, source, loaded, palette, pending, previousKey;
  function showCropped(active) {
    if (active) { raster.setAttribute('display','none'); layer.removeAttribute('display'); }
    else { raster.removeAttribute('display'); layer.setAttribute('display','none'); }
  }
  function load() {
    if (loaded === source) return true;
    try {
      const buffer = new DataView(decode(source.values_f64le).buffer), lut = decode(source.palette_rgba8);
      if (buffer.byteLength !== count*8 || lut.length !== 256*4) return false;
      for (let i=0;i<count;i++) values[i] = buffer.getFloat64(i*8,true);
      loaded = source; palette = lut; return true;
    } catch (_) { return false; }
  }
  function draw() {
    frame = 0;
    if (!layer.isConnected) return;
    if (!load()) { showCropped(false); return; }
    let n = 0, min = Infinity, max = -Infinity;
    for (let row=0;row<height;row++) for (const [a,b] of pending) for (let col=a;col<b;col++) {
      const v = values[row*width+col];
      if (!Number.isFinite(v)) continue;
      scratch[n++] = v; min = Math.min(min,v); max = Math.max(max,v);
    }
    pixels.data.fill(0);
    if (n) {
      // Match plotting.apply_display_norm's linear 0.5 / 99.5 percentile policy.
      const signed = min < -1e-9*Math.max(Math.abs(min),Math.abs(max)), sample = scratch.subarray(0,n);
      if (signed) for (let i=0;i<n;i++) sample[i] = Math.abs(sample[i]);
      sample.sort();
      const percentile = p => {
        const r = p*(n-1), i = Math.floor(r);
        return sample[i]+(sample[Math.ceil(r)]-sample[i])*(r-i);
      };
      let hi = percentile(.995);
      const lo = signed ? -(hi ||= 1) : percentile(.005);
      if (hi<=lo) hi = lo+1;
      const span = hi-lo;
      for (let row=0;row<height;row++) for (const [a,b] of pending) for (let col=a;col<b;col++) {
        const i = row*width+col, v = values[i];
        if (!Number.isFinite(v)) continue;
        const t = (v-lo)/span, j = Math.min(255,Math.max(0,Math.floor(t*256)))*4;
        for (let k=0;k<4;k++) pixels.data[i*4+k] = palette[j+k];
      }
    }
    ctx.putImageData(pixels,0,0); showCropped(true);
  }
  return (payload,spans) => {
    if (!payload || !spans.length || (spans.length===1 && spans[0][0]===0 && spans[0][1]===width)) {
      if (frame) cancelAnimationFrame(frame);
      frame = 0; previousKey = null; showCropped(false); return;
    }
    const key = String(spans);
    if (source===payload && previousKey===key) return;
    source = payload; previousKey = key; pending = spans;
    if (!frame) frame = requestAnimationFrame(draw);
  };
}

function sortedQRanges(value, size) {
  if (!Array.isArray(value) || value.some(p => !Array.isArray(p) || p.length!==2 ||
    !p.every(Number.isInteger) || p[0]<0 || p[1]<=p[0] || p[1]>size)) return null;
  const sorted = [...value].sort((a,b)=>a[0]-b[0]);
  return sorted.some((p,i)=>i && p[0]<sorted[i-1][1]) ? null : sorted;
}

window.ImageLineEditor.qRangesControl = function (id, size, value, commit) {
  const box = document.createElement('div'); box.id=id; box.className='interval-rows q-range-controls';
  box.setAttribute('role','group'); box.setAttribute('aria-label','q 选区边界');
  const note=document.createElement('small'); note.className='param-note';
  note.textContent=size ? `输入通道边界 0–${size}（终点不含）` : '需要含 q 轴的输入；若已消除 q，请切换回全区。';
  box.append(note);
  const ranges=Array.isArray(value) && value.every(p=>Array.isArray(p) && p.length===2) ? [...value] : null;
  const button=(text, action, label=text)=>{
    const b=document.createElement('button'); b.type='button'; b.className='btn'; b.textContent=text;
    b.setAttribute('aria-label',label); b.onclick=action; return b;
  };
  if (!ranges) { box.append(button('清除 q 选区',()=>commit([]))); return box; }
  ranges.sort((a,b)=>a[0]-b[0]);
  let busy=false;
  async function send(next) {
    if (busy) return;
    busy=true; try { await commit(next); } finally {busy=false;}
  }
  ranges.forEach((p,i)=>{
    const row=document.createElement('div'); row.className='interval-pair';
    const fields=p.map((v,j)=>{
      const input=document.createElement('input'); input.type='number'; input.className='interval-number'; input.value=v; input.required=true;
      input.min=String(j?1:0); input.max=String(size-(j?0:1)); input.step='1'; input.disabled=!size;
      input.title=`q 选区 ${i+1} ${j?'终点（不含）':'起点'}`;
      input.setAttribute('aria-label',`q 选区 ${i+1} ${j?'终点':'起点'}`);
      input.oninput=()=>fields.forEach(f=>f.setCustomValidity(''));
      input.onkeydown=e=>{
        if (e.key==='Enter') {e.preventDefault(); apply();}
        if (e.key==='Escape') fields.forEach((f,k)=>{ f.value=p[k]; f.setCustomValidity(''); });
      };
      return input;
    });
    function apply() {
      if (!size) return;
      const pair=fields.map(f=>f.valueAsNumber);
      if (p.every((v,j)=>v===pair[j])) return;
      const next=sortedQRanges(ranges.map((v,j)=>i===j?pair:v),size);
      if (next) send(next);
      else { fields[0].setCustomValidity('请输入不重叠的整数通道区间，起点须小于终点。'); fields[0].reportValidity(); }
    }
    row.onfocusout=e=>{ if (!row.contains(e.relatedTarget) && fields.includes(e.target)) apply(); };
    const dash=document.createElement('span'); dash.textContent='–'; dash.setAttribute('aria-hidden','true');
    const remove=button('×',()=>send(ranges.filter((_,j)=>j!==i)),`移除 q 选区 ${i+1}`);
    remove.classList.add('interval-remove'); row.append(fields[0],dash,fields[1],remove);
    box.append(row);
  });
  const add=button('＋ 添加选区',()=>{
    // Start in the widest unselected gap; leave room for dragging either edge.
    const [a,b]=gap;
    const width=Math.max(1,Math.ceil((b-a)/3));
    const start=a+Math.floor((b-a-width)/2);
    send(sortedQRanges([...ranges,[start,start+width]],size));
  });
  const sorted=sortedQRanges(ranges,size);
  let gap=[0,0], end=0;
  if (size && sorted) for (const [a,b] of [...sorted,[size,size]]) {
    if (a-end>gap[1]-gap[0]) gap=[end,a];
    end=b;
  }
  add.classList.add('interval-add'); add.disabled=gap[0]===gap[1]; box.append(add);
  return box;
};
