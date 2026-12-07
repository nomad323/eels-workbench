/* Source-grid boundary tools. No work until the selected card mounts;
 * pointermove redraws SVG only, pointerup commits one declarative patch. */
window.GeometryEditor = {create(node, commit) {
  const box = document.createElement('section'); box.className = 'geometry-editor';
  const msg = document.createElement('p'), bar = document.createElement('div');
  box.append(msg, bar); msg.textContent = '正在读取边界原图…';
  const abort = new AbortController(); box.dispose = () => abort.abort();
  const p = node.params_values;
  let searchValues = p, energySelection = [null,null], energyKey, latestOverview, lineGuide;
  box.updateSearch = values => { searchValues = values; box.drawSearch?.(values); };
  function mountLine(guide) {
    lineGuide = guide;
    box.querySelector('svg')?.remove(); bar.replaceChildren();
    delete box.updateOverview; delete box.drawEnergyRanges;
    ImageLineEditor(box,msg,bar,guide.search_window ? {...node,params_values:searchValues} : node,guide,commit);
    box.drawEnergyRanges?.(...energySelection);
  }
  box.setOverview = guide => {
    if (latestOverview === guide) return;
    latestOverview = guide;
    if (lineGuide?.background_overview && !box.updateOverview?.(guide)) mountLine(guide);
  };
  box.setEnergyRanges = (ranges,unit) => {
    const key = JSON.stringify([ranges,unit]);
    if (key === energyKey) return;
    energyKey = key; energySelection = [ranges,unit];
    box.drawEnergyRanges?.(...energySelection);
  };
  const ns = 'http://www.w3.org/2000/svg';
  function svg(tag, attrs) {
    const n = document.createElementNS(ns, tag);
    for (const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
    return n;
  }
  queueMicrotask(async () => {
    if (!box.isConnected) return;
    try {
      const res = await fetch(`/api/nodes/${encodeURIComponent(node.node_id)}/geometry-editor`,{signal:abort.signal});
      const data = await res.json(); if (!res.ok) throw Error(data.detail || res.statusText);
      if (!box.isConnected) return;
      if (typeof data.axis === 'string') {
        mountLine(data.background_overview && latestOverview || data);
        return;
      }
      const [h,w] = data.shape, k = Number(p.n_regions), vertical = p.direction === 'vertical';
      const bands = p.one_direction;
      const ranges = (data.grid || []).map(c => {
        const last = c.size - 1;
        const end = data.haadf_guide ? PlotViewport.imageAxisDistance(c,last,0) : (c.values?.[last] ?? c.offset + last * c.scale);
        const start = data.haadf_guide ? 0 : (c.values?.[0] ?? c.offset);
        return `${c.axis}: ${Number(start.toPrecision(6))}…${Number(end.toPrecision(6))} ${c.unit}${c.values ? '（缺口已折叠）' : ''}`;
      });
      msg.textContent = `当前网格 ${w} × ${h} px${data.haadf_guide ? '（左下为原点）' : ''}；${ranges.join('；')}`;
      const canvas = svg('svg',{viewBox:`0 0 ${w} ${h}`,'aria-label':'当前网格分区编辑器'});
      const raster = svg('image',{href:data.image,width:w,height:h,preserveAspectRatio:'none'});
      const overlay = svg('g',{transform:`scale(${w} ${h})`});
      canvas.append(raster,overlay); box.append(canvas);
      let cuts = [...(p.cuts?.length===k-1 ? p.cuts : data.cuts || [])];
      if (bands && cuts.length!==k-1) cuts = Array.from({length:k-1},(_,i)=>(i+1)/k);
      const polys = (p.polygons||[]).slice(0,k-1);
      let stroke = null, handle = null, startCuts = null, busy = false;
      async function send(patch) { if (!busy) {busy=true; try { await commit(patch); } finally {busy=false;} } }
      function button(label, action, disabled=false) {
        const b=document.createElement('button'); b.type='button'; b.className='btn'; b.textContent=label; b.disabled=disabled; b.onclick=action; bar.append(b);
      }
      if (bands) {
        button('＋ 边界',()=>{
          const e=[0,...cuts,1]; let j=0;
          for(let i=1;i<e.length-1;i++) if(e[i+1]-e[i]>e[j+1]-e[j]) j=i;
          send({n_regions:k+1,cuts:[...cuts,(e[j]+e[j+1])/2].sort((a,b)=>a-b)});
        },k>=5);
        button('重置边界',()=>send({cuts:[]}));
      } else button('撤回末区',()=>send({polygons:polys.slice(0,-1)}),!polys.length);
      const coords=a=>a.map(pt=>pt.join(',')).join(' ');
      function drawPath(d,color,id) {
        const line=svg('path',{d,stroke:color,'stroke-width':2,'vector-effect':'non-scaling-stroke',fill:'none'}); overlay.append(line);
        if (id!==undefined) {
          const hit=line.cloneNode(); hit.setAttribute('stroke','transparent'); hit.setAttribute('stroke-width',14); hit.dataset.index=id; hit.style.cursor=bands?'grab':'pointer'; overlay.append(hit);
        }
      }
      function redraw() {
        overlay.replaceChildren();
        if (bands) cuts.forEach((c,id)=>drawPath(vertical?`M0,${c}H1`:`M${c},0V1`,'#4df8fa',id));
        else {
          const shapes=[...polys,...(stroke?[stroke]:[])];
          shapes.forEach((a,i)=>{if(a.length) overlay.append(svg('polygon',{points:coords(a),stroke:'#53f9ee','stroke-width':2,'vector-effect':'non-scaling-stroke',fill:'#4de3cc30'}));});
        }
      }
      const clamp = v=>Math.min(1,Math.max(0,v));
      function point(e) {
        const pt = new DOMPoint(e.clientX,e.clientY).matrixTransform(overlay.getScreenCTM().inverse());
        return [clamp(pt.x),clamp(pt.y)];
      }
      canvas.onpointerdown=e=>{
        if(busy || e.button!==0) return;
        const id=e.target.dataset.index;
        if(bands){if(id===undefined)return;handle=Number(id);startCuts=cuts.slice();}
        else {if(polys.length>=k-1 || e.target===canvas) return;stroke=[point(e)];}
        canvas.setPointerCapture(e.pointerId);e.preventDefault();redraw();
      };
      canvas.onpointermove=e=>{
        if(stroke){stroke.push(point(e));redraw();}
        if(handle!==null){const pos=point(e)[vertical?1:0], lo=cuts[handle-1]??0,hi=cuts[handle+1]??1;
          if(lo<pos&&pos<hi){cuts[handle]=pos;redraw();}}
      };
      canvas.onpointerup=e=>{
        if(handle!==null){handle=null;send({cuts});return;}
        if(!stroke)return; stroke.push(point(e)); const a=stroke;stroke=null;
        if(a.length>=3)send({polygons:[...polys,a]});
      };
      canvas.onpointercancel=()=>{if(handle!==null && startCuts)cuts=startCuts;stroke=null;handle=null;redraw();};
      redraw();
    } catch(e) { if(!abort.signal.aborted)msg.textContent='原图读取失败：'+e.message; }
  });
  return box;
}};
