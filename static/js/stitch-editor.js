/* Manual spectrum stitching. Drag changes a local preview only; release commits one patch. */
window.StitchEditor = (() => {
  function svg(tag, attrs = {}, text = '') {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k,v] of Object.entries(attrs)) n.setAttribute(k, v);
    n.textContent = text; return n;
  }
  function create(state, commit, viewState = {}) {
    const {primary:a, second:b} = state, left = 64, right = 625, top = 36, bottom = 224;
    const root = svg('svg', {viewBox:'0 0 640 265', class:'stitch-editor', tabindex:0, role:'group',
      'aria-label':`手动拼谱：拖橙色谱线或绿柄编辑，拖空白处平移。${PlotViewport.zoomHint}。Esc 取消拼谱编辑。`});
    const homeLo = Math.min(a.x[0], b.x[0]+state.shift), homeHi = Math.max(a.x.at(-1), b.x.at(-1)+state.shift);
    const values = [...a.y.filter(Number.isFinite), ...b.y.filter(Number.isFinite).map(v=>v*state.gain)];
    const [min,max] = PlotViewport.extent(values);
    const homeMin = Math.min(0,min), homeMax = Math.max(0,max);
    let lo, hi, ymin, ymax;
    const frame = svg('rect',{x:left,y:top,width:right-left,height:bottom-top,fill:'transparent',class:'axis-pan-area'});
    const editTarget = e => !e.ctrlKey && e.target.closest('[data-stitch-edit]');
    const view = PlotViewport.attach(root, () => frame.getBoundingClientRect(), draw, {state:viewState, accept:e => !editTarget(e)});
    const unit = homeHi-homeLo >= 10 ? 'eV' : 'meV', factor = unit === 'eV' ? 1 : 1000;
    const crop = PlotViewport.cropControl(view, '拼谱'); crop.configure([homeLo,homeHi],unit,factor);
    const px = x => left + (x-lo)/(hi-lo)*(right-left);
    const py = y => bottom - (y-ymin)/(ymax-ymin || 1)*(bottom-top);
    const short = n => Number(n.toPrecision(4));
    const initialJoin = state.join_pct ?? 50;
    let shift = state.shift, gain = state.gain, pct = initialJoin, drag = null;
    const overlap = () => [Math.max(a.x[0],b.x[0]+shift), Math.min(a.x.at(-1),b.x.at(-1)+shift)];
    const legend = svg('text',{x:left,y:19,'font-size':13});
    root.append(svg('rect',{width:640,height:265,fill:'transparent'}), legend, svg('path',{d:`M${left} ${top}V${bottom}H${right}`,fill:'none',stroke:'#555'}));
    const labels = [[left,bottom+18], [right-34,bottom+18], [4,top+4], [4,bottom]].map(([x,y]) => svg('text',{x,y,'font-size':12}));
    root.append(...labels, svg('text',{x:280,y:257,'font-size':12},`能量损失 (${unit})`));
    const plot = svg('svg',{x:left,y:top,width:right-left,height:bottom-top,viewBox:`${left} ${top} ${right-left} ${bottom-top}`});
    root.append(frame,plot);
    function path(s, dx, k) {
      let pen = 'M', d = '';
      for (let i=0;i<s.x.length;i++) {
        if (!Number.isFinite(s.y[i])) { pen='M'; continue; }
        d += `${pen}${px(s.x[i]+dx)},${py(s.y[i]*k)} `; pen='L';
      }
      return d;
    }
    const ref = svg('path',{fill:'none',stroke:'#c2410c','stroke-width':2});
    const primary = svg('path',{fill:'none',stroke:'#1d4ed8','stroke-width':2});
    const hit = svg('path',{'data-stitch-edit':'reference', fill:'none', stroke:'transparent','stroke-width':10,
      'vector-effect':'non-scaling-stroke', 'pointer-events':'stroke',cursor:'move'});
    plot.append(primary, ref, hit);
    const seam = svg('g',{'class':'stitch-seam',cursor:'ew-resize','data-stitch-edit':'seam'});
    seam.append(svg('title',{},'左右拖动绿色手柄设置接缝'),
      svg('path',{d:`M0 ${top}V${bottom}`,stroke:'#15803d','stroke-dasharray':'4 4'}),
      svg('circle',{cx:0,cy:top+7,r:8,fill:'#15803d'}));
    plot.append(seam);
    function draw() {
      [lo,hi] = PlotViewport.limits(view.x,homeLo,homeHi === homeLo ? homeLo + 1 : homeHi);
      [ymin,ymax] = PlotViewport.limits(view.y,homeMin,homeMax === homeMin ? homeMin + 1 : homeMax);
      [lo*factor,hi*factor,ymax,ymin].forEach((v,i) => labels[i].textContent = short(v));
      primary.setAttribute('d',path(a,0,1));
      const [l,h]=overlap();
      seam.style.display = h>l ? '' : 'none';
      seam.setAttribute('transform',`translate(${px(l+(h-l)*pct/100)},0)`);
      const d = path(b,shift,gain); ref.setAttribute('d',d); hit.setAttribute('d',d);
      legend.textContent = `主谱（蓝） / 第二路（橙）：横拖 ΔE=${short(shift*factor)} ${unit}，上拖放大 ×${short(gain)} · 绿柄=接缝`;
    }
    function point(e) { return new DOMPoint(e.clientX, e.clientY).matrixTransform(root.getScreenCTM().inverse()); }
    root.addEventListener('pointerdown', e=>{
      if (e.button!==0 || !e.isPrimary || drag || !editTarget(e)) return;
      e.preventDefault(); root.focus({preventScroll:true}); root.setPointerCapture(e.pointerId); drag = {id:e.pointerId, p:point(e), seam:seam.contains(e.target)};
    });
    function move(e) {
      if (!drag || drag.id!==e.pointerId) return;
      const p=point(e);
      const dx = (p.x-drag.p.x)*(hi-lo)/(right-left);
      if (drag.seam) {
        const [l,h] = overlap(); pct = Math.min(100, Math.max(0, initialJoin + 100*dx/(h-l)));
      } else {
        shift = state.shift + dx;
        gain = state.gain * Math.exp((drag.p.y-p.y)/(bottom-top));
      }
      draw();
    }
    function cancel() { drag=null; shift=state.shift; gain=state.gain; pct=initialJoin; draw(); }
    root.addEventListener('pointermove',move);
    root.addEventListener('pointerup',e=>{
      if (!drag || drag.id!==e.pointerId) return;
      move(e); drag=null;
      if (pct !== initialJoin) commit({join_pct:pct});
      else if ((shift!==state.shift || gain!==state.gain) && Number.isFinite(shift) && Number.isFinite(gain) && gain>0)
        commit({shift_ev:shift,gain});
    });
    root.addEventListener('pointercancel',cancel);
    root.addEventListener('lostpointercapture',()=>{ if(drag) cancel(); });
    root.addEventListener('keydown',e=>{ if(e.key==='Escape' && drag) { cancel(); e.stopPropagation(); } });
    const group = document.createDocumentFragment(); group.append(root,crop); draw(); return group;
  }
  return {create};
})();
