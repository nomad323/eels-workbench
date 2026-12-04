/* Manual spectrum stitching. Drag changes a local preview only; release commits one patch. */
window.StitchEditor = (() => {
  function svg(tag, attrs = {}, text = '') {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k,v] of Object.entries(attrs)) n.setAttribute(k, v);
    n.textContent = text; return n;
  }
  function create(state, commit) {
    const {primary:a, second:b} = state, left = 64, right = 625, top = 36, bottom = 224;
    const root = svg('svg', {viewBox:'0 0 640 265', class:'stitch-editor', tabindex:0, role:'group',
      'aria-label':'手动拼谱：横拖移动第二路能量，向上拖动增大倍率；也可在参数栏精调。Esc 取消本次拖动。'});
    const lo = Math.min(a.x[0], b.x[0]+state.shift), hi = Math.max(a.x.at(-1), b.x.at(-1)+state.shift);
    const values = [...a.y.filter(Number.isFinite), ...b.y.filter(Number.isFinite).map(v=>v*state.gain)];
    const ymin = Math.min(0,...values), ymax = Math.max(0,...values);
    const px = x => left + (x-lo)/(hi-lo)*(right-left);
    const py = y => bottom - (y-ymin)/(ymax-ymin || 1)*(bottom-top);
    const short = n => Number(n.toPrecision(4));
    const initialJoin = state.join_pct ?? 50;
    let shift = state.shift, gain = state.gain, pct = initialJoin, drag = null;
    const overlap = () => [Math.max(a.x[0],b.x[0]+shift), Math.min(a.x.at(-1),b.x.at(-1)+shift)];
    const legend = svg('text',{x:left,y:19,'font-size':13});
    root.append(svg('rect',{width:640,height:265,fill:'transparent'}), legend, svg('path',{d:`M${left} ${top}V${bottom}H${right}`,fill:'none',stroke:'#555'}));
    for (const [x,y,txt] of [[left,bottom+18,short(lo)], [right-34,bottom+18,short(hi)],
         [280,257,'能量损失 (eV)'],[4,top+4,short(ymax || (ymin===0 ? 1 : 0))],[4,bottom,short(ymin)]]) {
      root.append(svg('text',{x,y,'font-size':12},txt));
    }
    const plot = svg('svg',{x:left,y:top,width:right-left,height:bottom-top,viewBox:`${left} ${top} ${right-left} ${bottom-top}`});
    root.append(plot);
    function path(s, dx, k) {
      let pen = 'M', d = '';
      for (let i=0;i<s.x.length;i++) {
        if (!Number.isFinite(s.y[i])) { pen='M'; continue; }
        d += `${pen}${px(s.x[i]+dx)},${py(s.y[i]*k)} `; pen='L';
      }
      return d;
    }
    const ref = svg('path',{fill:'none',stroke:'#c2410c','stroke-width':2});
    plot.append(svg('path',{d:path(a,0,1),fill:'none',stroke:'#1d4ed8','stroke-width':2}), ref);
    const seam = svg('g',{'class':'stitch-seam',cursor:'ew-resize'});
    seam.append(svg('title',{},'左右拖动绿色手柄设置接缝'),
      svg('path',{d:`M0 ${top}V${bottom}`,stroke:'#15803d','stroke-dasharray':'4 4'}),
      svg('circle',{cx:0,cy:top+7,r:8,fill:'#15803d'}));
    plot.append(seam);
    function draw() {
      const [l,h]=overlap();
      seam.style.display = h>l ? '' : 'none';
      seam.setAttribute('transform',`translate(${px(l+(h-l)*pct/100)},0)`);
      ref.setAttribute('d',path(b,shift,gain));
      legend.textContent = `主谱（蓝） / 第二路（橙）：横拖 ΔE=${short(shift)} eV，上拖放大 ×${short(gain)} · 绿柄=接缝`;
    }
    function point(e) { return new DOMPoint(e.clientX, e.clientY).matrixTransform(root.getScreenCTM().inverse()); }
    root.addEventListener('pointerdown', e=>{
      if (e.button!==0 || drag) return;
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
    draw(); return root;
  }
  return {create};
})();
