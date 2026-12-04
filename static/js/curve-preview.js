/* Navigate a generated line figure without changing the cached/exported figure.
 * Keep its original PNG at home; load the plotted series only on first adjustment. */
window.CurvePreview = (() => {
  const svg = (tag, attrs = {}, text = '') => {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k,v] of Object.entries(attrs)) n.setAttribute(k, v);
    n.textContent = text; return n;
  };
  const html = (tag, cls) => { const n = document.createElement(tag); n.className = cls; return n; };
  const fmt = n => String(Number(n.toPrecision(5)));
  function chart(trace, {title, curve_layout:{size,frame}}) {
    const [left, top, w, h] = frame, bottom = top+h, mid = top+h/2;
    const root = svg('g');
    const grid = svg('g'), ink = svg('svg', {x:left,y:top,width:w,height:h,overflow:'hidden',preserveAspectRatio:'none'});
    const ylabel = svg('text', {x:14,y:mid,transform:`rotate(-90 14 ${mid})`}, trace.y_label);
    root.append(grid, ink, svg('rect',{x:left,y:top,width:w,height:h,fill:'none',stroke:'#444'}),
      svg('text',{x:left+w/2,y:Math.min(size[1]-4,bottom+38)},trace.x_label), ylabel,
      svg('text',{x:left+w/2,y:top-8,'font-weight':'bold'},title));
    const [xl,xh] = trace.xlim, [yl,yh] = trace.log_y ? trace.ylim.map(Math.log10) : trace.ylim;
    const nx = x => (x-xl)/(xh-xl), ny = y => (yh-y)/(yh-yl);
    const bands = trace.bands.map(([a,b,color]) => svg('rect', {x:Math.min(nx(a),nx(b)),width:Math.abs(nx(b)-nx(a)),fill:color,opacity:.16}));
    ink.append(...bands);
    const legend = html('div','curve-legend');
    for (const {label, color, dashed, y} of trace.series) {
      let pen = 'M', d = '';
      for (let i=0; i<y.length; i++) {
        if (!Number.isFinite(y[i]) || !Number.isFinite(trace.x[i]) || (trace.log_y && y[i]<=0)) { pen='M'; continue; }
        d += `${pen}${nx(trace.x[i])},${ny(trace.log_y ? Math.log10(y[i]) : y[i])} `; pen='L';
      }
      ink.append(svg('path',{d, fill:'none',stroke:color,'stroke-width':1.5,'stroke-dasharray':dashed?'6 3':'none',
        'vector-effect':'non-scaling-stroke','data-curve':label}));
      const entry = html('span',''); entry.textContent = label; entry.style.setProperty('--curve-color',color);
      entry.style.setProperty('--curve-line',dashed?'dashed':'solid'); legend.append(entry);
    }
    // Overlay the legend rather than taking height from the axes after the PNG is hidden.
    const key = svg('foreignObject',{x:left+4,y:top+4,width:w-8,height:h/3});
    key.append(legend); root.append(key);
    function draw(view) {
      const [a,b] = PlotViewport.limits(view.x,xl,xh), [c,d] = PlotViewport.limits(view.y,yl,yh);
      ink.setAttribute('viewBox',`${nx(a)} ${ny(d)} ${nx(b)-nx(a)} ${ny(c)-ny(d)}`);
      for (const band of bands) { band.setAttribute('y',ny(d)); band.setAttribute('height',ny(c)-ny(d)); }
      grid.replaceChildren();
      for (const x of PlotViewport.ticks(a,b)) {
        const p = left + w*(x-a)/(b-a);
        grid.append(svg('path',{d:`M${p} ${top}v${h}`}),svg('text',{x:p,y:bottom+17},fmt(x)));
      }
      for (const y of PlotViewport.ticks(c,d)) {
        const p = bottom - h*(y-c)/(d-c);
        grid.append(svg('path',{d:`M${left} ${p}h${w}`}),svg('text',{x:left-6,y:p+4,'text-anchor':'end'},fmt(trace.log_y ? 10**y : y)));
      }
    }
    return {root, draw};
  }
  function create(nodeId, fig, state = {}) {
    const host = html('div','curve-preview'), body = html('div','curve-body');
    const plot = html('button','curve-surface'), img = html('img','fig-img'); plot.type = 'button'; plot.append(img);
    img.draggable = false;
    plot.title = `图内拖动平移；${PlotViewport.zoomHint}；点击放大图件`;
    const overlay = svg('svg',{class:'curve-chart','aria-hidden':true});
    const frame = svg('rect',{class:'plot-frame',fill:'none'});
    overlay.append(frame); plot.append(overlay);
    const dialog = html('dialog','curve-dialog'), close = html('button','btn');
    close.type = 'button'; close.textContent = '关闭放大（Esc）'; close.onclick = () => dialog.close();
    dialog.append(close); host.append(body, dialog); dialog.onclose = () => { host.prepend(body); plot.focus(); };
    plot.onclick = () => { if (!dialog.open) { dialog.prepend(body); dialog.showModal(); close.focus(); } };
    let drawing, request, current;
    const view = PlotViewport.attach(plot, () => frame.getBoundingClientRect(), redraw, {
      state, accept: (event, fx) => {
        if (event.ctrlKey) return true;
        const [a,b] = current.curve_xlim || [0,1];
        const [lo,hi] = PlotViewport.limits(view.x,a,b), at = (lo + fx*(hi-lo) - a)/(b-a);
        return !(current.fit_bands || []).some(([a,b]) => at>=Math.min(a,b) && at<=Math.max(a,b));
      },
    });
    const crop = PlotViewport.cropControl(view, fig.title);
    body.append(plot, crop);
    function redraw() {
      const home = view.home();
      if (drawing) {
        img.hidden = !home; drawing.root.style.display = home ? 'none' : '';
        if (!home) drawing.draw(view);
      } else if (!home && !request) load();
    }
    async function load() {
      const ctrl = request = new AbortController();
      plot.setAttribute('aria-busy','true');
      try {
        const response = await fetch(`/api/nodes/${encodeURIComponent(nodeId)}/figures/${encodeURIComponent(current.slot_id)}/curve`, {signal:ctrl.signal});
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        if (ctrl !== request || !host.isConnected) return;
        drawing = chart(data, current); overlay.append(drawing.root); redraw();
      } catch (error) {
        if (ctrl === request && host.isConnected && error.name !== 'AbortError') {
          crop.clear(); showToast('未能读取曲线，保留原图：' + error.message);
        }
      } finally { if (ctrl === request) { request = null; plot.removeAttribute('aria-busy'); } }
    }
    host.dispose = () => { request?.abort(); request = null; plot.removeAttribute('aria-busy'); };
    function configureCrop() {
      crop.configure(current.curve_xlim, current.curve_xlabel?.match(/\(([^()]*)\)\s*$/)?.[1] || current.curve_xlabel);
    }
    host.update = next => {
      current = next; host.dispose(); drawing?.root.remove(); drawing = null;
      overlay.setAttribute('viewBox','0 0 ' + next.curve_layout.size.join(' '));
      ['x','y','width','height'].forEach((key,i) => frame.setAttribute(key,next.curve_layout.frame[i]));
      configureCrop(); img.src = next.data_url; img.alt = next.title; img.hidden = false;
      plot.setAttribute('aria-label', `放大：${next.title}`); redraw();
    };
    host.update(fig); return host;
  }
  return {create};
})();
