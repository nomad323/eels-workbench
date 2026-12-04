/* Transient axis navigation. Fractions are relative to the plot's current home
 * limits (in axis space, i.e. after any log/asinh transform), never node params. */
window.PlotViewport = (() => {
  const axis = () => ({center: .5, percent: 100});
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  function extent(values) {
    let lo = Infinity, hi = -Infinity;
    for (const v of values) if (Number.isFinite(v)) { lo = Math.min(lo,v); hi = Math.max(hi,v); }
    return [lo, hi];
  }
  function limits(a, lo, hi) {
    if (a.crop) [lo, hi] = lo < hi ? a.crop : [...a.crop].reverse();
    if (a.center === .5 && a.percent === 100) return [lo, hi];
    const half = a.percent / 200, span = hi - lo;
    const l = lo + (a.center - half) * span, h = lo + (a.center + half) * span;
    return Number.isFinite(l) && Number.isFinite(h) && (hi > lo ? h > l : h < l) ? [l, h] : [lo, hi];
  }
  function ticks(lo, hi, count = 5) {
    if (lo > hi) return ticks(hi, lo, count).reverse();
    const rough = (hi - lo) / count, power = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 2, 5, 10].find(v => v * power >= rough) * power;
    const first = Math.ceil(lo / step), values = [];
    for (let i = 0; i < 12; i++) {
      const value = (first + i) * step;
      if (!Number.isFinite(value) || value > hi || (i && value <= values[i - 1])) break;
      values.push(value);
    }
    return values;
  }
  function imageAxisDistance(coord, index, origin) {
    return coord?.values ? Math.abs(coord.values[index] - coord.values[origin]) :
      Math.abs((index - origin) * (coord?.scale ?? 1));
  }
  // Use the axes in screen pixels, not the SVG element (which may be letterboxed).
  // Only the pointerdown hit matters: a pan may subsequently cross an editor handle.
  function attach(surface, measure, redraw, {state = {}, accept = () => true, onNavigateX, onRestore} = {}) {
    const x = state.x ??= axis(), y = state.y ??= axis();
    let drag, down, suppressClick = false;
    function zoom(a, start, fraction, factor) {
      a.percent = clamp(start.percent * factor, 1, 200);
      a.center = start.center + (fraction - .5) * (start.percent - a.percent) / 100;
    }
    surface.addEventListener('pointerdown', e => {
      if (e.button !== 0 || !e.isPrimary || drag) return;
      down = [e.clientX,e.clientY]; suppressClick = false;
      const r = measure();
      if (!r?.width || !r.height) return;
      let fx = (e.clientX-r.left)/r.width, fy = 1-(e.clientY-r.top)/r.height;
      if ((!e.ctrlKey && (fx<0 || fx>1 || fy<0 || fy>1)) || !accept(e,fx)) return;
      fx = clamp(fx,0,1); fy = clamp(fy,0,1);
      if (e.ctrlKey) e.preventDefault(); // never select the handle under a zoom gesture
      surface.focus({preventScroll:true});
      drag = {id:e.pointerId, x:e.clientX, y:e.clientY, sx:{...x}, sy:{...y}, fx, fy,
        width:r.width, height:r.height, zoom:e.ctrlKey, moved:false};
      surface.setPointerCapture(e.pointerId);
    });
    function move(e) {
      if (drag?.id !== e.pointerId) return;
      const dx = e.clientX-drag.x, dy = e.clientY-drag.y;
      if (!drag.moved && Math.hypot(dx,dy)<3) return;
      drag.moved = true;
      if (drag.zoom) {
        // Choose in screen pixels after the movement threshold; keep this axis until release.
        drag.axis ??= Math.abs(dx) >= Math.abs(dy) ? 'x' : 'y';
        if (drag.axis === 'x') zoom(x, drag.sx, drag.fx, 2 ** (-3*dx/drag.width));
        else zoom(y, drag.sy, drag.fy, 2 ** (3*dy/drag.height));
      } else {
        x.center = drag.sx.center - dx/drag.width * drag.sx.percent/100;
        y.center = drag.sy.center + dy/drag.height * drag.sy.percent/100;
      }
      if (x.crop) {
        x.percent = Math.min(100, x.percent);
        x.center = clamp(x.center, x.percent/200, 1-x.percent/200);
      }
      if (!drag.zoom || drag.axis === 'x') onNavigateX?.(x);
      redraw();
    }
    surface.addEventListener('pointermove', move);
    surface.addEventListener('pointerup', e => {
      if (drag?.id !== e.pointerId) return;
      move(e); suppressClick = drag.moved; drag = null;
    });
    for (const type of ['pointercancel','lostpointercapture']) surface.addEventListener(type, e => {
      if (drag?.id === e.pointerId) drag = null;
    });
    // Keep click/Enter enlargement but don't open a dialog on releasing a drag.
    for (const type of ['click','dblclick']) surface.addEventListener(type, e => {
      if (e.detail && (suppressClick || (down && Math.hypot(e.clientX-down[0],e.clientY-down[1])>=3))) { e.preventDefault(); e.stopImmediatePropagation(); }
    }, true);
    function restore() { Object.assign(x,axis()); Object.assign(y,axis()); drag = null; onRestore?.(); redraw(); }
    surface.addEventListener('keydown', e => {
      if (e.key === ' ' && measure()?.width) { e.preventDefault(); e.stopPropagation(); restore(); }
    });
    return {x, y, restore, home: () => !x.crop && [x,y].every(a => a.center === .5 && a.percent === 100)};
  }
  // Bounds and crop are in the chart's own coordinates; only inputs use the display unit.
  function cropControl(view, name) {
    const box = document.createElement('div'), caption = document.createElement('span');
    box.className = 'plot-crop'; box.hidden = true; box.append(caption);
    let bounds, home, factor, signature;
    const inputs = ['起点','终点'].map((side,i) => {
      const n = document.createElement('input'); n.type = 'number'; n.step = 'any';
      n.setAttribute('aria-label', `${name} 横轴裁剪${side}`);
      if (i) box.append('–'); box.append(n); return n;
    });
    const clear = document.createElement('button'); clear.type = 'button'; clear.textContent = '×';
    clear.title = clear.ariaLabel = `清除${name}横轴裁剪`; box.append(clear);
    const format = n => String(Number((n*factor).toPrecision(15)));
    function sync() {
      inputs.forEach((n,i) => { n.value = format((view.x.crop || home)[i]); n.setCustomValidity(''); });
    }
    function submit() {
      const [a,b] = inputs.map(n => n.valueAsNumber);
      if (!(a >= Number(format(bounds[0])) && a < b && b <= Number(format(bounds[1])))) {
        inputs[1].setCustomValidity('请输入横轴范围内递增的起点和终点'); inputs[1].reportValidity(); return;
      }
      const pair = [a,b].map((v,i) => v === Number(format(bounds[i])) ? bounds[i] : v/factor);
      if (pair.every((v,i) => v === (view.x.crop || home)[i])) { sync(); return; }
      view.x.crop = pair; sync(); view.restore();
    }
    box.addEventListener('focusout', e => { if (inputs.includes(e.target) && !box.contains(e.relatedTarget)) submit(); });
    for (const n of inputs) {
      n.oninput = () => inputs[1].setCustomValidity('');
      n.onkeydown = e => {
        if (e.key === 'Enter') { e.preventDefault(); submit(); }
        if (e.key === 'Escape') { e.stopPropagation(); sync(); }
      };
    }
    box.clear = clear.onclick = () => { delete view.x.crop; if (bounds) sync(); view.restore(); };
    box.configure = (range, unit = '', k = 1, defaultRange = range) => {
      box.hidden = !(range && range.every(Number.isFinite) && range[0] !== range[1]);
      if (box.hidden) return;
      const key = JSON.stringify([range,unit,k,defaultRange]); if (key === signature) return;
      signature = key; bounds = [...range].sort((a,b) => a-b); home = [...defaultRange].sort((a,b) => a-b); factor = k;
      if (view.x.crop && (view.x.crop[0]<bounds[0] || view.x.crop[1]>bounds[1])) delete view.x.crop;
      caption.textContent = '裁剪' + (unit ? ` (${unit})` : ''); sync();
    };
    return box;
  }
  const zoomHint = 'Ctrl + 拖动按起拖方向锁轴：向右放大横轴，向上放大纵轴，反向缩小；按下处保持不动';
  return {attach, cropControl, extent, limits, ticks, imageAxisDistance, zoomHint};
})();
