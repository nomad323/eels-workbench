/* Read-only HAADF point selection and absolute-energy draggable fit supports.
 * Scientific fits come from the backend; no client-side surrogate fitting.
 */
(function (root) {
  const positions = new Map();
  let nextClip = 0;
  const el = (tag, cls, value = '') => { const n = document.createElement(tag); n.className = cls; n.textContent = value; return n; };
  const ns = 'http://www.w3.org/2000/svg';
  const sv = (tag, attrs = {}) => { const n = document.createElementNS(ns, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); return n; };
  const clone = value => (value || []).map(pair => pair.slice());
  const nice = value => Number(value.toPrecision(8));
  const number = value => value === 0 ? '0' : Math.abs(value) >= 1e4 || Math.abs(value) < .001 ? value.toExponential(1) : String(Number(value.toPrecision(5)));
  // Leave a fixed gutter for signed scientific ticks (e.g. -1.0e-105).
  // Widen both viewBoxes to the left without moving the aligned energy axes or drag targets.
  const spectrumLeft = -52;
  const spectrumViewBox = height => `${spectrumLeft} 0 ${640 - spectrumLeft} ${height}`;
  const verticalLabel = (x, y) => ({transform:`rotate(-90 ${x} ${y})`, class:'plot-y-label'});
  const {extent, limits, ticks} = PlotViewport;
  function create(node, onWindows, toolbar, pointPriority = () => {}, state = {}, onLayout = () => {}) {
    const box = el('section', 'spectrum-view');
    // The layout belongs to the node, not to the success of an individual position/fit.
    const fitView = Boolean(node.window_editor || node.params_schema?.some(p => p.name === 'primary_windows'));
    const outputView = !fitView && !node.is_root;
    const controls = el('div', 'spectrum-position-controls');
    const header = el('div', 'spectrum-header');
    const plots = el('div', 'linked-spectrum-plots');
    const imageBox = el('div', 'haadf-point-view');
    imageBox.hidden = true;
    const image = sv('svg', { role: 'img', 'aria-label': 'HAADF 局部谱位置图' });
    imageBox.appendChild(image);
    const spectrum = sv('svg', { viewBox: spectrumViewBox(360), role: 'img', overflow: 'hidden', 'aria-label': '局部 EELS、拟合谱及绝对能量拟合窗' });
    spectrum.classList.add('local-spectrum-plot');
    const residual = sv('svg', { viewBox: spectrumViewBox(360), role: 'img', overflow: 'hidden', 'aria-label': '局部 EELS 有符号残差' });
    residual.classList.add('local-residual-plot');
    const clipPrefix = 'local-spectrum-clip-' + nextClip++;
    // Clip at the HTML panes too: no SVG paint (including during a drag or resize)
    // belongs in the sibling plot. Keep the toolbar outside both paint boundaries.
    const mainPane = el('div', 'spectrum-plot-pane'), residualPane = el('div', 'spectrum-plot-pane residual-pane');
    mainPane.append(spectrum); residualPane.append(residual); residualPane.hidden = true;
    const frame = plot => () => plot.querySelector('.plot-frame')?.getBoundingClientRect();
    const rawState = state.raw ??= {}, residualState = state.residual ??= {};
    // Retain linked X gestures only while neither pane has its own crop.
    const linkX = other => x => { if (!x.crop && !other.x.crop) Object.assign(other.x, {center:x.center, percent:x.percent}); };
    const rawView = PlotViewport.attach(spectrum, frame(spectrum), drawSpectrum, {
      state:rawState, accept: e => !data?.eq_map && (e.ctrlKey || !e.target.closest('[data-window]')),
      onNavigateX:linkX(residualState), onRestore:() => delete rawState.yHome,
    });
    const residualView = PlotViewport.attach(residual, frame(residual), drawSpectrum, {
      state:residualState, onNavigateX:linkX(rawState), onRestore:() => delete residualState.yHome,
    });
    const rawCrop = PlotViewport.cropControl(rawView, '原谱'), residualCrop = PlotViewport.cropControl(residualView, '残差');
    mainPane.append(rawCrop); residualPane.append(residualCrop);
    const spectrumBox = el('div','spectrum-panel');
    spectrumBox.append(mainPane, residualPane);
    const rawTop = 33, rawBottom = 290;
    plots.append(imageBox, spectrumBox);
    for (const fig of node.linked_figures || []) {
      const host = fig.slot_id === 'linked_haadf' ? imageBox : fig.slot_id === 'linked_residual' ? residualPane : mainPane;
      host.classList.add('linked-export'); host.dataset.slotId = fig.slot_id;
      host.appendChild(toolbar(fig));
    }
    const status = el('p', 'spectrum-status', '正在读取局部谱…'); status.setAttribute('role', 'status');
    function showStatus(message = '') {
      status.textContent = message;
      header.hidden = !message && !controls.childElementCount;
    }
    const closeZoom = el('button', 'btn close-plot-zoom', '关闭放大（Esc）');
    closeZoom.type = 'button'; closeZoom.hidden = true;
    header.append(controls, status);
    box.append(closeZoom, header, plots);
    let zoomSource = null;
    box.openZoom = type => {
      zoomSource = type === 'image' ? image : type === 'residual' ? residual : spectrum;
      box.dataset.zoom = type; box.setAttribute('role', 'dialog');
      box.setAttribute('aria-modal', 'true'); box.setAttribute('aria-label', '放大图精细调节');
      closeZoom.hidden = false; closeZoom.focus();
    };
    function endZoom() {
      delete box.dataset.zoom; box.removeAttribute('role'); box.removeAttribute('aria-modal'); box.removeAttribute('aria-label');
      closeZoom.hidden = true; zoomSource?.focus();
    }
    closeZoom.onclick = endZoom;
    for (const [plot, type] of [[image, 'image'], [spectrum, 'spectrum'], [residual, 'residual']]) {
      plot.setAttribute('tabindex', '0');
      plot.setAttribute('title', '双击放大后可继续拖动精细调节；Enter 放大，Esc 返回');
      plot.addEventListener('dblclick', event => { event.preventDefault(); box.openZoom(type); });
      plot.addEventListener('keydown', event => {
        if (event.key === 'Enter' && event.target === plot) { event.preventDefault(); box.openZoom(type); }
      });
    }
    box.addEventListener('keydown', event => {
      if (!box.dataset.zoom) return;
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); endZoom(); }
      if (event.key === 'Tab') {
        const items = [...box.querySelectorAll('button, input, [tabindex="0"]')].filter(n => n.getClientRects().length);
        const index = items.indexOf(document.activeElement);
        if (event.shiftKey && index <= 0) { event.preventDefault(); items.at(-1)?.focus(); }
        else if (!event.shiftKey && index === items.length - 1) { event.preventDefault(); items[0]?.focus(); }
      }
    });
    const positionKey = JSON.stringify([node.node_id, node.dataset?.group_key, node.shape]);
    const pendingWindows = fitView && node.pending && node.params_values?.window_mode === 'manual';
    let data, indices = positions.get(positionKey) || {}, windows = pendingWindows
      ? FitWindowUI.parse(node.params_values.primary_windows) : clone(node.window_editor?.primary);
    let draftWindows = pendingWindows ? clone(windows) : null, previewPending = !!pendingWindows;
    let drag = null, pointDrag = false, pointPending = false, sequence = 0, timer = null, controller, axisSignature = '';
    function point(event, target) {
      const p = target.createSVGPoint(); p.x = event.clientX; p.y = event.clientY;
      return p.matrixTransform(target.getScreenCTM().inverse());
    }
    const axisValue = (coord, i) => coord.values?.[i] ?? coord.offset + coord.scale * i;
    function profileX(h, i) {
      if (!h.x_coord.values || h.width === 1) return i + .5;
      const v = h.x_coord.values;
      return .5 + (h.width - 1) * (v[i] - v[0]) / (v.at(-1) - v[0]);
    }
    function mark() {
      const marker = image.querySelector('.haadf-marker'), h = data?.haadf;
      if (!marker || !h) return;
      const i = indices[h.x_axis];
      marker.setAttribute('transform', h.profile ? `translate(${profileX(h, i)},0)` : `translate(${i + .5},${(h.y_axis ? indices[h.y_axis] + .5 : .5) * (h.view_height || h.height) / h.height})`);
      marker.setAttribute('aria-valuetext', Object.entries(indices).map(([a, i]) => `${a}=${i}`).join(', '));
    }
    function selectPoint(event) {
      if (!data?.haadf) return;
      const p = point(event, image), h = data.haadf;
      indices[h.x_axis] = Math.max(0, Math.min(h.width - 1, Math.floor(p.x)));
      if (h.profile && h.x_coord.values) {
        let lo = 0, hi = h.width - 1;
        while (lo < hi) { const mid = (lo + hi) >> 1; if ((profileX(h,mid) + profileX(h,mid+1))/2 < p.x) lo = mid+1; else hi = mid; }
        indices[h.x_axis] = lo;
      }
      if (h.y_axis) indices[h.y_axis] = Math.max(0, Math.min(h.height - 1, Math.floor(p.y * h.height / (h.view_height || h.height))));
      positions.set(positionKey, { ...indices }); mark(); syncIndices(); reloadPoint();
    }
    let pauseLease;
    const endPoint = () => {
      if (!pointDrag) return;
      pointDrag = false; clearInterval(pauseLease); pointPriority(false);
      if (draftWindows !== null) reloadPoint(); else reload();
    };
    image.addEventListener('pointerdown', event => {
      if (event.button !== 0 || !event.isPrimary || !data?.haadf) return;
      event.preventDefault(); pointDrag = true; pointPriority(true);
      pauseLease = setInterval(() => pointPriority(true), 5000);
      image.setPointerCapture(event.pointerId); selectPoint(event);
    });
    image.addEventListener('pointermove', event => { if (pointDrag) selectPoint(event); });
    for (const type of ['pointerup','pointercancel','lostpointercapture']) image.addEventListener(type, endPoint);
    image.addEventListener('keydown', event => {
      const h = data?.haadf; if (!h || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
      event.preventDefault();
      const horizontal = ['ArrowLeft', 'ArrowRight'].includes(event.key), axis = horizontal ? h.x_axis : h.y_axis;
      if (!axis) return;
      indices[axis] = Math.max(0, Math.min((horizontal ? h.width : h.height) - 1, indices[axis] + (['ArrowRight', 'ArrowDown'].includes(event.key) ? 1 : -1)));
      positions.set(positionKey, { ...indices }); mark(); syncIndices(); reloadPoint();
    });
    function syncIndices() { controls.querySelectorAll('input').forEach(input => { if (input !== document.activeElement) input.value = indices[input.dataset.axis]; }); }
    let imageSignature = '', imageSource = '';
    function drawImage() {
      const h = data.haadf; imageBox.hidden = !h; plots.classList.toggle('without-haadf', !h);
      if (!h) { imageSignature = ''; imageSource = ''; return; }
      const w = h.width, height = (h.profile ? w * .56 : Math.max(h.height, w * .2)), font = Math.max(w, height) / 30;
      h.view_height = height;
      const {data_url, ...geometry} = h;
      const signature = JSON.stringify(geometry);
      if (imageSource === data_url && imageSignature === signature) { mark(); return; }
      imageSource = data_url; imageSignature = signature;
      // SVG positions stay in raster pixels; labels are distances from the lower-left pixel.
      const yLabelX = -font * 7, left = yLabelX - font * 1.2, right = w + font * 5.5;
      image.setAttribute('viewBox', `${left} ${-font * 2.7} ${right - left} ${height + font * 8}`);
      image.replaceChildren();
      if (!h.profile) image.appendChild(sv('image', { href: h.data_url, width: w, height, preserveAspectRatio: 'none' }));
      const label = (x, y, value, attrs = {}) => { const n = sv('text', {x,y,'font-size':font,'text-anchor':'middle',fill:'#3f3f46',...attrs}); n.textContent=value; image.appendChild(n); };
      image.appendChild(sv('rect',{x:0,y:0,width:w,height,fill:'none',stroke:'#18181b','stroke-width':font/14,'pointer-events':'none',class:'plot-frame'}));
      const packed = h.x_coord?.values || h.y_coord?.values;
      label(w / 2, -font, packed && !h.profile ? 'HAADF · 缺口已折叠' : 'HAADF', {'font-weight':'bold'});
      for (const index of [...new Set([0, Math.floor((w - 1) / 2), w - 1])]) {
        const x = h.profile ? profileX(h,index) : index + .5;
        image.appendChild(sv('path',{d:`M${x},${height}v${font/3}`,stroke:'#52525b','stroke-width':font/16}));
        label(x,height+font*1.5,number(h.profile ? axisValue(h.x_coord,index) : PlotViewport.imageAxisDistance(h.x_coord,index,0)),{class:'plot-x-tick'});
      }
      if (h.profile) {
        let [lo,hi] = extent(h.profile);
        if (!Number.isFinite(lo)) [lo,hi] = [0,1];
        else if (lo === hi) { const pad = Math.max(1,Math.abs(lo)*.05); lo -= pad; hi += pad; }
        let d = '', move = true;
        h.profile.forEach((v,i) => {
          if (!Number.isFinite(v)) { move = true; return; }
          const x = profileX(h,i), y = height*(hi-v)/(hi-lo);
          d += `${move?'M':'L'}${x},${y}l0,0 `; move = false;
        });
        image.appendChild(sv('path',{d,fill:'none',stroke:'#475569','stroke-linecap':'round','stroke-width':font/8,class:'haadf-profile'}));
        for (const v of [lo,(lo+hi)/2,hi]) label(-font/2,height*(hi-v)/(hi-lo)+font/3,number(v),{'text-anchor':'end',class:'plot-y-tick'});
      } else for (const index of [...new Set([0, Math.floor((h.height - 1) / 2), h.height - 1])]) {
        const y = (index + .5) * height / h.height;
        label(-font/2,y+font/3,number(PlotViewport.imageAxisDistance(h.y_coord,index,h.height-1)),{'text-anchor':'end', class:'plot-y-tick'});
      }
      label(w/2,height+font*3.4,h.x_label || `${h.x_axis} (px)`);
      label(yLabelX,height/2,h.y_label || `${h.y_axis || '行'} (px)`,verticalLabel(yLabelX,height/2));
      if(h.color_stops?.length){
        const id='haadf-color-'+node.node_id, defs=sv('defs'), gradient=sv('linearGradient',{id,x1:0,y1:1,x2:0,y2:0});
        h.color_stops.forEach((rgb,i)=>gradient.appendChild(sv('stop',{offset:i/(h.color_stops.length-1),'stop-color':`rgb(${rgb.map(v=>Math.round(v*255)).join(',')})`})));
        defs.appendChild(gradient);image.appendChild(defs);
        image.appendChild(sv('rect',{x:w+font,y:0,width:font/2,height,fill:`url(#${id})`,stroke:'#52525b','stroke-width':font/16}));
        label(w+font*2,0,number(h.color_limits[1]),{'text-anchor':'start'});label(w+font*2,height,number(h.color_limits[0]),{'text-anchor':'start'});
      }
      const marker = sv('g', { class: 'haadf-marker', tabindex: '0', role: 'slider', 'aria-label': '拖动标志选择局部 EELS', 'aria-valuemin': 0, 'aria-valuemax': w * h.height - 1 });
      const r = Math.max(w, height) / 42;
      if (h.profile) marker.append(sv('path',{d:`M0,0V${height}`,stroke:'#f43f5e','stroke-width':r/4}));
      else marker.append(sv('circle', { r, fill: 'none', stroke: '#fff', 'stroke-width': r / 3 }),
        sv('path', { d: `M${-r * 1.6},0H${r * 1.6}M0,${-r * 1.6}V${r * 1.6}`, stroke: '#f43f5e', 'stroke-width': r / 4 }));
      image.appendChild(marker); mark();
    }
    function drawControls() {
      const signature = JSON.stringify(data.axes.map(a => [a.name, a.size]));
      if (signature !== axisSignature) {
        controls.replaceChildren(); axisSignature = signature;
        for (const axis of data.axes) {
          const label = el('label', '', axis.name + ' '), input = el('input', 'param-number');
          input.type = 'number'; input.min = 0; input.max = axis.size - 1; input.step = 1; input.required = true; input.dataset.axis = axis.name;
          input.setAttribute('aria-label', `局部谱 ${axis.name} 索引`);
          const change = () => { if (!input.validity.valid || input.value === '') return; indices[axis.name] = Number(input.value); positions.set(positionKey, { ...indices }); reload(); };
          input.addEventListener('change', change); input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); change(); } });
          label.appendChild(input); controls.appendChild(label);
        }
      }
      syncIndices();
    }
    let measured, fromFitStart = !!(node.published_from_fit_start ?? node.params_values?.display_from_fit_start);
    function prepareAxes() {
      if (data.eq_map) { rawCrop.hidden = true; return; }
      measured = extent(data.x);
      const signature = JSON.stringify([measured, data.energy_unit, data.x.length]);
      if (signature !== state.calibration) {
        state.calibration = signature;
        for (const view of [rawState,residualState]) {
          Object.assign(view.x,{center:.5,percent:100,crop:null}); Object.assign(view.y,{center:.5,percent:100});
          delete view.yHome;
        }
        delete state.domain;
      }
      // display.lo can depend on a moving fit window. Sample it only on entry or
      // an explicit display-mode change, never as a side effect of a fit response.
      if (!state.domain || state.fromFitStart !== fromFitStart) {
        const lo = data.display?.lo ?? measured[0], hi = data.display?.hi ?? measured[1];
        const halfBin = (data.display?.channel_step || 1)/2;
        state.domain = hi > lo ? [lo,hi] : measured[0] === measured[1]
          ? [measured[0]-halfBin,measured[1]+halfBin] : measured;
        state.fromFitStart = fromFitStart;
      }
      const config = data.display || {};
      for (const crop of [rawCrop,residualCrop]) crop.configure(measured, config.energy_unit || data.energy_unit, config.x_factor ?? 1, state.domain);
    }
    function drawMomentumMap() {
      const h = data.eq_map, left = 72, top = 33, width = 480, height = 257;
      spectrum.replaceChildren();
      const label = (x, y, value, attrs = {}) => {
        const n = sv('text', {x, y, fill:'#3f3f46', 'text-anchor':'middle', ...attrs});
        n.textContent = value; spectrum.appendChild(n);
      };
      label(left + width / 2, 17, '局部 E–q 强度图', {'font-weight':'bold', class:'plot-title'});
      spectrum.appendChild(sv('image', {href:h.data_url, x:left, y:top, width, height,
        preserveAspectRatio:'none', 'image-rendering':'pixelated', class:'eq-map-raster'}));
      spectrum.appendChild(sv('rect', {x:left, y:top, width, height, fill:'none', stroke:'#18181b', 'stroke-width':.8, class:'plot-frame'}));
      const axisTicks = (size, coord, horizontal) => {
        for (const i of [...new Set([0, Math.floor((size - 1) / 2), size - 1])]) {
          const raw = coord.offset + i * coord.scale;
          const value = number(Math.abs(raw) < Math.abs(coord.scale) * 1e-10 ? 0 : raw);
          if (horizontal) {
            const x = left + (i + .5) / size * width;
            spectrum.appendChild(sv('path', {d:`M${x},${top + height}v4`, stroke:'#52525b'}));
            label(x, top + height + 18, value, {class:'plot-x-tick'});
          } else {
            const y = top + (i + .5) / size * height;
            spectrum.appendChild(sv('path', {d:`M${left},${y}h-4`, stroke:'#52525b'}));
            label(left - 8, y + 4, value, {'text-anchor':'end', class:'plot-y-tick'});
          }
        }
      };
      axisTicks(h.width, h.x_coord, true); axisTicks(h.height, h.y_coord, false);
      label(left + width / 2, 330, h.x_label, {class:'plot-x-label'});
      const yLabelX = -14, yMid = top + height / 2;
      label(yLabelX, yMid, h.y_label, verticalLabel(yLabelX, yMid));
      const id = 'eq-color-' + node.node_id, defs = sv('defs');
      const gradient = sv('linearGradient', {id, x1:0, y1:1, x2:0, y2:0});
      h.color_stops.forEach((rgb, i) => gradient.appendChild(sv('stop', {
        offset:i / (h.color_stops.length - 1), 'stop-color':`rgb(${rgb.map(v => Math.round(v * 255)).join(',')})`})));
      defs.appendChild(gradient); spectrum.appendChild(defs);
      spectrum.appendChild(sv('rect', {x:566, y:top, width:12, height, fill:`url(#${id})`, stroke:'#52525b', class:'eq-map-colorbar'}));
      label(584, top + 5, number(h.color_limits[1]), {'text-anchor':'start'});
      label(584, top + height, number(h.color_limits[0]), {'text-anchor':'start'});
      label(580, top + height + 34, h.color_label);
    }
    const text = (target, x, y, value, attrs={}) => {const n=sv('text',{x,y,fill:'#3f3f46','font-size':10,'text-anchor':'middle',...attrs});n.textContent=value;target.appendChild(n);return n;};
    function drawLegend({target, top, entries}) {
      if (!entries.length) return;
      // Stay inside the top right of the axes without catching drag events.
      const key = sv('g', {class:'plot-key', 'pointer-events':'none'});
      target.appendChild(key);
      const rowHeight = 16;
      entries.forEach(({label, color, dash}, i) => {
        const y = 12 + i * rowHeight;
        key.appendChild(sv('path', {d:`M6,${y}h18`, stroke:color, 'stroke-width':1.6, 'stroke-dasharray':dash}));
        text(key,29,y+4,label,{'text-anchor':'start', class:'plot-legend'});
      });
      const {x, width} = key.getBBox();
      const boxWidth = Math.ceil(x + width) + 6;
      key.prepend(sv('rect', {width:boxWidth, height:entries.length*rowHeight+8, rx:3, fill:'#fafafa',
        'fill-opacity':.92, stroke:'#e4e4e7', 'stroke-width':.8}));
      key.setAttribute('transform', `translate(${618 - 6 - boxWidth},${top + 6})`);
    }
    function resetResidualPane(visible, message = '') {
      residual.replaceChildren(); residualPane.hidden = !visible;
      spectrumBox.classList.toggle('has-residual', visible);
      if (!visible) return;
      text(residual,333,17,'局部 EELS · 有符号残差',{'font-weight':'bold',class:'plot-title'});
      if (message) text(residual,333,160,message,{class:'residual-notice'});
    }
    function drawSpectrum() {
      if (!data) return;
      spectrum.replaceChildren();
      spectrum.classList.toggle('local-eq-map', !!data.eq_map);
      spectrum.setAttribute('aria-label', data.eq_map ? '局部 E–q 强度图' : '局部 EELS、拟合谱及绝对能量拟合窗');
      if (data.eq_map) { resetResidualPane(false); drawMomentumMap(); return; }
      const [baseLo,baseHi] = state.domain;
      if (!(baseHi > baseLo)) { resetResidualPane(fitView, '有效能量通道不足，无法显示残差。'); return; }
      const x = data.x;
      const config = data.display || {}, factor = config.x_factor ?? 1, unit = config.energy_unit || data.energy_unit;
      const scale = config.scale || 'linear', curves = data.curves;
      const transform = (value, isResidual = false) => scale === 'asinh' ? Math.asinh(value) : scale === 'log' && !isResidual ? value > 0 ? Math.log10(value) : NaN : value;
      const selected = (values, view) => {
        const [a,b] = view.x.crop || state.domain;
        return (values || []).filter((v,i)=>Number.isFinite(v)&&x[i]>=a&&x[i]<=b);
      };
      const residualValues = selected(curves['残差'], residualView), hasFit = curves['拟合谱']?.some(Number.isFinite);
      resetResidualPane(fitView || Object.hasOwn(curves, '残差'), residualValues.length ? '' :
        curves['残差'] ? '当前位置和显示能区内没有有效残差。' : '暂无拟合残差，请查看拟合状态。');
      const title = draftWindows !== null ? previewPending ? '局部 EELS · 正在预拟合（未更新下游）' : '局部 EELS · 临时预拟合（未更新下游）' :
        hasFit ? '局部 EELS · 原谱 / 拟合' : outputView ? '局部 EELS · 节点输出谱' : '局部 EELS · 原谱';
      text(spectrum,333,17,title,{'font-weight':'bold',class:'plot-title'});
      const axis = (target, values, top, bottom, isResidual=false) => {
        const view = isResidual ? residualState : rawState;
        const [lo,hi] = limits(view.x,baseLo,baseHi), px = e => 48 + (e-lo)/(hi-lo)*570;
        let [low,high] = extent(values);
        if(low>high){low=0;high=1;}
        if(scale!=='log' || isResidual){low=Math.min(0,low);high=Math.max(0,high);}
        const padding=(high-low || Math.abs(high) || 1)*.05;low-=padding;high+=padding;
        if (fitView) {
          const key = JSON.stringify([scale, data.indices, view.x.crop, state.domain]);
          if (values.some(Number.isFinite) && view.yHome?.key !== key) view.yHome = {key, bounds:[low,high]};
          if (view.yHome?.key === key) [low,high] = view.yHome.bounds;
        }
        [low, high] = limits(view.y, low, high);
        const py=value=>bottom-(transform(value,isResidual)-low)/(high-low)*(bottom-top);
        for(const value of ticks(low,high)){
          const y=bottom-(value-low)/(high-low)*(bottom-top);
          target.appendChild(sv('path',{d:`M48,${y}H618`,stroke:'#e4e4e7','stroke-width':.7,'pointer-events':'none',class:'plot-grid'}));
          text(target,43,y+3,number(scale==='log'&&!isResidual?10**value:value),{'text-anchor':'end',class:'plot-y-tick'});
        }
        for(const value of ticks(lo,hi)){
          // Keep energy ticks aligned, without apparent continuations of the fit handles in the residual.
          const tick = isResidual ? `M${px(value)},${bottom}v3` : `M${px(value)},${top}V${bottom}`;
          target.appendChild(sv('path',{d:tick,stroke:isResidual?'#52525b':'#e4e4e7','stroke-width':.7,'pointer-events':'none'}));
          text(target,px(value),bottom+16,number(value*factor),{class:'plot-x-tick'});
        }
        target.appendChild(sv('rect',{x:48,y:top,width:570,height:bottom-top,fill:'transparent',stroke:'#18181b','stroke-width':.8,class:'plot-frame axis-pan-area'}));
        const label=isResidual?(config.residual_label || 'Residual (a.u.)'):(config.y_label || 'Counts / Intensity (a.u.)');
        const yLabelX = spectrumLeft + 18, yMid = (top + bottom) / 2;
        text(target,yLabelX,yMid,label+(scale==='asinh'?' · asinh':''),verticalLabel(yLabelX,yMid));
        const clipId = clipPrefix + (isResidual ? '-residual' : '-raw');
        const defs = sv('defs'), clip = sv('clipPath', {id:clipId, clipPathUnits:'userSpaceOnUse'});
        clip.appendChild(sv('rect', {x:48, y:top, width:570, height:bottom-top}));
        defs.appendChild(clip); target.appendChild(defs);
        text(target,333,bottom+35,config.x_label || `能量损失 ΔE (${unit})`,{class:'plot-x-label'});
        return {px, py, lo, hi, clipId, target, top, entries:[]};
      };
      // Independent SVGs and clips isolate fit overlays from signed residuals.
      // Keep the measured ZLP as the reference; model extrapolation must not flatten it.
      const rawValues=selected(curves['原始谱'],rawView).map(v=>transform(v));
      const rawAxis=axis(spectrum,rawValues,rawTop,rawBottom);
      const {px,lo,hi} = rawAxis;
      const residualAxis=residualPane.hidden?null:axis(residual,residualValues.map(v=>transform(v,true)),rawTop,rawBottom,true);
      const notice = residual.querySelector('.residual-notice'); if (notice) residual.append(notice);
      const windowLayer = sv('g', {'clip-path':`url(#${rawAxis.clipId})`});
      spectrum.appendChild(windowLayer);
      const step = FitWindowUI.channelStep(node.energy_axis, unit, x, factor);
      for (const [i, pair] of windows.entries()) {
        const a=Math.max(lo,pair[0]),b=Math.min(hi,pair[1]);if(a>=b)continue;
        windowLayer.appendChild(sv('rect',{x:px(a),y:rawTop,width:px(b)-px(a),height:rawBottom-rawTop,class:'fit-window-band','data-window':i,'data-side':'move',fill:'#3b82f628'}));
        for(const side of [0,1])if(pair[side]>=lo&&pair[side]<=hi){
          const boundaryX=px(pair[side]);
          // Keep a generous invisible drag target around the thin, exact boundary.
          windowLayer.appendChild(sv('rect',{
            x:boundaryX-4,y:rawTop,width:8,height:rawBottom-rawTop,class:'fit-window-handle','data-window':i,'data-side':side,
            fill:'transparent',tabindex:0,role:'slider','aria-label':`拟合区间 ${i+1} ${side?'终点':'起点'} (${unit})`,
            'aria-valuemin':lo*factor,'aria-valuemax':hi*factor,'aria-valuenow':pair[side]*factor}));
          windowLayer.appendChild(sv('line',{x1:boundaryX,x2:boundaryX,y1:rawTop,y2:rawBottom,class:'fit-window-boundary',
            stroke:'#2563eb','stroke-width':1,'vector-effect':'non-scaling-stroke','pointer-events':'none'}));
        }
        const bounds = FitWindowUI.shortPair(pair.map(value => value * factor), step);
        text(spectrum,px(a)+4,28,`${bounds.join('–')} ${unit}`,{'text-anchor':'start',class:'fit-window-label'});
      }
      const extrapolated = data.extrapolated?.some(Boolean);
      for(const [name,color] of [['原始谱','#1d4ed8'],['拟合谱','#c2410c'],['残差','#0f766e']]){
        if(!Object.hasOwn(curves,name) || (name==='残差' && !residualValues.length) || (name==='拟合谱' && !hasFit))continue;
        const isResidual=name==='残差', plot=isResidual?residualAxis:rawAxis;let d='',previous=false;
        curves[name].forEach((v,i)=>{const y=Number.isFinite(v)?plot.py(v):NaN,good=Number.isFinite(y)&&Number.isFinite(x[i]);
          if(good)d+=`${previous?'L':'M'}${plot.px(x[i])},${y} `;previous=good;});
        if (x.length === 1 && d) plot.target.appendChild(sv('circle',{cx:plot.px(x[0]),cy:plot.py(curves[name][0]),r:2.5,
          fill:color,class:'single-channel-point','clip-path':`url(#${plot.clipId})`}));
        const dash = name === '拟合谱' ? '6 3' : 'none';
        plot.target.appendChild(sv('path',{d,fill:'none',stroke:color,'stroke-width':1.6,'stroke-dasharray':dash,'pointer-events':'none','data-curve':name,'clip-path':`url(#${plot.clipId})`}));
        const label = extrapolated && name === '拟合谱' ? '拟合谱（窗外显示外推）' :
          extrapolated && isResidual ? '残差（显示值）' : outputView && name === '原始谱' ? '节点输出谱' : name;
        plot.entries.push({label, color, dash});
      }
      drawLegend(rawAxis);
      if (residualAxis) drawLegend(residualAxis);
    }
    function energy(plotX) { const [lo,hi]=limits(rawView.x,...state.domain);return Math.max(lo,Math.min(hi,lo+(plotX-48)/570*(hi-lo))); }
    function changeWindow(event) {
      if (!drag) return;
      // Pointer capture still delivers moves and release over the residual. Ignore those
      // coordinates; releasing outside finishes the last edit actually made in the fit plot.
      const p = point(event, spectrum);
      if (p.x < 48 || p.x > 618 || p.y < rawTop || p.y > rawBottom) return;
      if (!drag.moved && Math.abs(p.x - drag.x) < 3) return;
      drag.moved = true;
      const delta = energy(p.x) - drag.start, pair = drag.pair.slice();
      const x = data.x.filter(Number.isFinite), [lo, hi] = extent(x), epsilon = Math.abs(x[1] - x[0]) / 100;
      if (drag.side === 'move') { const d = Math.max(lo - pair[0], Math.min(hi - pair[1], delta)); pair[0] += d; pair[1] += d; }
      else if (drag.side === '0') pair[0] = Math.max(lo, Math.min(pair[1] - epsilon, pair[0] + delta));
      else pair[1] = Math.min(hi, Math.max(pair[0] + epsilon, pair[1] + delta));
      windows[drag.index] = delta === 0 ? drag.pair.slice() : pair.map(nice); drawSpectrum(); onWindows(clone(windows), true);
    }
    spectrum.addEventListener('pointerdown', event => {
      const target = event.target.closest('[data-window]'); if (!target || event.button !== 0 || event.ctrlKey || !event.isPrimary) return;
      event.preventDefault(); spectrum.focus({preventScroll:true});
      const {x} = point(event, spectrum), start = energy(x);
      // Narrow bands can be completely covered by their boundary hit targets.
      const inside = event.shiftKey ? windows.findIndex(([a,b]) => a <= start && start <= b) : -1;
      const index = inside >= 0 ? inside : Number(target.dataset.window);
      drag = { index, side: event.shiftKey ? 'move' : target.dataset.side, start, x, pair: windows[index].slice(), moved: false };
      spectrum.setPointerCapture(event.pointerId);
    });
    spectrum.addEventListener('pointermove', event => { if (drag) changeWindow(event); });
    const endDrag = () => { const moved = drag.moved; drag = null; if (moved) onWindows(clone(windows), false, true); };
    spectrum.addEventListener('pointerup', event => { if (!drag) return; changeWindow(event); endDrag(); });
    for (const type of ['pointercancel','lostpointercapture']) spectrum.addEventListener(type, () => { if (drag) endDrag(); });
    spectrum.addEventListener('keydown', event => {
      const target = event.target.closest('[data-window]'); if (!target || !['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault(); const index = Number(target.dataset.window), side = Number(target.dataset.side), step = Math.abs(data.x[1] - data.x[0]);
      const next = windows[index][side] + (['ArrowUp', 'ArrowRight'].includes(event.key) ? step : -step);
      if (side === 0 ? next >= windows[index][1] : next <= windows[index][0]) return;
      // Keyboard edits have no pointerup; each repeat restarts the idle timer.
      windows[index][side] = nice(next); onWindows(clone(windows), false);
      spectrum.querySelector(`[data-window="${index}"][data-side="${side}"]`)?.focus();
    });
    async function fetchTrace() {
      if (!box.isConnected) return;
      pointPending = false;
      const serial = ++sequence; controller?.abort();
      const current = controller = new AbortController(), requestedDraft = draftWindows;
      try {
        const response = await fetch(`/api/nodes/${encodeURIComponent(node.node_id)}/spectrum`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(draftWindows === null ? indices : {indices,primary_windows:draftWindows}), signal: current.signal });
        const next = await response.json(); if (!response.ok) throw new Error(next.detail || response.statusText);
        if (serial !== sequence || !box.isConnected) return;
        if ((requestedDraft === null) !== (draftWindows === null)) return;
        data = next; previewPending = draftWindows !== requestedDraft;
        // Keep a newer pointer position while an older request was in flight.
        if (!pointDrag && !pointPending) { indices = { ...next.indices }; positions.set(positionKey, { ...indices }); }
        prepareAxes(); drawImage(); drawControls(); drawSpectrum(); scheduleSizes();
        showStatus((next.warnings || []).join('；'));
        onLayout();
      } catch (error) {
        if (error.name !== 'AbortError' && serial === sequence && box.isConnected) {
          showStatus('局部谱读取失败：' + error.message);
          if (!data) resetResidualPane(fitView, '未能读取局部谱，暂无残差。');
        }
      }
      finally {
        if (controller === current) { controller = null; if (pointPending) reloadPoint(); }
      }
    }
    function scheduleTrace(delay) { timer = setTimeout(() => { timer = null; fetchTrace(); }, delay); }
    function reloadPoint() {
      // Throttle, not debounce: keep responses flowing during continuous movement.
      // A slow request finishes first; then sample only the newest selected point.
      pointPending = true;
      if (!timer && !controller && box.isConnected) scheduleTrace(70);
    }
    function reload(delay = 0) { clearTimeout(timer); pointPending = false; ++sequence; scheduleTrace(delay); }
    box.updateNode = (updated, keepWindows = false) => { fromFitStart = !!updated.params_values?.display_from_fit_start; if (!drag && !keepWindows) windows = clone(updated.window_editor?.primary); reload(); };
    box.setWindows = values => { windows = clone(values); drawSpectrum(); };
    box.previewWindows = values => { windows = clone(values); draftWindows = clone(values); previewPending = true; drawSpectrum(); reloadPoint(); };
    box.clearPreviewWindows = () => { draftWindows = null; reload(); };
    box.refresh = reload;
    let sizeTimer, sizeController, measuredQuery;
    function scheduleSizes() {
      if (!node.can_export || !node.linked_figures?.length) return;
      const format = document.getElementById("export-image-format").value;
      const query = new URLSearchParams({format, indices:JSON.stringify(data?.indices || {})});
      if (measuredQuery === String(query)) return;
      measuredQuery = String(query); clearTimeout(sizeTimer); sizeController?.abort();
      sizeController = new AbortController();
      const {signal} = sizeController;
      const sizes = [...box.querySelectorAll('.linked-export [data-target="image"] .export-size')];
      for (const el of sizes) el.textContent = "测量中";
      sizeTimer = setTimeout(async () => {
        for (const el of sizes) {
          const slot = el.closest('.linked-export').dataset.slotId;
          try {
            const r = await fetch(`/api/nodes/${encodeURIComponent(node.node_id)}/figures/${encodeURIComponent(slot)}/image-size?${query}`, {signal});
            if (!r.ok) throw Error();
            const n = (await r.json()).bytes;
            if (!signal.aborted) el.textContent = byteSize(n);
          } catch (_) { if (!signal.aborted) el.textContent = "未测量"; }
        }
      }, 400);
    }
    box.addEventListener('measure-export',scheduleSizes);
    box.exportIndices = () => data?.indices || {};
    box.dispose = () => { clearTimeout(sizeTimer); sizeController?.abort(); endPoint(); clearTimeout(timer); ++sequence; pointPending=false; controller?.abort(); };
    // Scheduled after the card is attached; detached cards cannot issue requests.
    resetResidualPane(fitView, '正在读取局部谱…');
    reload(); return box;
  }
  root.SpectrumView = { create };
})(typeof window === 'undefined' ? globalThis : window);
