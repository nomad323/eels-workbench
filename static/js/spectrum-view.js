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
  // Find uncovered portions without changing the order or bounds of saved intervals.
  function gaps([lo, hi], ranges) {
    const open = [];
    for (const [a,b] of [...ranges].sort((p,q) => p[0]-q[0])) {
      if (a > lo) open.push([lo, Math.min(a, hi)]);
      lo = Math.max(lo,b);
      if (lo >= hi) break;
    }
    if (lo < hi) open.push([lo,hi]);
    return open.filter(([a,b]) => a < b);
  }
  const widest = ranges => ranges.reduce((best,pair) => !best || pair[1]-pair[0] > best[1]-best[0] ? pair : best, null);
  const inset = ([a,b]) => [a+(b-a)/4, b-(b-a)/4];
  const intersect = (ranges, lo, hi) => ranges.map(([a,b]) => [Math.max(a,lo),Math.min(b,hi)]).filter(([a,b]) => a<b);
  const number = value => value === 0 ? '0' : Math.abs(value) >= 1e4 || Math.abs(value) < .001 ? value.toExponential(1) : String(Number(value.toPrecision(5)));
  // Leave a fixed gutter for signed scientific ticks (e.g. -1.0e-105).
  // Widen both viewBoxes to the left without moving the aligned energy axes or drag targets.
  const spectrumLeft = -52;
  const spectrumViewBox = height => `${spectrumLeft} 0 ${640 - spectrumLeft} ${height}`;
  const verticalLabel = (x, y) => ({transform:`rotate(-90 ${x} ${y})`, class:'plot-y-label'});
  const {extent, limits, ticks} = PlotViewport;
  function create(node, onWindows, toolbar, pointPriority = () => {}, state = {}, onLayout = () => {}, onCandidates = () => {}, onDisplayRanges = () => {}, overview = null) {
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
    const rangeHit = '[data-window], [data-display-range]', markerHit = '.spectrum-point-marker';
    const drawnAxes = new Map(), defaultRanges = new WeakMap();
    let marking = false;
    const accept = e => e.ctrlKey || (!marking && !e.target.closest(`${rangeHit}, ${markerHit}`));
    const rawView = PlotViewport.attach(spectrum, frame(spectrum), drawSpectrum, {
      state:rawState, accept: e => !data?.eq_map && accept(e),
      onRestore:() => { delete rawState.yHome; syncDisplayRanges('spectrum',rawState); },
    });
    const residualView = PlotViewport.attach(residual, frame(residual), drawSpectrum, {
      state:residualState, accept, onRestore:() => { delete residualState.yHome; syncDisplayRanges('residual',residualState); },
    });
    const rawCrop = PlotViewport.cropControl(rawView, '原谱'), residualCrop = PlotViewport.cropControl(residualView, '残差');
    mainPane.append(rawCrop); residualPane.append(residualCrop);
    const spectrumBox = el('div','spectrum-panel');
    spectrumBox.append(mainPane, residualPane);
    const rawTop = 33, rawBottom = 290;
    plots.append(imageBox, spectrumBox);
    if (overview) {
      plots.classList.add('with-eq-overview'); plots.appendChild(overview);
    }
    for (const fig of node.linked_figures || []) {
      const host = fig.slot_id === 'linked_haadf' ? imageBox : fig.slot_id === 'linked_residual' ? residualPane : mainPane;
      host.classList.add('linked-export'); host.dataset.slotId = fig.slot_id;
      host.appendChild(toolbar(fig));
    }
    const status = el('p', 'spectrum-status', '正在读取局部谱…'); status.setAttribute('role', 'status');
    function showStatus(message = '') {
      status.textContent = message;
      header.hidden = !box.dataset.zoom && !message && !controls.childElementCount;
    }
    function iconButton(cls, label, ...paths) {
      const button = el('button', `btn ${cls}`);
      button.type = 'button'; button.title = label; button.setAttribute('aria-label', label);
      const icon = sv('svg', {viewBox:'0 0 24 24', fill:'none', stroke:'currentColor',
        'stroke-width':1.7, 'stroke-linecap':'round', 'stroke-linejoin':'round', 'aria-hidden':'true'});
      icon.append(...paths.map(d => sv('path',{d}))); button.append(icon);
      return button;
    }
    const zoomTools = el('div', 'spectrum-zoom-tools'); zoomTools.hidden = true;
    const addDisplay = iconButton('add-display-range', '增加显示区间',
      'M6 7a3 3 0 1 1 0-6 3 3 0 0 1 0 6Zm0 16a3 3 0 1 1 0-6 3 3 0 0 1 0 6ZM8 6l13 14M8 18 21 4');
    const addFit = iconButton('add-fit-range', '增加拟合区间', 'M3 3v18h18M6 17c3 0 4-11 8-11s4 6 7 6', 'M10 5v14m8-14v14');
    const removeRange = iconButton('remove-plot-range', '删除选中区间', 'M4 6h16m-11 0V3h6v3m3 0-1 15H7L6 6m4 4v7m4-7v7');
    const markButton = iconButton('mark-spectrum-point', '标记曲线点', 'M15 7a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM12 13v1m0 3v1m0 3v1');
    markButton.title = '点击图内标记附近的有效采样点；选中圆点后可拖动或删除';
    function setMarking(active) {
      marking = active;
      markButton.setAttribute('aria-pressed', String(active));
      box.toggleAttribute('data-marking', active);
    }
    setMarking(false); markButton.onclick = () => setMarking(!marking);
    const closeZoom = iconButton('close-plot-zoom', '关闭放大（Esc）', 'm6 6 12 12M18 6 6 18');
    addDisplay.hidden = addFit.hidden = removeRange.hidden = markButton.hidden = true;
    zoomTools.append(addDisplay, addFit, removeRange, markButton, closeZoom);
    header.append(controls, status, zoomTools);
    box.append(header, plots);
    let zoomSource = null;
    function selectPane(type) {
      if (!box.dataset.zoom) return;
      box.dataset.editPane = state.zoomPane = type === 'residual' && !residualPane.hidden ? 'residual' : 'spectrum';
      addDisplay.title = `增加${state.zoomPane === 'residual' ? '残差' : '原谱'}显示区间`;
      addDisplay.setAttribute('aria-label', addDisplay.title);
    }
    box.openZoom = type => {
      zoomSource = type === 'image' ? image : type === 'residual' ? residual : spectrum;
      box.dataset.zoom = type; box.setAttribute('role', 'dialog');
      box.setAttribute('aria-modal', 'true'); box.setAttribute('aria-label', '放大图精细调节');
      zoomTools.hidden = false; selectPane(state.zoomPane ?? type);
      for (const plot of [spectrum, residual]) plot.setAttribute('viewBox', spectrumViewBox(340));
      showStatus(status.textContent); drawSpectrum(); closeZoom.focus();
    };
    function endZoom() {
      setMarking(false);
      delete box.dataset.zoom; delete box.dataset.editPane; delete state.zoomPane; delete state.plotSelection;
      box.removeAttribute('role'); box.removeAttribute('aria-modal'); box.removeAttribute('aria-label');
      zoomTools.hidden = true;
      for (const plot of [spectrum, residual]) plot.setAttribute('viewBox', spectrumViewBox(360));
      showStatus(status.textContent); drawSpectrum(); zoomSource?.focus();
    }
    closeZoom.onclick = endZoom;
    addDisplay.onclick = () => insertDisplayRange(state.zoomPane === 'residual' ? residualState : rawState);
    addFit.onclick = insertFitRange;
    removeRange.onclick = () => { if (deleteSelection()) (state.zoomPane === 'residual' ? residual : spectrum).focus(); };
    for (const [plot,type,view] of [[spectrum,'spectrum',rawState],[residual,'residual',residualState]]) {
      let markerDrag, startedOnMarker = false;
      plot.addEventListener('focusin', event => {
        selectPane(type);
        if (event.target.closest(markerHit)) chooseMarker(type);
        else chooseHit(type,event.target.closest(rangeHit));
      });
      plot.addEventListener('pointerdown', event => {
        selectPane(type);
        startedOnMarker = Boolean(event.target.closest(markerHit));
        if (!startedOnMarker || event.ctrlKey || event.button !== 0 || !event.isPrimary) return;
        setMarking(false); chooseMarker(type);
        const x = point(event,plot).x;
        markerDrag = {id:event.pointerId, x:event.clientX, offset:view.markedEnergy-energy(x,view), moved:false};
        event.preventDefault(); plot.focus({preventScroll:true}); plot.setPointerCapture(event.pointerId);
      });
      function moveMarker(event) {
        if (markerDrag?.id !== event.pointerId || !box.dataset.zoom) return;
        const axis = drawnAxes.get(plot), p = point(event,plot);
        if (!axis || !inFrame(p)) return;
        if (!markerDrag.moved && Math.abs(event.clientX-markerDrag.x)<3) return;
        markerDrag.moved = true;
        const next = nearestMarkerEnergy(axis, energy(p.x,view)+markerDrag.offset);
        if (next === undefined || next === view.markedEnergy) return;
        view.markedEnergy = next; drawMarker(axis);
      }
      plot.addEventListener('pointermove', moveMarker);
      plot.addEventListener('pointerup', event => {
        if (markerDrag?.id !== event.pointerId) return;
        moveMarker(event); markerDrag = null;
        plot.querySelector(markerHit)?.focus({preventScroll:true});
      });
      for (const event of ['pointercancel','lostpointercapture']) plot.addEventListener(event, e => {
        if (markerDrag?.id === e.pointerId) markerDrag = null;
      });
      plot.addEventListener('click', event => {
        if (startedOnMarker || !box.dataset.zoom || !drawnAxes.has(plot)) return;
        const p = point(event,plot);
        if (!inFrame(p)) return;
        const value = energy(p.x,view);
        if (marking) {
          if (!event.ctrlKey) placeMarker(type,drawnAxes.get(plot),value);
        } else if (!addDisplay.hidden && !document.elementFromPoint(event.clientX,event.clientY)?.closest(rangeHit)) {
          chooseRange(type,true,displayRanges(view).findIndex(([a,b]) => a<=value && value<=b));
        }
      });
      plot.addEventListener('dblclick', event => {
        if (startedOnMarker) event.stopImmediatePropagation();
      });
    }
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
      if (event.key === 'Delete' && event.target.closest('svg, .remove-plot-range') && deleteSelection()) {
        event.preventDefault(); event.stopPropagation();
      }
      if (event.key === 'Tab') {
        const items = [...box.querySelectorAll('button, input, [tabindex="0"]')].filter(n => n.getClientRects().length);
        const index = items.indexOf(document.activeElement);
        if (event.shiftKey && index <= 0) { event.preventDefault(); items.at(-1)?.focus(); }
        else if (!event.shiftKey && index === items.length - 1) { event.preventDefault(); items[0]?.focus(); }
      }
    });
    const positionKey = JSON.stringify([node.node_id, node.dataset?.group_key, node.shape]);
    const pendingWindows = fitView && !node.fit_input_only && node.pending && node.params_values?.window_mode === 'manual';
    let data, indices = positions.get(positionKey) || {}, windows = pendingWindows
      ? FitWindowUI.parse(node.params_values.primary_windows) : clone(node.window_editor?.primary);
    let draftWindows = pendingWindows ? clone(windows) : null, previewPending = !!pendingWindows;
    let drag = null, pointDrag = false, pointPending = false, sequence = 0, timer = null, controller, axisSignature = '';
    let candidateRequest, candidateNote = '';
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
    const cropToFitStart = n => !n.fit_input_only && !!(n.published_from_fit_start ?? n.params_values?.display_from_fit_start);
    let measured, fromFitStart = cropToFitStart(node);
    // Use the published candidate, not a draft or the local point's fit status.
    let automaticWindows = node.window_editor?.mode === 'auto' ? clone(node.window_editor.primary) : [];
    let regions = node.window_editor || {};
    const colors = {protect_windows:'#ea850b', quiet_windows:'#059669', upper_windows:'#9333ea'};
    function prepareAxes() {
      if (data.eq_map) { rawCrop.hidden = true; return; }
      measured = extent(data.x);
      const signature = JSON.stringify([measured, data.energy_unit, data.x.length]);
      if (signature !== state.calibration) {
        state.calibration = signature;
        for (const view of [rawState,residualState]) {
          Object.assign(view.x,{center:.5,percent:100,crop:null}); Object.assign(view.y,{center:.5,percent:100});
          delete view.yHome; delete view.displayRanges; delete view.markedEnergy;
        }
        delete state.domain;
      }
      // A newly published auto window may start left of a previous fit's home.
      // A point response (e.g. outside a q selection) or manual drag must not
      // change that home. Explicit pan/zoom and crop remain independent.
      const autoStart = automaticWindows.length ? Math.max(measured[0], Math.min(...automaticWindows.map(([a]) => a))) : null;
      if (!state.domain || state.fromFitStart !== fromFitStart) {
        const lo = (fromFitStart ? autoStart : null) ?? data.display?.lo ?? measured[0], hi = data.display?.hi ?? measured[1];
        const halfBin = (data.display?.channel_step || 1)/2;
        state.domain = hi > lo ? [lo,hi] : measured[0] === measured[1]
          ? [measured[0]-halfBin,measured[1]+halfBin] : measured;
        state.fromFitStart = fromFitStart;
      } else if (fromFitStart && autoStart !== null && autoStart < state.domain[0]) {
        state.domain = [autoStart, state.domain[1]];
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
      text(residual,333,box.dataset.zoom ? 11 : 17,'局部 EELS · 有符号残差',{'font-weight':'bold',class:'plot-title'});
      if (message) text(residual,333,160,message,{class:'residual-notice'});
    }
    const displayHome = view => view.x.crop || state.domain;
    const measuredCurve = view => data.curves[view === residualState ? '残差' : '原始谱'] || [];
    function displayRanges(view) {
      if (view.displayRanges) return view.displayRanges;
      const home = displayHome(view), cached = defaultRanges.get(view);
      if (cached?.data === data && cached.home === home) return cached.ranges;
      const log = view === rawState && data.display?.scale === 'log';
      let lo = Infinity, hi = -Infinity;
      measuredCurve(view).forEach((value,i) => {
        const e = data.x[i];
        if (Number.isFinite(value) && (!log || value > 0) && e >= home[0] && e <= home[1]) {
          lo = Math.min(lo,e); hi = Math.max(hi,e);
        }
      });
      // Keep an editable fallback while the trace has fewer than two distinct valid energies.
      const ranges = [lo < hi ? [lo,hi] : home];
      defaultRanges.set(view,{data,home,ranges});
      return ranges;
    }
    function plotSpan(view) {
      if (!box.dataset.zoom || !(measured[0] < measured[1])) return limits(view.x, ...state.domain);
      const [lo,hi] = displayHome(view), pad = (hi-lo)*.03;
      return limits({...view.x,crop:null}, lo-pad, hi+pad);
    }
    const stateFor = pane => pane === 'residual' ? residualState : rawState;
    const plotFor = pane => pane === 'residual' ? residual : spectrum;
    function syncDisplayRanges(pane, view) {
      const valid = data && !data.eq_map && state.domain && measured[0] < measured[1];
      if (pane === 'residual' && overview) {
        // Share actual display crops only, not auto guides or viewport pan/zoom.
        const crop = valid && view.x.crop, ranges = valid && view.displayRanges;
        const selected = crop ? ranges ? intersect(ranges,...crop) : [crop] : ranges || null;
        overview.setEnergyRanges(selected,valid ? data.energy_unit : null);
      }
      if (valid) onDisplayRanges(pane,clone(displayRanges(view)));
    }
    function markerSelected(plot) {
      const selected = state.plotSelection;
      return selected?.kind === 'marker' && plotFor(selected.pane) === plot;
    }
    function paintSelection() {
      const selected = state.plotSelection, kind = selected?.kind, plot = plotFor(selected?.pane);
      const active = box.dataset.zoom && selected && (kind === 'marker' ? plot.querySelector(markerHit) :
        !addDisplay.hidden && (kind === 'display' ? displayRanges(stateFor(selected.pane)) : windows)[selected.index]);
      removeRange.hidden = !active;
      if (active) {
        const label = kind === 'marker' ? '删除选中标记点' : kind === 'display' ? '删除选中显示区间' : '删除选中拟合区间';
        removeRange.title = `${label}（Delete）`; removeRange.setAttribute('aria-label',label);
      }
      for (const pane of [spectrum,residual]) pane.querySelector(markerHit)?.setAttribute('aria-pressed',String(markerSelected(pane)));
      box.querySelectorAll(rangeHit).forEach(handle => handle.classList.toggle('selected-plot-range', Boolean(active &&
        kind !== 'marker' && plot.contains(handle) &&
        Number(kind === 'display' ? handle.dataset.displayRange : handle.dataset.window) === selected.index)));
    }
    function chooseMarker(pane) {
      state.plotSelection = {pane,kind:'marker'}; paintSelection();
    }
    function chooseRange(pane, display, index) {
      if (!box.dataset.zoom) return;
      if (index < 0) delete state.plotSelection;
      else state.plotSelection = {pane,kind:display ? 'display' : 'fit',index};
      paintSelection();
    }
    function chooseHit(pane,target) {
      if (!target) return;
      const display = target.dataset.displayRange !== undefined;
      chooseRange(pane,display,Number(display ? target.dataset.displayRange : target.dataset.window));
    }
    function setDisplayRanges(pane, ranges) {
      if (!data || data.eq_map || !(measured[0] < measured[1])) return false;
      const sorted = clone(ranges).sort((p,q) => p[0]-q[0]);
      if (sorted.some(([a,b],i) => !(a >= measured[0] && b <= measured[1] && a < b) || (i && a < sorted[i-1][1]))) return false;
      const view = stateFor(pane);
      if (sorted.length) view.displayRanges = sorted;
      else delete view.displayRanges;
      if (state.plotSelection?.kind === 'display' && state.plotSelection.pane === pane) delete state.plotSelection;
      drawSpectrum(); syncDisplayRanges(pane,view); return true;
    }
    function deleteSelection() {
      const picked = state.plotSelection;
      if (!box.dataset.zoom || !picked) return false;
      const {pane,kind,index} = picked;
      if (kind === 'marker') {
        const plot = plotFor(pane), marker = plot.querySelector(markerHit);
        if (!marker) return false;
        delete stateFor(pane).markedEnergy; delete state.plotSelection;
        marker.remove(); paintSelection(); plot.focus({preventScroll:true}); return true;
      }
      if (addDisplay.hidden) return false;
      const display = kind === 'display';
      const ranges = clone(display ? displayRanges(stateFor(pane)) : windows);
      if (!ranges[index]) return false;
      ranges.splice(index,1); delete state.plotSelection;
      if (display) return setDisplayRanges(pane,ranges);
      windows = ranges; drawSpectrum(); onWindows(clone(windows), false, true); return true;
    }
    function insertDisplayRange(view) {
      if (addDisplay.hidden || !box.dataset.zoom) return;
      const [lo,hi] = plotSpan(view);
      const [a,b] = view.x.crop || measured;
      const domain = [Math.max(lo,a), Math.min(hi,b)];
      if (domain[0] >= domain[1]) return;
      const ranges = clone(displayRanges(view));
      const gap = widest(gaps(domain, ranges));
      if (gap) ranges.push(inset(gap));
      else {
        // When everything is visible, separate the current interval into two
        // editable ranges, leaving a small gap at the center of the view.
        const [a,b] = domain;
        const index = ranges.findIndex(([l,r]) => l<=a && r>=b);
        if (index < 0) return;
        const [l,r] = ranges[index];
        ranges.splice(index,1,[l,a+.45*(b-a)],[a+.55*(b-a),r]);
      }
      setDisplayRanges(view === residualState ? 'residual' : 'spectrum',ranges);
    }
    function insertFitRange() {
      if (addFit.hidden || !box.dataset.zoom) return;
      const [lo,hi] = plotSpan(rawState);
      const positiveOnly = node.block_id === 'zlp_power' || node.block_id === 'powerlaw_background' ||
        (node.block_id === 'zlp_fit' && node.params_values?.fit_model === 'power');
      const min = positiveOnly ? Number.MIN_VALUE : measured[0];
      const visible = intersect(displayRanges(rawState), Math.max(lo, measured[0], min), Math.min(hi, measured[1]));
      const room = widest(visible.flatMap(pair => gaps(pair, windows))) || widest(visible);
      if (!room) return;
      const pair = inset(room);
      if (pair[0] >= pair[1]) return;
      windows.push(pair); chooseRange('spectrum',false,windows.length-1); drawSpectrum(); onWindows(clone(windows), false, true);
    }
    function rangeHandle(layer, axis, pair, index, side, display, factor, unit) {
      const {px,lo,hi} = axis;
      if (pair[side] < lo || pair[side] > hi) return;
      const x = px(pair[side]), kind = display ? 'display-range' : 'fit-window';
      // If both kinds of handle coincide, keep the upper half available for the fit.
      const hitTop = display && axis.target === spectrum && windows.some(p => p.some(v => Math.abs(px(v)-x)<8))
        ? (rawTop+rawBottom)/2 : rawTop;
      layer.append(sv('rect', {x:display ? Math.max(48, Math.min(610, x-4)) : x-4, y:hitTop, width:8, height:rawBottom-hitTop,
        class:`${kind}-handle`, [display ? 'data-display-range' : 'data-window']:index, 'data-side':side,
        fill:'transparent', tabindex:0, role:'slider', 'aria-label':`${display ? '显示' : '拟合'}区间 ${index+1} ${side?'终点':'起点'} (${unit})`,
        'aria-valuemin':Math.min(measured[0],pair[side])*factor,'aria-valuemax':Math.max(measured[1],pair[side])*factor,'aria-valuenow':pair[side]*factor}),
      sv('line', {x1:x,x2:x,y1:rawTop,y2:rawBottom,class:`${kind}-boundary`,stroke:display?'#0f766e':'#2563eb',
        'stroke-width':1,'stroke-dasharray':display?'4 3':'none','vector-effect':'non-scaling-stroke','pointer-events':'none'}));
      if (box.dataset.zoom) {
        const step = FitWindowUI.channelStep(node.energy_axis, unit, data.x, factor);
        const label = FitWindowUI.shortPair(pair.map(value => value*factor),step)[side];
        axis.labels.push({x,display,label:`${label} ${unit}`});
      }
    }
    function drawRangeLabels(axis) {
      // Separate the two kinds of range, and nudge close labels apart within each row.
      for (const display of [false,true]) {
        const y = display ? 30 : 21, color = display ? '#0f766e' : '#1d4ed8';
        const labels = axis.labels.filter(label => label.display === display).sort((a,b)=>a.x-b.x);
        const items = labels.map(({x,label}) => ({x, ink:text(axis.target,x,y,label,{
          class:display ? 'display-range-label' : 'fit-window-label', fill:color,
        })}));
        const halves = items.map(({ink})=>ink.getComputedTextLength()/2+2);
        let right = 634;
        const centers = [];
        for (let i = items.length-1; i >= 0; i--) {
          centers[i] = Math.min(items[i].x, right-halves[i]); right = centers[i]-halves[i];
        }
        let left = 30;
        items.forEach(({x,ink},i) => {
          const center = Math.max(centers[i],left+halves[i]); left = center+halves[i];
          if (left > 640) { ink.remove(); return; }
          ink.setAttribute('x',center);
          if (Math.abs(center-x)>3) axis.target.appendChild(sv('line',{x1:center,y1:y+1,x2:x,y2:y+3,
            stroke:color,'stroke-width':.65,'pointer-events':'none'}));
        });
      }
    }
    const inFrame = ({x,y}) => x >= 48 && x <= 618 && y >= rawTop && y <= rawBottom;
    function readout(value) {
      const factor = data.energy_unit === 'eV' ? 1000 : 1;
      const unit = factor === 1000 ? 'meV' : data.energy_unit;
      return `${Number((value*factor).toPrecision(7))} ${unit}`;
    }
    function markerPosition(axis, e, value) {
      if (!Number.isFinite(value) || !axis.shown.some(([lo,hi]) => lo<=e && e<=hi)) return null;
      const y = axis.py(value);
      return y >= rawTop && y <= rawBottom ? {x:axis.px(e),y} : null;
    }
    function nearestMarkerEnergy(axis, energy) {
      let nearest, distance = Infinity;
      measuredCurve(axis.view).forEach((v,i) => {
        const e = data.x[i], d = Math.abs(e-energy);
        if (d < distance && markerPosition(axis,e,v)) { nearest = e; distance = d; }
      });
      return nearest;
    }
    function placeMarker(pane, axis, energy) {
      const nearest = nearestMarkerEnergy(axis,energy);
      if (nearest === undefined) return;
      axis.view.markedEnergy = nearest;
      setMarking(false); drawMarker(axis); chooseMarker(pane);
      axis.target.querySelector(markerHit)?.focus({preventScroll:true});
    }
    function drawMarker(axis) {
      axis.target.querySelector(markerHit)?.remove();
      const e = axis.view.markedEnergy;
      if (!Number.isFinite(e)) return;
      const p = markerPosition(axis,e,measuredCurve(axis.view)[data.x.indexOf(e)]);
      if (!p) return;
      const {x,y} = p, color = '#b45309';
      // Append last so the point and guide paint over every interval. Only the dot catches the pointer.
      const group = sv('g',{class:'spectrum-point-marker','pointer-events':'none',tabindex:0,role:'button',
        'aria-label':`标记点 ${readout(e)}`,'aria-pressed':String(markerSelected(axis.target))});
      group.append(sv('line',{x1:x,x2:x,y1:y,y2:rawBottom,stroke:color,
        'stroke-dasharray':'4 3','vector-effect':'non-scaling-stroke'}),
        sv('circle',{cx:x,cy:y,r:3.3,fill:color,stroke:'white','stroke-width':1,class:'spectrum-marker-dot'}),
        sv('circle',{cx:x,cy:y,r:8,fill:'transparent','pointer-events':'all',class:'spectrum-marker-hit'}));
      text(group,x+(x>540 ? -6 : 6),Math.max(rawTop+11,y-6),readout(e),{
        'text-anchor':x>540?'end':'start',fill:color,class:'spectrum-marker-label',
      });
      axis.target.appendChild(group);
    }
    function drawSpectrum() {
      if (!data) return;
      const zoom = !!box.dataset.zoom;
      drawnAxes.clear();
      addDisplay.hidden = !!data.eq_map || !(measured?.[0] < measured?.[1]);
      addFit.hidden = addDisplay.hidden || !fitView;
      markButton.hidden = !!data.eq_map;
      spectrum.replaceChildren();
      spectrum.classList.toggle('local-eq-map', !!data.eq_map);
      spectrum.setAttribute('aria-label', data.eq_map ? '局部 E–q 强度图' : '局部 EELS、拟合谱及绝对能量拟合窗');
      if (data.eq_map) { resetResidualPane(false); drawMomentumMap(); paintSelection(); return; }
      const [baseLo,baseHi] = state.domain;
      if (!(baseHi > baseLo)) { resetResidualPane(fitView, '有效能量通道不足，无法显示残差。'); return; }
      const x = data.x;
      const config = data.display || {}, factor = config.x_factor ?? 1, unit = config.energy_unit || data.energy_unit;
      const scale = config.scale || 'linear', curves = data.curves;
      const transform = (value, isResidual = false) => scale === 'asinh' ? Math.asinh(value) : scale === 'log' && !isResidual ? value > 0 ? Math.log10(value) : NaN : value;
      const selected = (values, view) => {
        const [a,b] = view.x.crop || state.domain;
        const ranges = view.displayRanges;
        return (values || []).filter((v,i)=>Number.isFinite(v) && x[i]>=a && x[i]<=b &&
          (!ranges || ranges.some(([lo,hi])=>lo<=x[i] && x[i]<=hi)));
      };
      const residualValues = selected(curves['残差'], residualState), hasFit = curves['拟合谱']?.some(Number.isFinite);
      resetResidualPane(fitView || Object.hasOwn(curves, '残差'), residualValues.length ? '' :
        data.background_skipped || (curves['残差'] ? '当前位置和显示能区内没有有效残差。' :
          data.fit_input_only ? '仅输入预览 · 尚无拟合残差' : '暂无拟合残差，请查看拟合状态。'));
      const title = box.hasAttribute('data-fit-refreshing') ? '局部 EELS · 更新拟合（暂显示上次曲线）' :
        draftWindows !== null && !data.background_skipped ? previewPending ? '局部 EELS · 正在预拟合（未更新下游）' : '局部 EELS · 临时预拟合（未更新下游）' :
        hasFit ? '局部 EELS · 原谱 / 拟合' : outputView ? '局部 EELS · 节点输出谱' : '局部 EELS · 原谱';
      text(spectrum,333,zoom ? 11 : 17,title,{'font-weight':'bold',class:'plot-title'});
      const axis = (target, values, isResidual=false) => {
        const top = rawTop, bottom = rawBottom, view = isResidual ? residualState : rawState;
        const [lo,hi] = plotSpan(view), px = e => 48 + (e-lo)/(hi-lo)*570;
        const clipId = clipPrefix + (isResidual ? '-residual' : '-raw');
        const clipAttr = {'clip-path':`url(#${clipId})`};
        const [dataLo,dataHi] = extent(values);
        let [low,high] = dataLo<=dataHi ? [dataLo,dataHi] : [0,1];
        if(scale!=='log' || isResidual){low=Math.min(0,low);high=Math.max(0,high);}
        const padding=(high-low || Math.abs(high) || 1)*.05;low-=padding;high+=padding;
        if (fitView) {
          const key = JSON.stringify([scale,data.indices,view.x.crop,view.displayRanges,state.domain]);
          const autoY = view.y.center === .5 && view.y.percent === 100;
          // Stable during ordinary fits, but do not clip a wholly displaced residual
          // to an empty pane when the user has not explicitly navigated Y.
          const disjoint = isResidual && autoY && view.yHome && (dataLo>view.yHome.bounds[1] || dataHi<view.yHome.bounds[0]);
          if (dataLo<=dataHi && (view.yHome?.key !== key || disjoint)) view.yHome = {key,bounds:[low,high]};
          if (view.yHome?.key === key) [low,high] = view.yHome.bounds;
        }
        [low, high] = limits(view.y, low, high);
        const py=value=>bottom-(transform(value,isResidual)-low)/(high-low)*(bottom-top);
        for(const value of ticks(low,high)){
          const y=bottom-(value-low)/(high-low)*(bottom-top);
          target.appendChild(sv('path',{d:`M48,${y}H618`,stroke:'#e4e4e7','stroke-width':.7,'pointer-events':'none',class:'plot-grid',...clipAttr}));
          text(target,43,y+3,number(scale==='log'&&!isResidual?10**value:value),{'text-anchor':'end',class:'plot-y-tick'});
        }
        for(const value of ticks(lo,hi)){
          // Keep energy ticks aligned, without apparent continuations of the fit handles in the residual.
          const tick = isResidual ? `M${px(value)},${bottom}v3` : `M${px(value)},${top}V${bottom}`;
          target.appendChild(sv('path',{d:tick,stroke:isResidual?'#52525b':'#e4e4e7','stroke-width':.7,'pointer-events':'none',...(!isResidual && clipAttr)}));
          text(target,px(value),bottom+16,number(value*factor),{class:'plot-x-tick'});
        }
        target.appendChild(sv('rect',{x:48,y:top,width:570,height:bottom-top,fill:'transparent',stroke:'#18181b','stroke-width':.8,class:'plot-frame axis-pan-area'}));
        const label=isResidual?(config.residual_label || 'Residual (a.u.)'):(config.y_label || 'Counts / Intensity (a.u.)');
        const yLabelX = spectrumLeft + 18, yMid = (top + bottom) / 2;
        text(target,yLabelX,yMid,label+(scale==='asinh'?' · asinh':''),verticalLabel(yLabelX,yMid));
        const defs = sv('defs'), clip = sv('clipPath', {id:clipId, clipPathUnits:'userSpaceOnUse'});
        // The initial guides do not crop the fit overlay. Only edits change the clip.
        const ranges = view.displayRanges || (zoom && !addDisplay.hidden ? [displayHome(view)] : [[lo,hi]]);
        const crop = view.x.crop;
        const shown = intersect(ranges, Math.max(lo,crop?.[0] ?? lo), Math.min(hi,crop?.[1] ?? hi));
        for (const [a,b] of shown) clip.appendChild(sv('rect', {x:px(a), y:top, width:px(b)-px(a), height:bottom-top}));
        defs.appendChild(clip); target.appendChild(defs);
        text(target,333,bottom+35,config.x_label || `能量损失 ΔE (${unit})`,{class:'plot-x-label'});
        const result = {px, py, lo, hi, clipId, target, top, view, entries:[], labels:[], shown};
        drawnAxes.set(target,result); return result;
      };
      // Independent SVGs and clips isolate fit overlays from signed residuals.
      // Keep the measured ZLP as the reference; model extrapolation must not flatten it.
      const rawValues=selected(curves['原始谱'],rawState).map(v=>transform(v));
      const rawAxis=axis(spectrum,rawValues);
      const {px,lo,hi} = rawAxis;
      const residualAxis=residualPane.hidden?null:axis(residual,residualValues.map(v=>transform(v,true)),true);
      const notice = residual.querySelector('.residual-notice'); if (notice) residual.append(notice);
      const windowLayer = sv('g', {'clip-path':`url(#${rawAxis.clipId})`});
      spectrum.appendChild(windowLayer);
      for (const [i, pair] of windows.entries()) {
        if (!pair.every(Number.isFinite)) continue;
        const a=Math.max(lo,pair[0]),b=Math.min(hi,pair[1]);if(a>=b)continue;
        windowLayer.appendChild(sv('rect',{x:px(a),y:rawTop,width:px(b)-px(a),height:rawBottom-rawTop,class:'fit-window-band','data-window':i,'data-side':'move',fill:'#3b82f628'}));
        for (const side of [0,1]) {
          if (!rawAxis.shown.some(([l,r]) => l<=pair[side] && pair[side]<=r)) continue;
          rangeHandle(windowLayer, rawAxis, pair, i, side, false, factor, unit);
        }
        if (!zoom) {
          const step = FitWindowUI.channelStep(node.energy_axis, unit, x, factor);
          const bounds = FitWindowUI.shortPair(pair.map(value => value * factor), step);
          text(spectrum,px(a)+4,28,`${bounds.join('–')} ${unit}`,{'text-anchor':'start',class:'fit-window-label'});
        }
      }
      // A window drag leaves auto mode. The backend uses only explicit
      // protection in the draft, not the previous automatic suggestions.
      const protection = draftWindows !== null && node.block_id === 'zlp_fit'
        ? FitWindowUI.parse(node.params_values?.protect_windows) : regions.protected;
      for (const [kind, areas] of [['protect_windows', protection], ['quiet_windows', regions.quiet], ['upper_windows', regions.upper]]) {
        for (const [left, right] of areas || []) {
          const a = Math.max(lo, left), b = Math.min(hi, right);
          if (b <= a) continue;
          windowLayer.appendChild(sv('rect', {x:px(a), y:rawTop, width:px(b)-px(a), height:rawBottom-rawTop,
            'data-region':kind, fill:colors[kind], 'fill-opacity':.22, stroke:colors[kind], 'pointer-events':'none'}));
        }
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
      if (zoom) for (const axis of drawnAxes.values()) {
        if (!addDisplay.hidden) {
          const layer = sv('g', {class:'display-range-layer'}); axis.target.appendChild(layer);
          for (const [i,pair] of displayRanges(axis.view).entries()) {
            for (const side of [0,1]) rangeHandle(layer, axis, pair, i, side, true, factor, unit);
          }
        }
        drawRangeLabels(axis); drawMarker(axis);
      }
      paintSelection();
    }
    const channelStep = () => data.display?.channel_step || Math.abs(data.x[1] - data.x[0]);
    const energy = (x, view) => { const [a,b] = plotSpan(view); return a+(x-48)/570*(b-a); };
    // One-shot annotation. Do not send provisional brush coordinates to the fit worker.
    let cancelBrush;
    box.pickRegion = (button, kind, commit) => {
      const active = button.getAttribute('aria-pressed') === 'true';
      cancelBrush?.();
      if (active || !data || !drawnAxes.get(spectrum)) return;
      const controller = new AbortController(), options = {capture:true, signal:controller.signal};
      const band = sv('rect', {y:rawTop, height:rawBottom-rawTop, 'pointer-events':'none', fill:colors[kind], opacity:.35});
      let start, pointer;
      button.setAttribute('aria-pressed','true'); button.textContent = '拖选原谱 · 取消';
      spectrum.classList.add('region-brush');
      cancelBrush = () => {
        controller.abort(); band.remove(); spectrum.classList.remove('region-brush');
        button.setAttribute('aria-pressed','false'); button.textContent = '图上框选'; cancelBrush = null;
      };
      spectrum.addEventListener('pointerdown', event => {
        const p = point(event,spectrum);
        if (event.button || !event.isPrimary || !inFrame(p)) return;
        event.preventDefault(); event.stopImmediatePropagation();
        pointer = event.pointerId; start = p.x;
        spectrum.setPointerCapture(pointer); spectrum.append(band);
      }, options);
      const endX = event => Math.min(618,Math.max(48,point(event,spectrum).x));
      spectrum.addEventListener('pointermove', event => {
        if (pointer !== event.pointerId) return;
        const x = endX(event);
        band.setAttribute('x',Math.min(x,start)); band.setAttribute('width',Math.abs(x-start));
      }, options);
      spectrum.addEventListener('pointerup', event => {
        if (pointer !== event.pointerId) return;
        const x = endX(event);
        cancelBrush();
        if (Math.abs(x-start) > 2) commit([energy(start,rawState),energy(x,rawState)].sort((a,b)=>a-b));
      }, options);
      for (const type of ['pointercancel','lostpointercapture']) spectrum.addEventListener(type, cancelBrush, options);
      document.addEventListener('keydown', event => {
        if (event.key === 'Escape') {
          event.stopImmediatePropagation(); cancelBrush();
        }
      }, options);
    };
    function rangeBounds(ranges, index, display) {
      const [a,b] = ranges[index];
      return [display ? ranges[index-1]?.[1] ?? measured[0] : Math.min(measured[0],a),
              display ? ranges[index+1]?.[0] ?? measured[1] : Math.max(measured[1],b)];
    }
    function resized([a,b], side, delta, [lo,hi]) {
      const epsilon = Math.min(channelStep()/100,(b-a)/2);
      if (side === 'move') {
        const d = Math.max(lo-a,Math.min(hi-b,delta));
        return [a+d,b+d];
      }
      return side === '0' ? [Math.max(lo,Math.min(b-epsilon,a+delta)),b] : [a,Math.min(hi,Math.max(a+epsilon,b+delta))];
    }
    for (const [plot,view,pane] of [[spectrum,rawState,'spectrum'],[residual,residualState,'residual']]) {
      const applyRange = (ranges, index, pair, display, dragging) => {
        if (pair[0] === ranges[index][0] && pair[1] === ranges[index][1]) return false;
        if (display) view.displayRanges = clone(ranges);
        (display ? view.displayRanges : windows)[index] = pair;
        drawSpectrum();
        if (display) syncDisplayRanges(pane,view);
        else onWindows(clone(windows), dragging);
        return true;
      };
      plot.addEventListener('pointerdown', event => {
        const target = event.target.closest(rangeHit);
        if (!target || drag || marking || event.button !== 0 || event.ctrlKey || !event.isPrimary) return;
        const {x} = point(event,plot), start = energy(x,view), display = target.dataset.displayRange !== undefined;
        const ranges = display ? displayRanges(view) : windows;
        const inside = event.shiftKey && !display ? ranges.findIndex(([a,b]) => a<=start && start<=b) : -1;
        const index = inside>=0 ? inside : Number(display ? target.dataset.displayRange : target.dataset.window);
        chooseRange(pane,display,index);
        drag = {id:event.pointerId, plot, index, display, side:event.shiftKey?'move':target.dataset.side, start, x:event.clientX,
          pair:ranges[index].slice(), bounds:rangeBounds(ranges,index,display), moved:false};
        event.preventDefault(); plot.focus({preventScroll:true}); plot.setPointerCapture(event.pointerId);
      });
      function changeRange(event) {
        if (drag?.id !== event.pointerId || drag.plot !== plot) return;
        // Releasing over the other pane only commits the last in-pane edit.
        const p = point(event,plot);
        if (p.x < 48 || p.x > 618 || p.y < rawTop || p.y > rawBottom) return;
        if (!drag.moved && Math.abs(event.clientX-drag.x)<3) return;
        const delta = energy(p.x,view)-drag.start;
        const pair = delta ? resized(drag.pair,drag.side,delta,drag.bounds) : drag.pair;
        const ranges = drag.display ? displayRanges(view) : windows;
        if (applyRange(ranges,drag.index,pair,drag.display,true)) drag.moved = true;
      }
      function endDrag(event) {
        if (drag?.id !== event.pointerId || drag.plot !== plot) return;
        const commit = drag.moved && !drag.display;
        drag = null;
        if (commit) onWindows(clone(windows), false, true);
      }
      plot.addEventListener('pointermove', changeRange);
      plot.addEventListener('pointerup', event => { changeRange(event); endDrag(event); });
      for (const type of ['pointercancel','lostpointercapture']) plot.addEventListener(type, endDrag);
      plot.addEventListener('keydown', event => {
        const target = event.target.closest(rangeHit);
        if (!target || !['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(event.key)) return;
        event.preventDefault();
        const display = target.dataset.displayRange !== undefined, attr = display ? 'display-range' : 'window';
        const index = Number(display ? target.dataset.displayRange : target.dataset.window), side = target.dataset.side;
        const ranges = display ? displayRanges(view) : windows;
        const delta = (['ArrowUp','ArrowRight'].includes(event.key) ? 1 : -1)*channelStep();
        const pair = resized(ranges[index],side,delta,rangeBounds(ranges,index,display));
        if (applyRange(ranges,index,pair,display,false)) plot.querySelector(`[data-${attr}="${index}"][data-side="${side}"]`)?.focus();
      });
    }
    function showTraceStatus() {
      showStatus([...new Set([data.background_skipped, candidateNote, ...(data.warnings || [])].filter(Boolean))].join('；'));
    }
    async function fetchCandidates() {
      if (!node.fit_input_only || candidateRequest || draftWindows !== null) return;
      candidateRequest = new AbortController();
      try {
        const response = await fetch(`/api/nodes/${encodeURIComponent(node.node_id)}/fit-windows`, {signal:candidateRequest.signal});
        const candidate = await response.json();
        if (!response.ok) throw Error(candidate.detail || response.statusText);
        if (!box.isConnected || draftWindows !== null) return;
        candidateNote = candidate.reason || '';
        regions = candidate;
        windows = clone(candidate.primary); drawSpectrum(); onCandidates(clone(windows));
      } catch (error) {
        if (error.name === 'AbortError' || !box.isConnected || draftWindows !== null) return;
        candidateNote = '拟合窗未能读取：' + error.message;
      }
      showTraceStatus();
      onLayout(false);
    }
    function drawTrace(first) {
      prepareAxes(); drawImage(); drawControls(); drawSpectrum();
      if (data.eq_overview) overview?.setOverview(data.eq_overview);
      syncDisplayRanges('spectrum',rawState); syncDisplayRanges('residual',residualState);
      showTraceStatus(); box.dataset.ready = ''; onLayout(first);
    }
    box.snapshotFitTrace = () => fitView && data && !data.eq_map && JSON.stringify(indices) === JSON.stringify(data.indices)
      ? {data,positionKey} : null;
    box.carryFitTrace = previous => {
      if (!fitView || data) return;
      const trace = previous.data;
      // The initial preview has no output shape. It can keep its point only if
      // the first result has the same named grid (no trimmed dimensions).
      const sizes = {E:trace.x.length,...Object.fromEntries(trace.axes.map(a => [a.name,a.size]))};
      const sameInputGrid = trace.fit_input_only && node.axes?.length === Object.keys(sizes).length &&
        node.axes.every((a,i) => sizes[a] === node.shape[i]);
      if (previous.positionKey !== positionKey && !sameInputGrid) return;
      data = trace; indices = {...trace.indices};
      box.dataset.fitRefreshing = '';
      drawTrace(false);
    };
    async function fetchTrace() {
      if (!box.isConnected) return;
      pointPending = false;
      const serial = ++sequence; controller?.abort();
      const current = controller = new AbortController(), requestedDraft = draftWindows;
      try {
        const request = overview || requestedDraft !== null ? {indices} : indices;
        if (requestedDraft !== null) request.primary_windows = requestedDraft;
        if (overview) request.overview_key = data?.overview_key ?? null;
        const response = await fetch(`/api/nodes/${encodeURIComponent(node.node_id)}/spectrum`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request), signal: current.signal });
        const next = await response.json(); if (!response.ok) throw new Error(next.detail || response.statusText);
        if (serial !== sequence || !box.isConnected) return;
        if ((requestedDraft === null) !== (draftWindows === null)) return;
        const first = !data;
        if (next.overview_key && next.overview_key === data?.overview_key && !next.eq_overview) next.eq_overview = data.eq_overview;
        data = next; previewPending = draftWindows !== requestedDraft;
        // Keep a newer pointer position while an older request was in flight.
        if (!pointDrag && !pointPending) { indices = { ...next.indices }; positions.set(positionKey, { ...indices }); }
        delete box.dataset.fitRefreshing;
        drawTrace(first); scheduleSizes();
        if (first) fetchCandidates();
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
    box.updateNode = (updated, keepWindows = false) => {
      regions = updated.window_editor || {};
      fromFitStart = cropToFitStart(updated);
      automaticWindows = updated.window_editor?.mode === 'auto' ? clone(updated.window_editor.primary) : [];
      if (!drag && !keepWindows) windows = clone(updated.window_editor?.primary);
      reload();
    };
    box.setWindows = values => { windows = clone(values); drawSpectrum(); };
    box.previewWindows = values => {
      // Releasing the pointer commits the last draft; it need not request the same prefit twice.
      if (draftWindows !== null && JSON.stringify(draftWindows) === JSON.stringify(values)) return;
      candidateRequest?.abort(); candidateNote = ''; windows = clone(values); draftWindows = clone(values);
      previewPending = true; drawSpectrum(); reloadPoint();
    };
    box.setDisplayRanges = setDisplayRanges;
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
    box.dispose = () => { cancelBrush?.(); candidateRequest?.abort(); clearTimeout(sizeTimer); sizeController?.abort(); endPoint(); clearTimeout(timer); ++sequence; pointPending=false; controller?.abort(); };
    // Scheduled after the card is attached; detached cards cannot issue requests.
    resetResidualPane(fitView, '正在读取局部谱…');
    reload(); return box;
  }
  root.SpectrumView = { create };
})(typeof window === 'undefined' ? globalThis : window);
