/* Fit-window UI: explicit numeric interval rows and an integrated-spectrum picker.
 * Only support selection is submitted; curves/differences are never scientific input.
 */
(function (root) {
  const text = (tag, cls, value = '') => { const el = document.createElement(tag); el.className = cls; el.textContent = value; return el; };
  function parse(value) {
    if (Array.isArray(value)) return value.map(pair => pair.slice());
    if (!value) return [];
    try { const parsed = JSON.parse(value); if (Array.isArray(parsed)) return parsed; } catch (_) {}
    const number = '[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?';
    const re = new RegExp('^\\s*(' + number + ')\\s*(?:\\.\\.|:|~|～|至|–|—|-)\\s*(' + number + ')\\s*$');
    return String(value).split(/[,，;；\n]+/).filter(Boolean).map(item => { const m = item.match(re); return m ? [Number(m[1]), Number(m[2])] : [null, null]; });
  }
  const format = windows => (windows || []).map(([lo, hi]) => `${lo}–${hi}`).join(', ');
  function channelStep(axis, unit, x, factor) {
    const inMeV = {meV:1, eV:1000};
    if (axis?.channel_step > 0 && Number.isFinite(axis.channel_step)) {
      if (axis.native === unit) return axis.channel_step;
      if (inMeV[axis.native] && inMeV[unit]) return axis.channel_step * inMeV[axis.native] / inMeV[unit];
    }
    return Number.isFinite(x?.[0]) && Number.isFinite(x?.[1]) ? Math.abs(x[1] - x[0]) * factor : null;
  }
  function shortPair(pair, step) {
    const compact = resolution => pair.map(value => {
      if (value == null) return '';
      if (!Number.isFinite(value) || !(resolution > 0) || !Number.isFinite(resolution)) return String(value);
      const power = Math.floor(Math.log10(resolution) + 1e-10);
      if (power < 0) return String(Number(value.toFixed(Math.min(100, -power))));
      const magnitude = 10 ** power;
      return String(Math.sign(value) * Math.round(Math.abs(value) / magnitude) * magnitude);
    });
    const shown = compact(step);
    // Don't make two distinct bounds look identical for a manually entered sub-channel interval.
    if (!pair.every(Number.isFinite) || !(pair[1] > pair[0]) || shown[0] !== shown[1]) return shown;
    const finer = compact(pair[1] - pair[0]);
    return finer[0] !== finer[1] ? finer : pair.map(String);
  }
  function intervals({ value, label, id, onCommit, step, factor = 1, pick = null }) {
    const box = text('div', 'interval-control'); box.id = id;
    box.setAttribute('role', 'group'); box.setAttribute('aria-label', label);
    const rows = text('div', 'interval-rows'); box.appendChild(rows);
    const scale = (v,k) => v == null || k === 1 ? v : Number((v*k).toPrecision(15));
    const originals = new WeakMap();
    function write(row, pair) {
      const full = pair.map(n => scale(n, factor));
      const shown = shortPair(full, step);
      row.querySelectorAll('input').forEach((input, side) => {
        input.value = shown[side];
        input.title = full[side] != null && shown[side] !== String(full[side]) ? String(full[side]) : '';
        originals.set(input, {shown:input.value, raw:pair[side]});
      });
    }
    function read(input) {
      const previous = originals.get(input);
      return input.value === previous.shown && Number.isFinite(previous.raw) ? previous.raw : scale(Number(input.value), 1/factor);
    }
    let committed = JSON.stringify(parse(value));
    function submit(steppedInput, steppedValue) {
      const inputs = Array.from(rows.querySelectorAll('.interval-pair'));
      const values = [];
      for (const row of inputs) {
        const bounds = [...row.querySelectorAll('input')];
        const pair = bounds.map(input => input === steppedInput ? steppedValue : read(input));
        if (bounds.some(input => input.value === '' || !input.validity.valid) || !(pair[0] < pair[1])) {
          row.classList.add('is-invalid'); return;
        }
        row.classList.remove('is-invalid'); values.push(pair);
      }
      // Only edited endpoints are read back from the controls; unchanged ones retain recipe precision.
      inputs.forEach((row, i) => write(row, values[i]));
      const key = JSON.stringify(values);
      if (key !== committed) { committed = key; onCommit(values.length ? values : ''); }
    }
    function add(pair = [null, null]) {
      const item = text('div', 'interval-pair');
      for (let side = 0; side < 2; side++) {
        const input = text('input', 'interval-number'); input.type = 'number'; input.step = 'any'; input.required = true;
        input.placeholder = side ? '终点' : '起点';
        input.setAttribute('aria-label', `${label} 第${rows.childElementCount + 1}段${side ? '终点' : '起点'}`);
        input.addEventListener('blur', () => submit());
        let armed = false;
        input.addEventListener('keydown', event => {
          if (event.key === 'Enter') { event.preventDefault(); armed = true; submit(); }
          if (armed && ['ArrowUp', 'ArrowDown'].includes(event.key) && input.value !== '') {
            event.preventDefault();
            const direction = event.key === 'ArrowUp' ? 1 : -1;
            const next = Number((read(input) + direction * (step || 1) / factor).toPrecision(15));
            input.value = String(scale(next, factor));
            submit(input, next);
          }
        });
        item.appendChild(input); if (!side) item.appendChild(text('span', '', '–'));
      }
      const remove = text('button', 'btn interval-remove', '×'); remove.type = 'button'; remove.setAttribute('aria-label', `删除${label}区间`);
      remove.onclick = () => { item.remove(); submit(); };
      item.appendChild(remove); rows.appendChild(item); write(item, pair);
    }
    box.setValues = values => {
      if (box.contains(document.activeElement)) return; // preserve typed drafts, focus and key-repeat
      const parsed = parse(values), current = [...rows.querySelectorAll('.interval-pair')];
      if (current.length !== parsed.length) { rows.replaceChildren(); parsed.forEach(add); }
      else current.forEach((row, i) => write(row, parsed[i]));
      committed = JSON.stringify(parsed);
    };
    parse(value).forEach(add);
    const addButton = text('button', 'btn interval-add', '＋ 区间'); addButton.type = 'button';
    addButton.onclick = () => { add(); rows.lastChild.querySelector('input').focus(); };
    box.appendChild(addButton);
    if (pick) {
      const select = text('button', 'btn interval-add', '图上框选');
      select.type = 'button'; select.setAttribute('aria-label', '框选' + label);
      select.onclick = () => pick(select, pair => { add(pair); submit(); });
      box.append(select);
    }
    return box;
  }
  function picker(editor, onCommit) {
    const panel = text('details', 'fit-window-editor'); panel.open = editor.mode === 'manual' || editor.mode === 'auto'; panel.dataset.mode = editor.mode;
    panel.appendChild(text('summary', '', '积分谱选窗 · ' + (format(editor.primary) || '待选择') + ' meV'));
    panel.appendChild(text('p', 'window-help', '点击起点、终点可连续选多段；使用后才重算。主谱为有限支持均值，局部缺测仍会报告。'));
    const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 280 142'); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', '积分谱选窗图');
    svg.classList.add('window-pick-plot');
    const x = editor.x || [], y = editor.y || [], finiteX = x.filter(Number.isFinite);
    if (finiteX.length < 2) { panel.appendChild(text('p', 'window-help', editor.reason || '无有效能轴')); return panel; }
    const lo = Math.min(...finiteX), hi = Math.max(...finiteX), px = e => 14 + (e - lo) / (hi - lo) * 252;
    const transformed = y.map(v => v == null ? null : Math.asinh(v));
    const finiteY = transformed.filter(Number.isFinite), lowY = Math.min(0, ...finiteY), highY = Math.max(1, ...finiteY);
    const py = v => 117 - (v - lowY) / (highY - lowY) * 105;
    function rect(a, b, color) { const r = document.createElementNS(ns, 'rect'); r.setAttribute('x', px(a)); r.setAttribute('y', 8); r.setAttribute('width', Math.max(0, px(b) - px(a))); r.setAttribute('height', 112); r.setAttribute('fill', color); svg.appendChild(r); return r; }
    for (const [a, b] of editor.primary || []) rect(Math.max(lo, a), Math.min(hi, b), '#dbeafe');
    const excluded = editor.excluded || [];
    for (let i = 0; i < excluded.length; i++) if (excluded[i]) rect(x[i] - Math.abs(x[1] - x[0]) / 2, x[i] + Math.abs(x[1] - x[0]) / 2, '#fee2e2');
    function curve(values, color, ordinate) {
      const path = document.createElementNS(ns, 'path'); let d = '', previous = false;
      values.forEach((v, i) => { const good = Number.isFinite(v) && Number.isFinite(x[i]); if (good) d += `${previous ? 'L' : 'M'}${px(x[i])},${ordinate(v)} `; previous = good; });
      path.setAttribute('d', d); path.setAttribute('fill', 'none'); path.setAttribute('stroke', color); path.setAttribute('stroke-width', '1.2'); svg.appendChild(path);
    }
    curve(transformed, '#1d4ed8', py);
    for (const [key, color] of [['first_derivative', '#d97706'], ['second_derivative', '#7c3aed']]) {
      const values = editor[key];
      if (values) { const scale = Math.max(1e-12, ...values.filter(Number.isFinite).map(Math.abs)); curve(values, color, v => 65 - v / scale * 45); }
    }
    for (const [value, anchor] of [[lo, 'start'], [hi, 'end']]) {
      const label = document.createElementNS(ns, 'text'); label.setAttribute('x', px(value)); label.setAttribute('y', 137); label.setAttribute('text-anchor', anchor); label.textContent = `${Number(value.toPrecision(6))} meV`; svg.appendChild(label);
    }
    panel.appendChild(svg);
    if (editor.first_derivative) panel.appendChild(text('p', 'window-help', '蓝：asinh积分谱；橙/紫：分别归一显示的一/二阶导数；红区：候选排除区。仅用于选窗，不修改科学谱。'));
    const pending = text('p', 'window-pending', '尚未选择新范围'); panel.appendChild(pending);
    let start = null, windows = [], selectionRects = [];
    svg.addEventListener('click', event => {
      const point = svg.createSVGPoint(); point.x = event.clientX; point.y = event.clientY;
      const local = point.matrixTransform(svg.getScreenCTM().inverse());
      const value = Math.max(lo, Math.min(hi, lo + (local.x - 14) / 252 * (hi - lo)));
      if (start === null) { start = value; pending.textContent = `起点 ${Number(value.toPrecision(6))} meV，再点终点`; }
      else { const pair = [start, value].sort((a, b) => a - b); if (pair[1] > pair[0]) { windows.push(pair); selectionRects.push(rect(...pair, '#bbf7d080')); } start = null; pending.textContent = format(windows) + ' meV'; }
    });
    const clear = text('button', 'btn', '重选'); clear.type = 'button'; clear.onclick = () => { start = null; windows = []; selectionRects.forEach(r => r.remove()); selectionRects = []; pending.textContent = '尚未选择新范围'; };
    const apply = text('button', 'btn', '使用所选区间'); apply.type = 'button'; apply.onclick = () => { if (windows.length && start === null) onCommit('primary_windows', windows); };
    panel.append(clear, apply); return panel;
  }
  root.FitWindowUI = { parse, format, intervals, picker, channelStep, shortPair };
})(typeof window === 'undefined' ? globalThis : window);
