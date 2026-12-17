/* STEM-EELS Scratch Block Tree Workbench Frontend Logic */
const GRID_SPLITS = {
  1: [1],
  2: [2],
  3: [3],
  4: [2, 2],
  5: [2, 3],
  6: [3, 3],
  7: [3, 4],
  8: [4, 4],
  9: [3, 3, 3],
};

let APP_STATE = null;
let CATEGORIES = {};
let ACTIVE_DRAWER_PARENT = null;
let ACTIVE_DRAWER_BLOCKS = [];
let ACTIVE_DRAWER_CAT = "image";
let ACTIVE_SMITH_PARENT = null;
let ACTIVE_NODE_ID = null;
let ACTIVE_DRAWER_EDGE = null;
let ACTIVE_DRAWER_REPLACEMENT = null;
let DRAWER_REQUEST_ID = 0;
let LIGHTBOX_SOURCE = null;
let PENDING_DELETE = null;
let API_WRITE_QUEUE = Promise.resolve();
let TREE_SIGNATURE = "";
let TREE_LAYOUT_FRAME = 0;
let TREE_FLOW_NODE = null;
const CURRENT_DASH = 8, CURRENT_GAP = 7, CURRENT_PITCH = CURRENT_DASH + CURRENT_GAP;
const edgeKey = (from, to) => JSON.stringify([from, to]);

// Presentation aliases only: IDs, parameters and saved workflows stay unchanged.
const BLOCK_LABELS = {
  ingest_synchronized: "导入", ingest_zlp_reference: "零峰绑定", zlp_vacuum: "真空零峰", haadf_row_align: "HAADF Align", zlp_energy_align: "ZLP Align",
  eels_spatial_integrate: "积分", energy_window_map: "能窗成图", auto_partition: "分区",
  cross_branch_compare: "分支对比", powerlaw_background: "C·E^(−r)", pearson_background: "Pearson BG",
  fourier_kk_transform: "Fourier / KK", ai_window_advisor: "AI 选窗", export_sink: "终点",
};
const PARAM_LABELS = {
  align_dim: "对齐轴", max_shift: "最大位移 (px)", ref_mode: "参考", damping: "阻尼",
  inspect_row: "检视行", cmap: "色卡", haadf_cmap: "HAADF 色卡", map_cmap: "色卡", percentile: "对比度 (%)",
  axes_mode: "积分轴", agg_mode: "聚合", weight_mode: "显示权重", norm_mode: "显示缩放",
  transform_mode: "变换", method: "方法",
  override_dispersion: "色散 (0=标尺)", rows: "扫描行", search_lo_pct: "寻峰起点 (%)",
  search_hi_pct: "寻峰终点 (%)", zoom_halfwidth: "显示半宽",
  subrange_lo_pct: "裁切起点 (%)", subrange_hi_pct: "裁切终点 (%)",
  view_e_lo_pct: "显示起点 (%)", view_e_hi_pct: "显示终点 (%)", log_y: "Log Y",
  center_pct: "窗中心 (%)", width_pct: "窗宽 (%)", n_regions: "分区数", normalize: "归一化",
  stack_offset: "谱线间距", show_diff: "显示差谱",
  use_advisor_hint: "采用 AI 选窗", win_lo_pct: "背景起点 (%)", win_hi_pct: "背景终点 (%)",
  signal_win_pct: "积分宽度 (%)", asymmetric: "非对称", neg_penalty: "过拟合惩罚",
  left_win_lo_pct: "左窗起点 (%)", left_win_hi_pct: "左窗终点 (%)",
  right_win_lo_pct: "右窗起点 (%)", right_win_hi_pct: "右窗终点 (%)",
  expected_edge_eV: "目标边 (eV, 0=自动)", manual_nudge_eV: "窗口偏移", confidence_gate: "置信门限",
};
const blockLabel = (node) => BLOCK_LABELS[node.block_id] || node.title;

function showToast(msg, ms = 2600) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.remove("show"), ms);
}

// Keep task status outside the scrolling/rebuilt parameter card. Only upload
// progress is measured; matching/computing use an honest indeterminate bar.
const ProjectStatus = (() => {
  const tasks = new Map();
  let last = { text: "就绪，请选择数据。", failed: false };
  function render() {
    const current = [...tasks.values()].at(-1) || last;
    const box = document.getElementById("project-status"), label = document.getElementById("import-status");
    label.textContent = current.text; label.classList.toggle("is-error", !!current.failed);
    box.setAttribute("aria-busy", String(tasks.size > 0));
    const bar = document.getElementById("project-progress");
    bar.hidden = !tasks.size;
    if (Number.isFinite(current.progress)) bar.value = current.progress;
    else bar.removeAttribute("value");
  }
  return {
    set(text, failed = false) { last = { text, failed }; render(); },
    begin(text) {
      const key = Symbol(); tasks.set(key, { text }); render();
      return {
        update(text, progress) { if (tasks.has(key)) { tasks.set(key, { text, progress }); render(); } },
        end(text = "处理完成", failed = false) { tasks.delete(key); last = { text, failed }; render(); },
      };
    },
  };
})();

let playing = false, editingPointer = null;
const Live = liveExecution({
  target: () => {
    const n = APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID);
    if (playing || editingPointer !== null || !n?.live_fit || n.fit_waiting || n.pinned || n.live_fit_blocker || n.execution_blocker) return null;
    if (n.fit_input_only && !document.getElementById(`card-${n.node_id}`)?.querySelector('.spectrum-view[data-ready]')) return null;
    return n.pending || n.released ? n.node_id : null;
  },
  settledWrites: () => API_WRITE_QUEUE.catch(() => {}),
  publish: state => applyState(state, ACTIVE_NODE_ID, false, true),
  refresh: async job => {
    const {state} = await apiFetch('/api/workflow/state');
    if (!job.obsolete) applyState(state, ACTIVE_NODE_ID);
  },
  flow: setTreeFlow,
  error: e => ProjectStatus.set('自动计算未完成：' + e.message, true),
});

async function apiFetch(url, options = {}) {
  const { statusText, onUploadProgress, allowZip, previewOnly, ...fetchOptions } = options;
  const request = async () => {
    const text = statusText || (url.includes("/params") ? "正在更新参数…" : "正在处理…");
    const task = ProjectStatus.begin(text);
    try {

      let result;
      if (onUploadProgress && options.body instanceof FormData) {
        result = await new Promise((resolve, reject) => {
          const xhr = new XMLHttpRequest();
          xhr.open(options.method || "POST", url);
          xhr.responseType = "json";
          xhr.upload.onprogress = event => {
            const percent = event.lengthComputable ? event.loaded / event.total * 100 : undefined;
            task.update(Number.isFinite(percent) ? percent < 100 ? `正在上传文件 ${percent.toFixed(0)}%` : "上传已发送，正在暂存和校验文件…" : text, percent < 100 ? percent : undefined);
            onUploadProgress(event);
          };
          xhr.onload = () => xhr.status >= 200 && xhr.status < 300 ? resolve(xhr.response) : reject(new Error(xhr.response?.detail || xhr.statusText || "上传失败"));
          xhr.onerror = () => reject(new Error("上传连接失败"));
          xhr.onabort = () => reject(new Error("上传已取消"));
          xhr.send(options.body);
        });
      } else {
        const res = await fetch(url, {
          headers: options.body instanceof FormData ? {} : { "Content-Type": "application/json" }, ...fetchOptions,
        });
        if (!res.ok) {
          let detail = res.statusText;
          try { detail = (await res.json()).detail || detail; } catch (_) {}
          throw new Error(detail);
        }
        result = allowZip && res.headers.get('content-type')?.includes('application/zip') ? await res.blob() : await res.json();
      }
      task.end(); return result;
    } catch (error) { task.end("处理失败：" + error.message, true); throw error; }
  };
  if (options.method && options.method !== "GET") {
    // Invalidate private work before sending a graph edit, not after its response.
    // Metadata writes don't change scientific input; serialize them with publication.
    const metadata = /\/check-figure$|\/export\/settings$|\/recipes\/(save|rename|delete)$/.test(url);
    const stagingOnly = previewOnly || /^\/api\/(imports\/(resolve|upload-directory)|upload-files|agent\/forge-template)$/.test(url);
    if (!metadata && !stagingOnly) Live.stop();
    const previousRun = metadata ? Live.drained() : null;
    const operation = API_WRITE_QUEUE.catch(() => {}).then(() => previousRun).then(request);
    API_WRITE_QUEUE = operation;
    return operation;
  }
  return request();
}

async function bootstrap(setRecipes) {
  try {
    const data = await apiFetch("/api/bootstrap");
    CATEGORIES = data.categories || {};
    const badge = document.getElementById("pi-status-badge");
    badge.textContent = data.pi_env?.pi_cli_found ? "本机 Pi 可用 · 离线模具" : "离线模具";
    ImportUI.restoreQueue(data.import_queue);
    applyState(data.state);
    setRecipes(data.recipes);
  } catch (err) {
    showToast("初始化失败: " + err.message, 4000);
  }
}

function applyState(state, preferredNode = null, schedule = true, liveResult = false) {
  const nodes = state.nodes || [];
  const previousIds = new Set((APP_STATE?.nodes || []).map(n => n.node_id));
  const added = nodes.filter(n => !previousIds.has(n.node_id) && previousIds.has(n.parent_id) && n.block_id !== "partition_area");
  if (preferredNode) ACTIVE_NODE_ID = preferredNode;
  else if (added.length) ACTIVE_NODE_ID = added[added.length - 1].node_id;
  // Keep the current node (or its nearest surviving parent) after recomputation/deletion.
  while (ACTIVE_NODE_ID && !nodes.some((n) => n.node_id === ACTIVE_NODE_ID)) {
    ACTIVE_NODE_ID = APP_STATE?.nodes?.find((n) => n.node_id === ACTIVE_NODE_ID)?.parent_id || null;
  }
  if (!ACTIVE_NODE_ID) {
    ACTIVE_NODE_ID = nodes[0]?.node_id || null;
  }

  const controlsKey = n => n && JSON.stringify([n.block_id, n.params_values, n.params_schema, n.energy_axis, n.q_background_size, n.fit_input_only,
    n.params_values?.window_mode !== 'manual' && n.window_editor?.primary]);
  const keepControls = liveResult && controlsKey(APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID)) ===
    controlsKey(nodes.find(n => n.node_id === ACTIVE_NODE_ID));
  APP_STATE = state;
  renderExportSettings();
  renderScratchTree(nodes);
  renderActiveNode(keepControls, liveResult);
  renderExportSlides(state.export_cart || []);
  if (schedule) Live.schedule();
}

function selectActiveNode(nodeId) {

  ACTIVE_NODE_ID = nodeId;
  document.querySelectorAll("#tree-canvas-root .workflow-node").forEach((button) => {
    const active = button.dataset.nodeId === nodeId;
    button.classList.toggle("active", active);
    button.closest(".workflow-node-card").classList.toggle("is-active", active);
    if (active) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
  renderActiveNode();
  renderExportSlides(APP_STATE?.export_cart || []);
  Live.schedule();
}

function renderActiveNode(keepControls = false, keepFitTrace = false) {
  syncTreeActions();
  const root = document.getElementById("active-node-root");
  const previousCard = root.querySelector(".block-card");
  const previousSpectrum = previousCard?.querySelector('.spectrum-view');
  const zoomedPlot = previousSpectrum?.dataset.zoom;
  const inspector = document.getElementById("node-inspector");
  const sameNode = previousCard?.id === `card-${ACTIVE_NODE_ID}`;
  const scrollTop = sameNode ? inspector.querySelector(".params-panel")?.scrollTop || 0 : 0;
  const openSections = sameNode ? Array.from(inspector.querySelectorAll("details[open]")).map(el => el.className) : [];
  const node = APP_STATE?.nodes?.find((n) => n.node_id === ACTIVE_NODE_ID);
  const storage = document.getElementById("control-storage");
  const viewSource = node && JSON.stringify([APP_STATE.active_dataset?.group_key, node.dataset?.group_key, node.block_id]);
  const sameSource = sameNode && previousCard.viewSource === viewSource;
  const previousTrace = keepFitTrace && sameSource && node?.live_fit ? previousSpectrum?.snapshotFitTrace() : null;
  keepControls = keepControls && sameNode && !!node;
  if (!keepControls) storage.appendChild(document.getElementById("dataset-controls"));
  previousCard?.querySelectorAll('.spectrum-view,.geometry-editor,.curve-preview').forEach(view => view.dispose?.());
  root.replaceChildren();
  if (!keepControls) inspector.replaceChildren(document.getElementById("project-status"));
  if (!node) {
    const panel = element("div", "params-panel");
    panel.appendChild(document.getElementById("dataset-controls"));
    inspector.appendChild(panel);
    ImportUI.sync(null, null);
    root.textContent = "积木树为空。请选择文件并应用导入，或从“＋起点”开始。";
    return;
  }
  const { preview, controls } = buildBlockCardDOM(node, sameSource ? previousCard.views : {}, keepControls);
  preview.viewSource = viewSource;
  root.appendChild(preview);
  if (!keepControls) inspector.appendChild(controls);
  else {
    // Keep the actual input elements, focus and uncommitted typed values. Only
    // result-dependent labels in an otherwise identical inspector need replacing.
    for (const selector of ['.status-strip','.node-metrics','.inspector-heading h3']) {
      inspector.querySelector(selector).replaceWith(controls.querySelector(selector));
    }
    const registerRow = inspector.querySelector('[id$="-register_members-note"]')?.parentElement;
    if (registerRow) {
      registerRow.querySelector('.param-note:not([id])')?.remove();
      const applied = controls.querySelector('[id$="-register_members-note"]')?.parentElement.querySelector('.param-note:not([id])');
      if (applied) registerRow.append(applied);
    }
  }
  const mountedSpectrum = preview.querySelector('.spectrum-view');
  if (sameNode && zoomedPlot) mountedSpectrum?.openZoom(zoomedPlot);
  if (previousTrace) mountedSpectrum?.carryFitTrace(previousTrace);

  if (node.is_root && !keepControls) ImportUI.sync(node.node_id, node.dataset, node.params_values);
  inspector.querySelectorAll("details").forEach(el => {
    el.open = openSections.includes(el.className);
  });
  inspector.querySelector(".params-panel").scrollTop = scrollTop;
}

/* --- Compact Branching Workflow Navigator --- */
function bindTreePan(root) {
  let drag = null;
  root.addEventListener("pointerdown", event => {
    if (event.pointerType !== "mouse" || event.button !== 0 || drag ||
        event.target.closest(".workflow-node-card, .edge-hit")) return;
    // Leave native scrollbars and clicks on the blocks and links alone.
    const bounds = root.getBoundingClientRect();
    if (event.clientX >= bounds.left + root.clientWidth || event.clientY >= bounds.top + root.clientHeight ||
        (root.scrollWidth <= root.clientWidth && root.scrollHeight <= root.clientHeight)) return;

    event.preventDefault();
    root.setPointerCapture(event.pointerId);
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY, left: root.scrollLeft, top: root.scrollTop };
    root.classList.add("is-panning");
  });
  root.addEventListener("pointermove", event => {
    if (drag?.id !== event.pointerId) return;
    root.scrollTo(drag.left - (event.clientX - drag.x), drag.top - (event.clientY - drag.y));
  });
  // Pointer capture is released on pointerup or pointercancel, even outside the tree.
  root.addEventListener("lostpointercapture", event => {
    if (drag?.id !== event.pointerId) return;
    drag = null;
    root.classList.remove("is-panning");
  });
}

function comparisonInputs(node) {
  if (node.block_id === "export_sink") {
    if (node.input_ids) return node.input_ids;
    const producers = (APP_STATE?.nodes || []).filter(n => n.block_id !== "export_sink");
    const upstream = new Set(producers.flatMap(n => comparisonInputs(n)));
    return producers.filter(n => !upstream.has(n.node_id)).map(n => n.node_id);
  }
  if (node.input_ids) return node.input_ids;
  return [...new Set([node.parent_id, ...(node.params_values?.ref_node_ids || []), node.params_values?.ref_node_id].filter(Boolean))];
}

function renderScratchTree(nodes) {
  const root = document.getElementById("tree-canvas-root");
  // Parameters/figures do not change the tree. Keep DOM, focus, scroll and animations.
  const signature = JSON.stringify(nodes.map(n => [n.node_id, n.parent_id, n.block_id, n.title, n.color,
    n.dataset?.group_key, n.checkpoint, comparisonInputs(n)]));
  if (signature === TREE_SIGNATURE && root.firstChild) {
    const byId = new Map(nodes.map(n => [n.node_id, n]));
    root.querySelectorAll(".workflow-node").forEach(button => {
      syncTreeStatus(button, byId.get(button.dataset.nodeId));
      const active = button.dataset.nodeId === ACTIVE_NODE_ID;
      button.classList.toggle("active", active);
      button.closest(".workflow-node-card").classList.toggle("is-active", active);
      if (active) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    });
    root.querySelectorAll(".workflow-edge").forEach(edge => syncEdgeStatus(edge, byId.get(edge.dataset.to)));
    return;
  }
  TREE_SIGNATURE = signature;
  const scroll = [root.scrollLeft, root.scrollTop];
  document.getElementById("workflow-node-count").textContent = `${nodes.length} 步`;
  const canvas = buildWorkflowCanvas(nodes);
  // Keep the live paths until layout can match them to the new graph (e.g. newly created area ports).
  const currentLinks = root.querySelector(".input-links:has(.edge-current)");
  if (currentLinks) canvas.prepend(currentLinks);
  root.replaceChildren(canvas);
  root.scrollLeft = scroll[0]; root.scrollTop = scroll[1];
  scheduleTreeLayout();
}

function buildWorkflowCanvas(nodes, readOnly = false) {
  const canvas = element("div", "tree-content"), main = element("div", "tree-main");
  const byId = new Map(nodes.map(n => [n.node_id, n]));
  const children = Object.fromEntries(nodes.map(n => [n.node_id, []]));
  const context = {children, byId, readOnly};
  const build = node => buildBranchDOM(node, context);
  nodes.forEach(n => {
    if (byId.has(n.parent_id) && !["cross_branch_compare", "export_sink"].includes(n.block_id)) children[n.parent_id].push(n);
  });
  nodes.filter(n => !byId.has(n.parent_id) && !["cross_branch_compare", "export_sink"].includes(n.block_id))
    .forEach(n => main.appendChild(build(n)));
  canvas.appendChild(main);
  nodes.filter(n => n.block_id === "cross_branch_compare").forEach(n => {
    const group = build(n);
    group.classList.add("floating-comparison");
    group.dataset.comparisonId = n.node_id;
    canvas.appendChild(group);
  });
  nodes.filter(n => n.block_id === "export_sink").forEach(n => {
    const group = build(n);
    group.classList.add("workflow-endpoint"); group.dataset.endpointId = n.node_id;
    canvas.appendChild(group);
  });
  return canvas;
}

function renderReadOnlyWorkflow(viewport, nodes) {
  const canvas = buildWorkflowCanvas(nodes, true);
  viewport.replaceChildren(canvas);
  const layout = () => layoutWorkflow(canvas, nodes, true);
  layout();
  viewport.scrollTo(0, 0);
  const observer = new ResizeObserver(layout);
  observer.observe(viewport);
  return () => observer.disconnect();
}

function scheduleTreeLayout() {
  if (!TREE_LAYOUT_FRAME) TREE_LAYOUT_FRAME = requestAnimationFrame(() => {
    TREE_LAYOUT_FRAME = 0;
    layoutWorkflow();
  });
}

function layoutWorkflow(canvas = document.querySelector("#tree-canvas-root .tree-content"),
  workflowNodes = APP_STATE?.nodes || [], readOnly = false) {
  if (!canvas) return;
  const inputsFor = node => readOnly ? node.input_ids : comparisonInputs(node);
  const base = canvas.getBoundingClientRect();
  const localBox = el => {
    const r = el.getBoundingClientRect();
    return { x: r.left - base.left, y: r.top - base.top, width: r.width, height: r.height };
  };
  // Batch geometry reads; calculate positions and links without per-edge DOM measurements.
  const rects = new Map(), occupied = [];
  canvas.querySelectorAll(".tree-main .workflow-node").forEach(button => {
    const box = localBox(button.closest(".workflow-node-card"));
    rects.set(button.dataset.nodeId, box); occupied.push(box);
  });
  const nodes = new Map(workflowNodes.map(n => [n.node_id, n]));
  const groups = Array.from(canvas.querySelectorAll(".floating-comparison")).map(group => {
    const box = localBox(group);
    const cards = Array.from(group.querySelectorAll(".workflow-node")).map(button => {
      const r = localBox(button.closest(".workflow-node-card"));
      return { id: button.dataset.nodeId, ...r, x: r.x - box.x, y: r.y - box.y };
    });
    return { group, box, cards, node: nodes.get(group.dataset.comparisonId) };
  });
  const main = localBox(canvas.querySelector(".tree-main"));
  let width = main.x + main.width, height = main.y + main.height;
  const pending = [...groups];
  while (pending.length) {
    // Comparisons may consume another floating component. Position producers first.
    let index = pending.findIndex(g => inputsFor(g.node).every(id => rects.has(id) || !nodes.has(id)));
    if (index < 0) index = 0; // tolerate a temporarily incomplete UI fixture
    const { group, box, cards, node } = pending.splice(index, 1)[0];
    const inputs = inputsFor(node).map(id => rects.get(id)).filter(Boolean);
    const head = cards.find(c => c.id === node.node_id);
    const center = inputs.length ? {
      x: inputs.reduce((sum, r) => sum + r.x + r.width / 2, 0) / inputs.length,
      y: inputs.reduce((sum, r) => sum + r.y + r.height / 2, 0) / inputs.length,
    } : { x: width + 110, y: 80 };
    const placed = WorkflowLayout.placeNear(
      { x: center.x - head.x - head.width / 2, y: center.y - head.y - head.height / 2 },
      { width: box.width, height: box.height }, occupied);
    group.style.left = `${placed.x}px`; group.style.top = `${placed.y}px`;
    group.classList.add("is-positioned");
    // Reserve the whole component (including its downstream) to avoid overlap.
    occupied.push(placed);
    for (const card of cards) rects.set(card.id, { ...card, x: placed.x + card.x, y: placed.y + card.y });
    width = Math.max(width, placed.x + placed.width);
    height = Math.max(height, placed.y + placed.height);
  }
  const terminals = Array.from(canvas.querySelectorAll(".workflow-endpoint")).map(group => ({
    group, id: group.dataset.endpointId, width: group.offsetWidth, height: group.offsetHeight,
  }));
  if (terminals.length) {
    const placed = WorkflowLayout.endpoints(Array.from(rects.values()), terminals);
    terminals.forEach((entry, i) => {
      const box = placed[i]; entry.group.style.left = `${box.x}px`; entry.group.style.top = `${box.y}px`;
      entry.group.classList.add("is-positioned"); rects.set(entry.id, box);
      width = Math.max(width, box.x + box.width); height = Math.max(height, box.y + box.height);
    });
  }
  canvas.style.width = `${width + 20}px`; canvas.style.height = `${height + 20}px`;
  drawInputLinks(canvas, rects, nodes, width + 20, height + 20, inputsFor, readOnly);
}

function drawInputLinks(canvas, rects, nodes, width, height, inputsFor, readOnly) {
  const oldSvg = canvas.querySelector(".input-links"), currents = new Map();
  oldSvg?.querySelectorAll(".edge-current").forEach(pulse => {
    const { from, to } = pulse.parentElement.dataset;
    currents.set(edgeKey(from, to), pulse);
  });
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.classList.add("input-links");
  svg.setAttribute("width", String(width)); svg.setAttribute("height", String(height));
  canvas.prepend(svg);
  nodes.forEach(node => {
    const dest = rects.get(node.node_id);
    if (!dest) return;
    const edges = inputsFor(node).map(id => ({ id, kind: id === node.parent_id ? "parent" : "reference" }));
    edges.forEach(edge => {
      const from = rects.get(edge.id);
      if (!from) return;
      const collector = node.block_id === "export_sink";
      const floating = node.block_id === "cross_branch_compare";
      const { d, a, b } = WorkflowLayout.connector(from, dest, floating);
      const group = document.createElementNS(svg.namespaceURI, "g");
      group.classList.add("workflow-edge", collector ? "collection" : edge.kind);
      group.dataset.from = edge.id;
      group.dataset.to = node.node_id;
      if (collector) group.classList.add("collector");
      if (collector && nodes.get(edge.id)?.unavailable) group.classList.add("is-paused");
      if (floating) group.classList.add("comparison-link");
      const line = document.createElementNS(svg.namespaceURI, "path");
      line.setAttribute("d", d); line.classList.add("edge-line");
      if (floating) [a, b].forEach(port => {
        const dot = document.createElementNS(svg.namespaceURI, "circle");
        dot.setAttribute("cx", port.x); dot.setAttribute("cy", port.y); dot.setAttribute("r", "2.5");
        dot.classList.add("connection-port"); group.appendChild(dot);
      });
      const source = nodes.get(edge.id);
      const connection = `${source ? blockLabel(source) : edge.id} → ${blockLabel(node)}`;
      const title = document.createElementNS(svg.namespaceURI, "title");
      group.prepend(title, line);
      svg.appendChild(group);
      if (!readOnly) {
        const pulse = currents.get(edgeKey(edge.id, node.node_id));
        if (pulse) {
          pulse.setAttribute("d", d);
          // Reuse the animated path so a layout update does not reset the current phase.
          line.after(pulse);
        }
        syncEdgeStatus(group, node);
      }
      if (collector || readOnly) {
        title.textContent = readOnly ? connection : "终点图件收集线：不合并科学数据；处理步骤请在源块后追加";
        return;
      }
      const hit = document.createElementNS(svg.namespaceURI, "path");
      hit.setAttribute("d", d); hit.classList.add("edge-hit");
      hit.dataset.from = edge.id; hit.dataset.to = node.node_id; hit.dataset.kind = edge.kind;
      hit.dataset.fromPort = a.side; hit.dataset.toPort = b.side;
      const label = `在 ${connection} 连线中插入步骤`;
      hit.setAttribute("role", "button"); hit.setAttribute("tabindex", "0");
      hit.setAttribute("aria-label", label);
      title.textContent = node.block_id === "partition_area" ? "分区输出端口：请在 area 下游插入步骤" : label;
      const insert = () => {
        if (node.block_id === "partition_area") showToast("这是分区的区域输出端口，请在 area 后追加或在其下游连线插入。");
        else openBlockDrawer(edge.id, { child_id: node.node_id, edge_kind: edge.kind });
      };
      hit.addEventListener("click", insert);
      hit.addEventListener("keydown", event => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); insert(); }
      });
      group.appendChild(hit);
    });
  });
  oldSvg?.querySelectorAll(".edge-current").forEach(removeEdgeCurrent); // Unmatched old links.
  oldSvg?.remove();
}

function syncEdgeStatus(group, node) {
  const consumed = !!node.consumed?.includes(group.dataset.from);
  group.classList.toggle("is-consumed", consumed);
  group.classList.toggle("is-unread", !consumed);
  syncEdgeCurrent(group);
}

function setTreeFlow(nodeId) {
  const previous = TREE_FLOW_NODE;
  if (previous === nodeId) return;
  TREE_FLOW_NODE = nodeId;
  document.querySelectorAll("#tree-canvas-root .workflow-edge").forEach(edge => {
    if (edge.dataset.to === previous || edge.dataset.to === nodeId) syncEdgeCurrent(edge);
  });
}

function syncEdgeCurrent(group) {
  const pulse = group.querySelector(".edge-current");
  const flowing = pulse?.classList.contains("is-flowing");
  if (group.dataset.to !== TREE_FLOW_NODE) {
    if (flowing) finishEdgeCurrent(pulse);
    return;
  }
  if (flowing) return;
  if (pulse) removeEdgeCurrent(pulse);
  const line = group.querySelector(".edge-line"), current = line.cloneNode(false);
  current.setAttribute("class", "edge-current is-flowing");
  current.setAttribute("aria-hidden", "true");
  line.after(current);
  const speed = Math.max(.18, current.getTotalLength() / 420);
  current.style.setProperty("--current-dashes", `${CURRENT_DASH} ${CURRENT_GAP}`);
  current.animate([{strokeDashoffset:"0px"}, {strokeDashoffset:`${-CURRENT_PITCH}px`}], {
    duration: CURRENT_PITCH / speed,
    iterations: Infinity,
  });
}

function removeEdgeCurrent(pulse) {
  pulse.getAnimations().forEach(animation => animation.cancel());
  pulse.remove();
}

function finishEdgeCurrent(pulse) {
  const loop = pulse.getAnimations()[0];
  if (!loop || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    removeEdgeCurrent(pulse); return;
  }
  const phase = (loop.effect.getComputedTiming().progress ?? 0) * CURRENT_PITCH;
  const cycle = loop.effect.getTiming().duration;
  const length = pulse.getTotalLength(), end = length + 2;
  // Keep the current phase and omit dashes upstream of the source. The long
  // closing gap prevents the pattern wrapping around as the last dashes exit.
  const offset = phase > CURRENT_GAP ? CURRENT_PITCH - phase : -phase;
  loop.cancel();
  if (end + offset <= 0) { pulse.remove(); return; }
  const spans = Math.ceil(length / CURRENT_PITCH);
  pulse.classList.remove("is-flowing");
  pulse.style.strokeDasharray = `${`${CURRENT_DASH} ${CURRENT_GAP} `.repeat(spans)}${CURRENT_DASH} ${end + 2 * CURRENT_PITCH}`;
  const drain = pulse.animate([{strokeDashoffset:`${offset}px`}, {strokeDashoffset:`${-end}px`}], {
    duration: (end + offset) / CURRENT_PITCH * cycle,
    fill: "forwards",
  });
  drain.onfinish = () => removeEdgeCurrent(pulse);
}

function syncTreeStatus(button, node) {
  // Staging a field on blur must not replace the tree button being clicked.
  const fitNote = node.live_fit ? ' · 实时拟合 · 结果常驻' : node.retained_for_fit ? ' · 保留为实时拟合的输入' : '';
  button.title = `${node.title} · ${node.node_id}${fitNote}${node.status_reason ? " · " + node.status_reason : ""}`;
  button.parentElement.classList.toggle("is-released", !!node.released);
  button.parentElement.classList.toggle("is-running", !!node.running);
  const flag = button.querySelector('.checkpoint-flag');
  if (flag) flag.title = node.pinned ? '存档点（已固定结果）' : '存档点（尚未执行）';
  const label = node.running ? "执行中" : node.released ? "已释放" : ({pending:node.live_fit ? '待拟合' : '待执行', blocked:"暂不可执行", needs_review:"⚠ 需复核"})[node.status] || (node.live_fit ? "实时拟合" : node.is_temporary ? "临时块" : "");
  let badge = button.querySelector(".node-status");
  if (button.isConnected && label !== (badge?.textContent || "")) scheduleTreeLayout();
  if (label) {
    if (!badge) { badge = element("span", "workflow-node-detail node-status"); button.appendChild(badge); }
    badge.textContent = label;
  } else badge?.remove();
  button.parentElement.classList.toggle("is-unavailable", !!node.unavailable);
}

function buildBranchDOM(node, context) {
  const {children: childrenMap, byId, readOnly} = context;
  const active = !readOnly && node.node_id === ACTIVE_NODE_ID;
  const inputs = () => readOnly ? node.input_ids : comparisonInputs(node);
  const wrap = element("div", "tree-branch");
  const nodeCard = element("div", "workflow-node-card" + (active ? " is-active" : ""));
  nodeCard.style.setProperty("--node-color", node.color || "#1D4ED8");
  const button = element(readOnly ? "div" : "button", "workflow-node" + (active ? " active" : ""));
  button.dataset.nodeId = node.node_id;
  if (active) button.setAttribute("aria-current", "step");

  const title = document.createElement("strong");
  title.textContent = blockLabel(node);
  button.appendChild(title);
  if (node.checkpoint) {
    const flag = element("span", "checkpoint-flag", "⚑");
    flag.setAttribute("aria-label", "存档点"); flag.title = "存档点";
    button.appendChild(flag);
  }
  if (node.is_root && node.dataset?.eels_file) {
    const source = element("span", "workflow-node-detail", `${node.dataset.acq_mode} #${node.dataset.acq_id}`);
    source.title = node.dataset.eels_file;
    button.appendChild(source);
  }
  if (node.block_id === "export_sink") {
    button.appendChild(element("span", "workflow-node-detail endpoint-detail", `接收 ${inputs().length} 个块`));
  }
  nodeCard.appendChild(button);
  if (!readOnly) {
    button.type = "button";
    button.addEventListener("click", () => selectActiveNode(node.node_id));
    button.addEventListener("dblclick", () => showBlockInfo(node.node_id));
    button.addEventListener("keydown", event => {
      if (event.key === "F1") { event.preventDefault(); showBlockInfo(node.node_id); }
    });
    if (node.block_id !== "export_sink") {
      const plus = element("button", "node-add", "+");
      plus.type = "button";
      plus.setAttribute("aria-label", `在 ${blockLabel(node)} 后追加或分叉`);
      plus.addEventListener("click", () => openBlockDrawer(node.node_id));
      nodeCard.appendChild(plus);
    }
    syncTreeStatus(button, node);
  }
  if (node.block_id === "cross_branch_compare") {
    const pins = element("div", "node-inputs");
    inputs().forEach(id => {
      const source = byId.get(id);
      const pin = element(readOnly ? "span" : "button", "input-port", source ? blockLabel(source) : id);
      pin.title = `输入: ${id}`;
      if (!readOnly) pin.onclick = () => selectActiveNode(id);
      pins.appendChild(pin);
    });
    nodeCard.appendChild(pins);
  }
  wrap.appendChild(nodeCard);

  const kids = childrenMap[node.node_id] || [];
  if (kids.length) {
    const children = document.createElement("div");
    children.className = "tree-children-list";
    kids.forEach((child) => children.appendChild(buildBranchDOM(child, context)));
    wrap.appendChild(children);
  }
  return wrap;
}

function element(tag, className = "", text = "") {
  const el = document.createElement(tag);
  el.className = className;
  el.textContent = text;
  return el;
}

function hiddenByLinkedPlot(node, fig) {
  if (!node.linked_figures?.length) return false;
  const hasImage = node.linked_figures.some(f => f.slot_id === 'linked_haadf');
  if (['raw_haadf','aligned_haadf_clean','stacked_image','area_image'].includes(fig.slot_id)) return hasImage;
  if (['powerlaw_fit_diagnostic','powerlaw_net_spectrum','pearson_envelope_fit','pearson_signed_residual_1d'].includes(fig.slot_id))
    return node.linked_figures.some(f => f.slot_id === 'linked_fit');
  if (fig.slot_id === 'integrated_2d_profile') return !(fig.checked || fig.image_checked || fig.data_checked);
  return ['spatial_image','spatial_profile','raw_eq_preview','raw_local_eels','zlp_aligned_eq','zlp_aligned_spectra','area_mean_eels'].includes(fig.slot_id);
}

function byteSize(n) {
  if (!Number.isFinite(n)) return "—";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0; while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return n.toFixed(i ? 1 : 0) + " " + units[i];
}
function sizeText(fig, target) {
  const settings = APP_STATE?.export_settings || {};
  if (target === "image") return byteSize(fig[(settings.image_format || "png") + "_bytes"]);
  const txt = settings.data_format === "txt";
  return (txt ? "≤约 " : "原始 ") + byteSize(txt && fig.values != null ? 26 * fig.values : fig.data_bytes);
}
function figureToolbar(node, fig) {
  const toolbar = element("div", "fig-toolbar");
  toolbar.dataset.slotId = fig.slot_id;
  ["image", "data", "ppt"].forEach(target => {
    const group = element("div", "figure-export-group");
    group.dataset.target = target;
    const label = element("label", "fig-check-label");
    const check = document.createElement("input");
    check.type = "checkbox"; check.dataset.target = target;
    check.checked = !!fig[target === "ppt" ? "checked" : `${target}_checked`];
    check.disabled = target === "data" && fig.data_export_available === false;
    const caption = target === "image" ? "图片" : target === "data" ? "数据" : "PPT";
    check.setAttribute("aria-label", `${fig.title} 末尾导出${caption}`);
    label.title = "保存为流程设置；Play 在本步完成时导出，PPT 使用当步生成的图片";
    label.append(check, element("span", "", caption));
    group.appendChild(label);
    if (target !== "ppt") {
      const button = element("button", `btn figure-${target}-download`, `导出${caption}`);
      button.type = "button";
      button.disabled = check.disabled || node.can_export === false;
      button.setAttribute("aria-label", `${fig.title} 即时导出${caption}`);
      button.title = "立即下载此节点图件；不改变流程勾选。格式在积木树工具栏统一设置";
      button.onclick = () => downloadFigure(node.node_id, fig.slot_id, target, button);
      const size = element("small", "export-size", sizeText(fig,target));
      size.title = target === "data" ? "未压缩数值量（TXT 为估算，不含说明/文件头）；ZIP 实际大小取决于内容" : "所选格式的编码字节数";
      group.append(button,size);
    } else {
      const page = element("input", "figure-page");
      page.type = "number"; page.min = "1"; page.step = "1"; page.value = String(fig.slide_page || 1);
      page.setAttribute("aria-label", `${fig.title} PPT 页码`); page.title = "PPT 页码";
      page.addEventListener("change", () => {
        if (!page.validity.valid || !page.value) return;
        check.checked = true;
        toggleFigureCheck(node.node_id, fig.slot_id, true, Number(page.value), "ppt");
      });
      group.appendChild(page);
    }
    check.addEventListener("change", () => toggleFigureCheck(node.node_id, fig.slot_id, check.checked,
      Number(toolbar.querySelector(".figure-page")?.value) || 1, target));
    toolbar.appendChild(group);
  });
  return toolbar;
}

function previewKind(node, fig) {
  if (fig.slot_id === 'stitch_inputs' && node.stitch_editor) return 'stitch';
  return fig.curve_layout ? 'curve' : 'image';
}

function layoutGallery(gallery) {
  const count = gallery.querySelectorAll(".fig-item, .geometry-editor, .haadf-point-view:not([hidden]), .spectrum-plot-pane:not([hidden])").length;
  const columns = count === 4 ? 2 : Math.max(1, Math.min(count, 3));
  gallery.style.setProperty("--plot-columns", columns);
  gallery.toggleAttribute("data-multi-row", count > columns);
}

function appendFigureControls(node, card, gallery) {
  const legacy = element('details','legacy-figure-controls');
  legacy.appendChild(element('summary','','已有静态图件的导出选择'));
  (node.figures || []).forEach(fig => {
    if (fig.historical) {
      const group = element("div", "linked-export historical-output", fig.title);
      group.dataset.slotId = fig.slot_id;
      group.append(figureToolbar(node,fig)); gallery.append(group);
      return;
    }
    if (hiddenByLinkedPlot(node,fig)) {
      if (fig.checked || fig.image_checked || fig.data_checked) {
        const controls = element('div','linked-export'); controls.dataset.slotId=fig.slot_id;
        controls.append(element('div','legacy-figure-name',fig.title), figureToolbar(node,fig));
        legacy.appendChild(controls);
      }
      return;
    }
    const item = element("div", "fig-item");
    item.dataset.slotId = fig.slot_id;
    item.dataset.kind = previewKind(node, fig);
    const viewState = card.views[fig.slot_id] ??= {};
    if (item.dataset.kind === 'stitch') {
      item.append(StitchEditor.create(node.stitch_editor, patch => patchNodeParam(node.node_id, patch), viewState));
    } else if (item.dataset.kind === 'curve') {
      item.append(CurvePreview.create(node.node_id, fig, viewState));
    } else {
      const img = element("img", "fig-img");
      img.src = fig.data_url; img.alt = fig.title; img.tabIndex = 0;
      img.addEventListener("click", () => openLightbox(img.src, img.alt, img));
      img.addEventListener("keydown", event => { if (event.key === "Enter") openLightbox(img.src, img.alt, img); });
      item.append(img);
    }
    item.append(figureToolbar(node, fig));
    gallery.appendChild(item);
  });
  if (legacy.childElementCount > 1) card.appendChild(legacy);
}

function syncFigureToolbar(item, figure) {
  const toolbar = item.querySelector(".fig-toolbar");
  toolbar.querySelectorAll('input[type="checkbox"]').forEach(check => {
    const target = check.dataset.target;
    check.checked = !!figure[target === "ppt" ? "checked" : `${target}_checked`];
    check.disabled = target === "data" && figure.data_export_available === false;
    check.setAttribute("aria-label", `${figure.title} 末尾导出${target === "ppt" ? "PPT" : target === "image" ? "图片" : "数据"}`);
  });
  const page = toolbar.querySelector(".figure-page");
  page.setAttribute("aria-label", `${figure.title} PPT 页码`);
  if (document.activeElement !== page) page.value = String(figure.slide_page || 1);
  toolbar.querySelectorAll("button").forEach(button => {
    const isData = button.classList.contains("figure-data-download");
    const node = APP_STATE.nodes.find(n => n.node_id === ACTIVE_NODE_ID);
    const size = button.parentElement.querySelector(".export-size");
    if (size && (isData || figure.png_bytes != null)) size.textContent = sizeText(figure,isData ? "data" : "image");
    button.disabled = button.dataset.exporting === "true" || node?.can_export === false || (isData && figure.data_export_available === false);
    button.setAttribute("aria-label", `${figure.title} 即时导出${isData ? "数据" : "图片"}`);
  });
}

function buildBlockCardDOM(node, views = {}, keepControls = false) {
  const card = element("article", "block-card");
  card.id = `card-${node.node_id}`; card.views = views;
  const gallery = element("div", "plot-gallery");
  gallery.setAttribute("role", "group");
  gallery.setAttribute("aria-label", "节点图件与逐图导出");
  const shell = element("section", "inspector-shell");
  const panel = element("div", "params-panel");
  panel.setAttribute("aria-label", "当前节点参数");
  const head = element("div", "inspector-heading");
  head.appendChild(element("h3", "block-title", blockLabel(node)));
  shell.append(head, panel);
  head.querySelector("h3").title = `双击树中的积木查看说明（键盘 F1） · [${(node.axes || []).join(",")}] · ${(node.shape || []).join(" × ")}`;
  const warn = element("div", "status-strip", node.status_reason || "");
  warn.hidden = node.status === "ok" || !node.status_reason;
  panel.appendChild(warn);

  if (node.is_root && !keepControls) {
    const datasetControls = document.getElementById("dataset-controls");
    panel.appendChild(datasetControls);
  }
  const geometry = node.geometry_editor ? GeometryEditor.create(node, patch => patchNodeParam(node.node_id,patch)) : null;
  const overview = node.live_fit && node.spectrum_preview ? geometry : null;
  if (node.spectrum_preview) gallery.appendChild(SpectrumView.create(node,
    (windows, dragging) => stageWindows(node.node_id, windows, dragging), fig => figureToolbar(node,fig),
    Live.priority, views.spectrum ??= {}, first => {
      layoutGallery(gallery);
      if (first && node.fit_input_only && ACTIVE_NODE_ID === node.node_id) Live.schedule();
    },
    windows => document.getElementById(`param-${node.node_id}-primary_windows`)?.setValues(windows),
    (pane, ranges) => document.getElementById(displayRangesId(node.node_id,pane))?.setValues(ranges), overview));
  if (geometry && !overview) gallery.appendChild(geometry);
  const pBox = element("div", "params-box");
  const advanced = element("details", "advanced-params");
  advanced.appendChild(element("summary", "panel-title", "高级拟合设置"));
  const advancedBox = element("div", "params-box");
  const groups = new Map();
  (node.params_schema || []).filter(spec => spec.kind !== "hidden").forEach(spec => {
    let value = node.params_values?.[spec.name] ?? spec.default;
    if (!value && node.window_editor && spec.name === "primary_windows" && !node.pending)
      value = node.window_editor.primary;
    const row = buildParamControlDOM(node, spec, value);
    if (!spec.advanced && spec.section) {
      if (!groups.has(spec.section)) groups.set(spec.section, []);
      groups.get(spec.section).push(row);
    } else (spec.advanced ? advancedBox : pBox).appendChild(row);
  });
  for (const name of ['函数设置','能量区间','可选约束','显示']) {
    if (groups.has(name)) pBox.append(element('div','fit-section-title',name), ...groups.get(name));
  }
  panel.appendChild(pBox);
  if (node.live_fit && node.spectrum_preview) panel.appendChild(displayRangesControls(node));
  if (["auto_partition","eels_image_partition"].includes(node.block_id) && node.params_values?.omitted_areas?.length) {
    const restore = element("button", "btn", "恢复已移除的区域端口：" + node.params_values.omitted_areas.join("、"));
    restore.title = "不改变分区数；重新执行分区后生成空端口（不恢复已删除的下游）";
    restore.onclick = () => patchNodeParam(node.node_id,{omitted_areas:[]});
    panel.append(restore);
  }
  if (advancedBox.childElementCount) { advanced.appendChild(advancedBox); panel.appendChild(advanced); }
  if (node.block_id === "export_sink") {
    const slides = element("div", "export-slides-scroll");
    slides.id = "export-slides-container";
    card.appendChild(slides);
  } else {
    card.appendChild(gallery);
    if (node.figures?.length) appendFigureControls(node, card, gallery);
    else if (!gallery.childElementCount) gallery.appendChild(element("p", "empty-hint", node.status_reason || "此节点暂未生成图件。请检查参数或上游数据。"));
    layoutGallery(gallery);
  }
  const metrics = element("div", "metrics-bar");
  Object.entries(node.metrics || {}).forEach(([key, value]) => metrics.appendChild(element("span", "metric-tag", `${key}: ${value}`)));
  const metricsSection = element("details", "node-metrics");
  metricsSection.append(element("summary", "panel-title", "指标"), metrics);
  panel.appendChild(metricsSection);
  const actions = element("div", "block-actions");
  if (node.block_id !== "export_sink") {
    const plus = element("button", "btn btn-snap-plus", "＋");
    plus.setAttribute("aria-label", "追加积木");
    plus.onclick = () => openBlockDrawer(node.node_id);
    const smith = element("button", "btn btn-amber", "工坊");
    smith.onclick = () => openSmithModal(node);
    actions.append(plus, smith);
  }
  if (!node.live_fit || node.fit_input_only) {
    const run = element('button', 'btn btn-execute', '▶');
    run.type = 'button';
    run.setAttribute('aria-label', node.live_fit ? '使用当前参数开始拟合' : '补算所需上游，只执行到当前积木');
    syncExecuteButton(run, node);
    run.onclick = () => executeSelected(node.node_id, run);
    actions.append(run);
  }
  head.appendChild(actions);
  return { preview: card, controls: shell };
}

function syncExecuteButton(button, node) {
  if (!button || !node) return;
  const blocker = node.live_fit ? node.live_fit_blocker || node.execution_blocker : node.execution_blocker;
  button.disabled = playing || !!blocker || (node.live_fit && !node.fit_waiting);
  button.title = blocker || button.getAttribute('aria-label');
}

async function executeSelected(id, button) {
  if (playing) return;
  playing = true;
  button.disabled = true;
  Live.stop();
  const task = ProjectStatus.begin('正在执行当前块及所需上游…');
  try {
    await Live.drained();
    await flushExportUpdates();
    const result = await followExecution(`/api/nodes/${encodeURIComponent(id)}/execute`, id);
    applyState(result.state, id);
    task.end('当前块执行结束');
  } catch (err) {
    try { applyState((await apiFetch('/api/workflow/state')).state, ACTIVE_NODE_ID); } catch (_) {}
    task.end('执行失败：' + err.message, true);
    showToast('执行失败：' + err.message, 4000);
  } finally {
    playing = false;
    syncExecuteButton(document.querySelector('.btn-execute'), APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID));
    Live.schedule();
  }
}

// Display units are local to the controls. Neither PATCHes nor saved recipes change units.
function paramUnits(node, spec) {
  const axis = node.energy_axis, name = spec.name;
  const axisBased = ['zoom_halfwidth','half_width','override_dispersion','expected_edge_eV','manual_nudge_eV'].includes(name);
  const mixed = (node.block_id === 'zlp_toolbox_pearson' || name.startsWith('toolbox_pearson_')) &&
    ['initial_guess','lower_bounds','upper_bounds'].includes(name.replace(/^toolbox_pearson_/,''));
  const native = axisBased ? axis?.native : mixed ? 'meV' : spec.label.match(/meV|eV/)?.[0];
  const unit = ['meV','eV'].includes(native) && ['meV','eV'].includes(axis?.display) ? axis.display : null;
  const factor = !unit || native === unit ? 1 : unit === 'meV' ? 1000 : .001;
  const scale = (v,k) => k === 1 || (name === 'search_ev' && v === -1) ? v : Number((v*k).toPrecision(15));
  return {unit, factor, mixed, show:v => scale(v,factor), store:v => scale(v,1/factor)};
}

function buildParamControlDOM(node, spec, value) {
  const nodeId = node.node_id, units = paramUnits(node,spec);
  if (['number','slider'].includes(spec.kind)) {
    value = units.show(value);
    spec = {...spec, freeNumericStep:spec.kind === 'slider' && !Number.isInteger(spec.step ?? 1)};
    for (const key of ['min_val','max_val','step']) if (spec[key] != null) spec[key] = units.show(spec[key]);
  }
  const row = document.createElement("div");
  const isWindows = spec.kind === "windows" || spec.name === "primary_windows";
  row.className = "param-row";

  const labelLine = document.createElement("div");
  labelLine.className = "param-label-line";

  const controlId = `param-${nodeId}-${spec.name}`;
  const lbl = document.createElement("label");
  lbl.htmlFor = controlId;
  const frameShift = spec.name === 'max_shift' && ['frame_stack', 'eels_spatial_integrate'].includes(node.block_id);
  lbl.textContent = (!frameShift && PARAM_LABELS[spec.name]) || spec.label.replace(/\s*[（(][^()（）]*实时[^()（）]*[）)]/g, "");
  if (units.unit) {
    lbl.textContent = /meV|eV/.test(lbl.textContent) ? lbl.textContent.replace(/meV|eV/g,units.unit) :
      `${lbl.textContent} (${units.mixed ? 'FWHM、中心: ' : ''}${units.unit}${spec.name === 'override_dispersion' ? '/ch' : ''})`;
  }
  lbl.title = [lbl.textContent, units.mixed && units.unit ? spec.description?.replaceAll('_meV','_'+units.unit) : spec.description].filter(Boolean).join(" · ");
  labelLine.appendChild(lbl);

  const valWrap = document.createElement("span");
  valWrap.style.display = "flex";
  valWrap.style.alignItems = "center";
  valWrap.style.gap = "4px";

  const tBadge = document.createElement("span");
  tBadge.className = "tier-tag" + (spec.tier === "light" ? "" : " tier-heavy");
  tBadge.textContent = "●";
  tBadge.title = `${spec.tier === 'light' ? '显示参数' : '计算参数'}；${node.live_fit ? '提交后自动拟合' : '点击 ▶ 后应用'}`;
  valWrap.appendChild(tBadge);

  const valDisplay = document.createElement("span");
  valDisplay.className = "param-val";
  // Numeric editing is commit-only; typing never starts an expensive computation.
  valWrap.appendChild(valDisplay);
  labelLine.appendChild(valWrap);
  row.appendChild(labelLine);

  if (isWindows) {
    const auxiliary = ['protect_windows','quiet_windows','upper_windows'].includes(spec.name);
    if (auxiliary) row.dataset.region = spec.name;
    const pick = auxiliary && node.spectrum_preview ? (button, accept) => {
      const view = document.getElementById('card-' + nodeId)?.querySelector('.spectrum-view');
      view?.pickRegion(button, spec.name, accept);
    } : null;
    row.appendChild(FitWindowUI.intervals({ value, label: lbl.textContent, id: controlId, pick,
      factor:units.factor, step:FitWindowUI.channelStep(node.energy_axis, units.unit || 'meV', node.window_editor?.x, units.factor),
      onCommit: windows => {
        if (spec.name === "primary_windows") stageWindows(nodeId, windows || [], false);
        else patchNodeParam(nodeId, { [spec.name]: windows });
      } }));
    if (spec.name === 'upper_windows') row.append(element('small', 'param-note', '紫色 · ' + spec.description));
    else if (auxiliary) row.append(element('small', 'param-note', spec.name === 'protect_windows'
      ? '橙色 · 拟合时避开，保留有效域内的净谱。' : '绿色 · 只标记确信无信号的区间。'));
    return row;
  }
  if (spec.kind === "q_background_ranges") {
    row.appendChild(ImageLineEditor.qRangesControl(controlId, node.q_background_size, value,
      ranges => patchNodeParam(nodeId, { [spec.name]: ranges })));
    return row;
  }
  if (["axes", "multiselect", "node_refs", "figure_refs"].includes(spec.kind)) {
    const choices = element("div", "multi-choices");
    choices.id = controlId;
    choices.setAttribute("role", "group");
    choices.setAttribute("aria-label", lbl.textContent);
    (spec.options || []).forEach(option => {
      const label = element("label", "multi-choice");
      const input = document.createElement("input");
      input.type = "checkbox"; input.value = option.value;
      input.checked = Array.isArray(value) && value.includes(option.value);
      label.title = `${option.label} · ${option.value}`;
      label.append(input, element("span", "", option.label));
      input.addEventListener("change", () => patchNodeParam(nodeId,
        { [spec.name]: Array.from(choices.querySelectorAll("input:checked")).map(i => i.value) }));
      choices.appendChild(label);
    });
    row.appendChild(choices);
    return row;
  } else if (spec.kind === "number") {
    row.appendChild(numericControl(nodeId, spec, value, lbl.textContent, units.store));
  } else if (spec.kind === "slider") {
    const number = numericControl(nodeId, spec, value, `${lbl.textContent} 数值`, units.store);
    valDisplay.replaceWith(number);
    const inp = document.createElement("input");
    inp.type = "range";
    inp.id = controlId;
    inp.min = String(spec.min_val ?? 0);
    inp.max = String(spec.max_val ?? 100);
    inp.step = String(spec.step ?? 1);
    inp.value = String(value);

    inp.addEventListener("input", () => {
      Live.stop();
      number.value = inp.value;
      number.setCommitted(inp.value);
    });

    inp.addEventListener("change", () => patchNodeParam(nodeId, { [spec.name]: units.store(Number(inp.value)) }));
    number.addEventListener("input", () => { if (number.value !== "" && number.validity.valid) inp.value = number.value; });
    row.appendChild(inp);
  } else if (spec.kind === "select" || spec.kind === "node_ref" || spec.kind === "dataset") {
    const sel = document.createElement("select");
    (spec.options || []).forEach((opt) => {
      const o = document.createElement("option");
      o.value = opt.value;
      o.textContent = opt.label;
      if (String(opt.value) === String(value)) o.selected = true;
      sel.appendChild(o);
    });
    sel.addEventListener("change", () => {
      const patch = { [spec.name]: sel.value };
      if (spec.name === "window_mode" && ["split", "default", "auto"].includes(sel.value)) {
        patch.primary_windows = "";
      }
      if (spec.name === 'fit_model' && sel.value === 'power' && FitWindowUI.parse(node.params_values.primary_windows).some(([a]) => a <= 0))
        showToast('Power 仅支持正能侧，请调整主窗或选择默认窗。');
      patchNodeParam(nodeId, patch);
    });
    row.appendChild(sel);
    if (spec.kind === "dataset") {
      const upload = element("input", ""); upload.type = "file"; upload.multiple = true;
      upload.accept = ".npy,.json"; upload.hidden = true;  // current trusted loader is NPY + sidecar JSON
      upload.setAttribute("aria-label", "上传真空零峰文件");
      const button = element("button", "btn", "上传真空文件"); button.type = "button";
      button.title = "直接上传 NPY + 同名 JSON；DM4 请先从导入页载入，再在此选择数据源";
      button.onclick = () => upload.click();
      upload.onchange = async () => {
        if (!upload.files.length) return;
        button.disabled = true;
        try {
          const data = new FormData(); Array.from(upload.files).forEach(file => data.append("files", file));
          const result = await apiFetch("/api/upload-files", { method: "POST", body: data });
          applyState(result.state, nodeId);
          const matches = result.datasets.filter(item => result.saved.includes(item.eels_file));
          if (matches.length === 1) await patchNodeParam(nodeId, { [spec.name]: matches[0].group_key, ref_node_id: "" });
          else showToast("已上传；请选择对应真空文件。文件须遵循同步采集命名规则。", 4000);
        } catch (error) { showToast("真空导入失败: " + error.message, 4000); }
        finally { button.disabled = false; }
      };
      row.append(button, upload);
    }
  } else if (spec.kind === "checkbox") {
    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = !!value;
    chk.style.width = "16px";
    chk.style.height = "16px";
    chk.addEventListener("change", () => {
      patchNodeParam(nodeId, { [spec.name]: chk.checked });
    });
    row.appendChild(chk);
  } else {
    const txt = document.createElement("input");
    txt.type = "text";
    txt.value = typeof value === "object" && value !== null ? JSON.stringify(value) : String(value ?? "");
    // These legacy text parameters encode one physical interval (two different wire formats).
    const comma = ['loss_window','noise_window'].includes(spec.name);
    const physicalPair = units.factor !== 1 && (comma || ['total_ev','range_ev'].includes(spec.name));
    function convertText(text, convert) {
      if (units.mixed && units.factor !== 1) {
        let vector;
        try { vector = JSON.parse(text); } catch { return null; }
        if (!Array.isArray(vector) || vector.length !== 4 || !vector.every(Number.isFinite)) return null;
        return JSON.stringify([vector[0],convert(vector[1]),vector[2],convert(vector[3])]);
      }
      if (!physicalPair || !text.trim()) return text;
      const pairs = comma ? [text.split(/[,，]/).map(s => s.trim() === '' ? NaN : Number(s))] : FitWindowUI.parse(text);
      if (pairs.length !== 1 || !Array.isArray(pairs[0]) || pairs[0].length !== 2 || !pairs[0].every(Number.isFinite) || pairs[0][0]>=pairs[0][1]) return null;
      return pairs[0].map(convert).join(comma ? ',' : '..');
    }
    txt.value = convertText(txt.value, units.show) ?? txt.value;
    txt.oninput = () => txt.setCustomValidity('');
    txt.addEventListener("change", () => {
      const stored = convertText(txt.value, units.store);
      if (stored === null) { txt.setCustomValidity(units.mixed ? '请按参数顺序输入四个有限数值的 JSON 数组' : '请输入递增的有效能量区间'); txt.reportValidity(); return; }
      patchNodeParam(nodeId, { [spec.name]: stored });
    });
    row.appendChild(txt);
  }
  if (spec.kind !== "slider") row.querySelector("input, select").id = controlId;
  if (node.block_id === 'zlp_fit' && ['fit_model','peak_shape','local_fit','spline_loss','power_mode'].includes(spec.name) && spec.description)
    row.append(element('small', 'param-note', spec.description));
  if (node.block_id === 'zlp_fit' && spec.name === 'refine' && value)
    row.append(element('small','param-note','平滑调节基础函数的局部倍率，只输出最外拟合窗之间的净谱。'));
  if (node.block_id === "eels_spatial_integrate" && spec.name === "register_members") {
    const note = element("small", "param-note", spec.description);
    note.id = controlId + "-note";
    row.querySelector("input").setAttribute("aria-describedby", note.id);
    row.appendChild(note);
    const applied = node.metrics?.["积分前对齐"];
    if (applied) row.appendChild(element("small", "param-note", `上次执行：${applied}`));
  }
  return row;
}

function numericControl(nodeId, spec, value, label, store) {
  const input = element("input", "param-number");
  input.type = "number"; input.required = true;
  if (spec.min_val != null) input.min = String(spec.min_val);
  if (spec.max_val != null) input.max = String(spec.max_val);
  // Fractional slider steps are a drag increment, not a loss of typed precision.
  input.step = spec.freeNumericStep ? "any" : String(spec.step ?? "any");
  input.value = String(value);
  input.setAttribute("aria-label", label);
  input.title = "输入后按 Enter 或移开焦点提交；输入过程中不重算";
  let committed = Number(value);
  input.setCommitted = next => { committed = Number(next); };
  const commit = () => {
    if (!input.reportValidity()) return;
    const next = Number(input.value);
    if (next === committed) return;
    committed = next;
    patchNodeParam(nodeId, { [spec.name]: store(next) });
  };
  input.addEventListener("change", commit);
  input.addEventListener("keydown", event => {
    if (event.key === "Enter") { event.preventDefault(); commit(); }
    if (event.key === "Escape") { input.value = String(committed); input.dispatchEvent(new Event("input")); }
  });
  return input;
}

const displayRangesId = (id, pane) => `display-ranges-${id}-${pane}`;
function displayRangesControls(node) {
  const section = element('details','display-ranges-controls');
  section.append(element('summary','panel-title','显示裁剪区间'));
  const unit = node.energy_axis?.display || 'meV', factor = unit === 'eV' ? .001 : 1;
  const step = FitWindowUI.channelStep(node.energy_axis,unit,node.window_editor?.x,factor);
  for (const [pane, label] of [['spectrum','原谱＋拟合'],['residual','残差']]) {
    const fullLabel = `${label}显示区间 (${unit})`;
    section.append(element('div','param-label',fullLabel), FitWindowUI.intervals({id:displayRangesId(node.node_id,pane),
      label:fullLabel, value:[], factor, step, onCommit: ranges => {
        const view = document.getElementById(`card-${node.node_id}`)?.querySelector('.spectrum-view');
        if (!view?.setDisplayRanges(pane,ranges || [])) showToast('显示区间须在实测能区内、递增且互不重叠。');
      }}));
  }
  return section;
}

function stageWindows(nodeId, windows, dragging) {
  Live.stop();
  document.getElementById(`card-${nodeId}`)?.querySelector(".spectrum-view")?.previewWindows(windows);
  document.getElementById(`param-${nodeId}-primary_windows`)?.setValues(windows);
  if (!dragging) {
    const mode = document.getElementById(`param-${nodeId}-window_mode`);
    if (mode) mode.value = "manual";
    return patchNodeParam(nodeId, {primary_windows: windows.length ? windows : "", window_mode: "manual"});
  }
}

function syncSearchInputs(node, keys) {
  for (const key of keys) {
    const control = document.getElementById(`param-${node.node_id}-${key}`);
    if (!control) continue;
    const value = node.params_values[key];
    control.value = value;
    const input = control.closest('.param-row')?.querySelector('input[type=number]');
    if (input) { input.value = value; input.setCommitted(value); }
  }
}

async function patchNodeParam(nodeId, patch) {
  const mounted = document.getElementById(`card-${nodeId}`);
  const zlp = APP_STATE.nodes.find(n => n.node_id === nodeId && n.block_id === 'zlp_energy_align');
  const searchKeys = zlp ? Object.keys(patch).filter(key => /^(reference_)?search_(lo|hi)_pct$/.test(key)) : [];
  if (searchKeys.length) {
    const prefix = searchKeys[0].startsWith('reference_') ? 'reference_' : '';
    const values = {...zlp.params_values, ...patch};
    if (values[`${prefix}search_lo_pct`] >= values[`${prefix}search_hi_pct`]) {
      syncSearchInputs(zlp, searchKeys);
      mounted?.querySelector('.geometry-editor')?.updateSearch(zlp.params_values);
      showToast('寻峰起点须小于终点。');
      return false;
    }
  }
  try {
    const res = await apiFetch(`/api/nodes/${encodeURIComponent(nodeId)}/params`, {
      method: "PATCH", body: JSON.stringify({params:patch}), statusText:"正在暂存参数…",
    });
    const previous = APP_STATE.nodes.find(n => n.node_id === nodeId);
    APP_STATE = res.state;
    const active = APP_STATE.nodes.find(n => n.node_id === ACTIVE_NODE_ID);
    renderScratchTree(APP_STATE.nodes);
    if (!active) return true;
    // Fit-window edits do not change the q overview or its handles.
    const fitWindowEdit = active.live_fit && patch.window_mode === 'manual' && 'primary_windows' in patch;
    // Keep focus, sliders, and published plots mounted while staging ordinary edits.
    if (active.node_id === nodeId && (!mounted?.isConnected ||
        previous.geometry_editor !== active.geometry_editor || JSON.stringify(previous.params_schema) !== JSON.stringify(active.params_schema) ||
        (active.geometry_editor && !fitWindowEdit && (!zlp || previous.params_values.ref_node_id !== active.params_values.ref_node_id)) ||
        active.stitch_editor || 'omitted_areas' in patch || 'vacuum_dataset_key' in patch ||
        'background_scope' in patch || 'background_q_ranges' in patch ||
        ('window_mode' in patch && patch.window_mode !== "manual"))) {
      renderActiveNode(false, fitWindowEdit);
    } else {
      const reason = document.querySelector("#node-inspector .status-strip");
      if (reason) { reason.textContent = active.status_reason; reason.hidden = active.status === "ok" || !active.status_reason; }
      if (active.node_id === nodeId && searchKeys.length) {
        syncSearchInputs(active, searchKeys);
        mounted?.querySelector('.geometry-editor')?.updateSearch(active.params_values);
      }
      syncExecuteButton(document.querySelector('.btn-execute'), active);
      syncTreeActions(); syncVisibleFigureControls();
    }
    Live.schedule();
    return true;
  } catch (err) {
    renderActiveNode();
    Live.schedule(); // A rejected edit must not strand an earlier, valid pending configuration.
    showToast("参数未暂存：" + err.message, 3500);
    return false;
  }
}

async function toggleFigureCheck(nodeId, slotId, checked, slidePage, target = "ppt") {
  try {
    const res = await apiFetch(`/api/nodes/${nodeId}/check-figure`, {
      method: "POST",
      body: JSON.stringify({ slot_id: slotId, checked, slide_page: slidePage, target }),
    });
    APP_STATE = res.state;
    syncVisibleFigureControls();
    renderExportSlides(res.state.export_cart || []);
  } catch (err) {
    syncVisibleFigureControls();
    showToast("勾选状态保存失败: " + err.message);
  }
}

function deletionScope(nodeId) {
  const nodes = APP_STATE?.nodes || [], dependents = new Map();
  nodes.filter(node => node.block_id !== "export_sink").forEach(node => comparisonInputs(node).forEach(id => {
    if (!dependents.has(id)) dependents.set(id, []);
    dependents.get(id).push(node.node_id);
  }));
  const removed = new Set([nodeId]), frontier = [nodeId];
  while (frontier.length) for (const id of dependents.get(frontier.pop()) || []) {
    if (!removed.has(id)) { removed.add(id); frontier.push(id); }
  }
  if (!nodes.some(n => n.block_id !== "export_sink" && !removed.has(n.node_id))) nodes.forEach(n => removed.add(n.node_id));
  return nodes.filter(node => removed.has(node.node_id));
}

function canReplaceNode(node) {
  return !!node && (node.can_replace ?? (!!node.parent_id && !node.is_root &&
    !["auto_partition", "eels_image_partition", "partition_area", "export_sink"].includes(node.block_id)));
}

function replaceSelectedNode() {
  const node = APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID);
  if (!canReplaceNode(node)) return;
  openBlockDrawer(node.parent_id, null, { ...node, datasetSignature: rootDatasetSignature() });
}

let outputActionPending = false;

function syncTreeActions() {
  const node = APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID);
  const release = document.getElementById("btn-release");
  release.hidden = !node?.can_release || !!node.running;
  release.disabled = release.hidden || outputActionPending;
  const checkpoint = document.getElementById("btn-checkpoint");
  const canSet = node?.can_checkpoint ?? (!!node?.shape?.length && !node.pending && !node.unavailable);
  checkpoint.textContent = node?.checkpoint ? "解除存档" : "设为存档点";
  checkpoint.disabled = outputActionPending || !node || node.running || node.is_endpoint || (!node.checkpoint && !canSet);
  checkpoint.title = node?.checkpoint ? (node.pinned ? "解除固定后，结果恢复普通释放规则" : "移除此尚未生效的存档标记") :
    canSet ? "固定当前块的结果，不会释放当前块" : "请先在此块点 ▶ 执行，生成可存档的结果";
  const replace = document.getElementById("btn-replace-selected");
  replace.disabled = !canReplaceNode(node);
  replace.title = replace.disabled ? "起点、分区及区域端口、终点不能直接替换" : "替换当前块，保留位置与后续连接；重置当前块参数";
  document.getElementById("btn-delete-selected").disabled = !node || !(node.can_delete ?? node.block_id !== "partition_area");
  const empty = !APP_STATE?.nodes.length;
  document.getElementById("btn-clear-tree").disabled = empty;
  const exportImage = document.getElementById("btn-export-workflow-image");
  exportImage.disabled = empty || exportImage.dataset.exporting === "true";
}

function clearTree() {
  if (PENDING_DELETE || !APP_STATE?.nodes.length) return;
  PENDING_DELETE = { kind: "clear", source: document.activeElement, busy: false, dataset: rootDatasetSignature() };
  document.getElementById("delete-error").hidden = true;
  showDeleteScope(APP_STATE.nodes);
  document.getElementById("delete-dialog").showModal();
}



function showDeleteScope(nodes) {
  const clearing = PENDING_DELETE.kind === "clear";
  const target = nodes.find(n => n.node_id === PENDING_DELETE.nodeId);
  const choice = document.getElementById("bypass-choice"), check = document.getElementById("keep-children");
  const hasChildren = !clearing && nodes.length > 1;
  choice.hidden = !hasChildren;
  check.disabled = !target?.can_bypass;
  if (choice.hidden || check.disabled) {
    check.checked = false;
    document.getElementById("delete-children").checked = true;
  }
  choice.onchange = () => showDeleteScope(nodes);
  const bypass = hasChildren && check.checked;
  document.getElementById("bypass-note").textContent = target?.can_bypass ?
    "保留的后续块将改接到当前块的上游，需重新执行。" :
    "此块是起点、分区端口或含引用关系，无法安全保留后续块。可取消，或确认同时删除后续块。";
  document.getElementById("delete-title").textContent = clearing ? "确认清空积木树" : "确认删除";
  document.getElementById("delete-message").textContent = clearing ?
    `清空全部 ${nodes.length} 个积木及终点？不删除数据和已保存的配方；确认后立即执行。` :
    bypass ? `仅删除「${blockLabel(target)}」，保留全部后续块？` : hasChildren ?
      `删除「${blockLabel(target)}」及其后续和依赖块，共 ${nodes.length} 个块？` : `仅删除「${blockLabel(target)}」？`;
  document.getElementById("delete-affected").replaceChildren(
    ...(bypass ? [target] : nodes).map(node => element("li", "", `${blockLabel(node)} · ${node.node_id}`)));
  PENDING_DELETE.scope = JSON.stringify(nodes.map(n => n.node_id).sort());
  PENDING_DELETE.canBypass = !!target?.can_bypass;
}

function deleteNode(nodeId) {
  if (PENDING_DELETE) return;
  const node = APP_STATE?.nodes.find(n => n.node_id === nodeId);
  if (!node || !(node.can_delete ?? (node.block_id !== "partition_area"))) return;
  PENDING_DELETE = { nodeId, source: document.activeElement, busy: false,
    dataset: rootDatasetSignature() };
  document.getElementById("delete-error").hidden = true;
  document.getElementById("keep-children").checked = !!node.can_bypass;
  document.getElementById("delete-children").checked = !node.can_bypass;
  showDeleteScope(deletionScope(nodeId));
  document.getElementById("delete-dialog").showModal();
}

function closeDeleteDialog() {
  const source = PENDING_DELETE?.source;
  document.getElementById("delete-dialog").close();
  PENDING_DELETE = null;
  const focus = source?.isConnected ? source : document.querySelector('.workflow-node[aria-current="step"]');
  focus?.focus({ preventScroll: true });
}

async function confirmNodeDeletion() {
  const pending = PENDING_DELETE;
  if (!pending || pending.busy) return;
  pending.busy = true;
  const confirm = document.getElementById("btn-confirm-delete"), cancel = document.getElementById("btn-cancel-delete");
  document.getElementById("bypass-choice").disabled = true;
  confirm.disabled = cancel.disabled = true;
  confirm.textContent = "正在删除…";
  const error = document.getElementById("delete-error");
  error.hidden = true;
  try {
    // Finish earlier writes; never delete a newly changed scope without showing it.
    await API_WRITE_QUEUE.catch(() => {});
    if (rootDatasetSignature() !== pending.dataset) throw new Error("数据集已切换，请取消后在当前数据集重新选择。");
    const clearing = pending.kind === "clear";
    const node = APP_STATE.nodes.find(n => n.node_id === pending.nodeId);
    if (!clearing && (!node || !(node.can_delete ?? (node.block_id !== "partition_area"))))
      throw new Error("此块已不存在或当前不可删除。");
    const affected = clearing ? APP_STATE.nodes : deletionScope(pending.nodeId);
    if (JSON.stringify(affected.map(n => n.node_id).sort()) !== pending.scope ||
        (!clearing && !!node.can_bypass !== pending.canBypass)) {
      showDeleteScope(affected);
      throw new Error("等待中的参数更新改变了删除范围，已刷新列表，请确认当前范围。");
    }
    const bypass = !clearing && document.getElementById('keep-children').checked;
    const res = await apiFetch(clearing ? "/api/workflow/clear" : `/api/nodes/${pending.nodeId}${bypass ? "?keep_children=true" : ""}`,
      clearing ? { method: "POST", body: JSON.stringify({ confirm: true }) } : { method: "DELETE" });
    applyState(res.state);
    closeDeleteDialog();
    showToast(clearing ? "已清空积木树" : bypass ? "已删除所选块，后续块已保留并改接" :
      affected.length > 1 ? "已删除所选块及其后续和依赖块" : "已删除所选块");
  } catch (err) {
    error.textContent = err.message; error.hidden = false;
  } finally {
    pending.busy = false;
    document.getElementById("bypass-choice").disabled = false;
    confirm.disabled = cancel.disabled = false;
    confirm.textContent = "确认删除";
  }
}

/* --- Right Export Cart & Rigid 1..9 PPT Grid Wireframe Renderer --- */
function renderExportSlides(cartItems) {
  const container = document.getElementById("export-slides-container");
  if (!container) return;
  const terminal = APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID);
  const keys = terminal?.params_values?.figure_keys || [];
  if (keys.length && terminal?.params_values?.selection_mode === "legacy") cartItems = APP_STATE.nodes.flatMap(n => [...n.figures,...(n.linked_figures || [])].map(f => ({ ...f, node_id: n.node_id })))
    .filter(f => keys.includes(`${f.node_id}::${f.slot_id}`));
  container.replaceChildren();
  if (!cartItems.length) {
    container.appendChild(element("p", "empty-hint", "在每张图旁勾选图片、数据或 PPT，Play 在终点统一执行。"));
    return;
  }
  const legacy = terminal?.params_values?.selection_mode === "legacy";
  container.appendChild(element("p", "export-selection-summary", legacy ? "旧配方交付设置保留；使用图旁勾选或全局设置后切换为独立导出。" :
    `末尾导出：图片 ${cartItems.filter(f => f.image_checked).length} · 数据 ${cartItems.filter(f => f.data_checked).length} · PPT ${cartItems.filter(f => f.checked).length}`));
  const pages = {};
  cartItems.filter(item => legacy || item.checked).forEach(item => (pages[item.slide_page || 1] ||= []).push(item));
  Object.keys(pages).sort((a, b) => Number(a) - Number(b)).forEach(page => {
    const all = pages[page];
    for (let start = 0; start < all.length; start += 9) {
      const items = all.slice(start, start + 9);
      const splits = GRID_SPLITS[items.length];
      const card = element("div", "slide-preview-card");
      card.appendChild(element("div", "slide-preview-title", `P${page}${start ? " · 续页 " + (start / 9 + 1) : ""} · ${items.length} 张图`));
      const mock = element("div", "slide-canvas-mock");
      let cursor = 0;
      splits.forEach(cols => {
        const row = element("div", "slide-mock-row");
        for (let c = 0; c < cols; c++) {
          const cell = element("div", "slide-mock-cell");
          const item = items[cursor++];
          if (!item.data_url) {
            cell.textContent = item.title; row.appendChild(cell); continue;
          }
          const image = document.createElement("img");
          image.src = item.data_url; image.alt = item.title; image.title = item.title;
          image.onclick = () => openLightbox(image.src, image.alt, image);
          cell.appendChild(image); row.appendChild(cell);
        }
        mock.appendChild(row);
      });
      card.appendChild(mock); container.appendChild(card);
    }
  });
}

/* --- Scratch '+' Block Drawer --- */
function closeBlockDrawer() {
  DRAWER_REQUEST_ID++;
  document.getElementById("drawer-modal").classList.remove("open");
}

async function openBlockDrawer(parentId, edge = null, replacement = null) {
  const requestId = ++DRAWER_REQUEST_ID;
  ACTIVE_DRAWER_PARENT = parentId;
  ACTIVE_DRAWER_EDGE = edge;
  ACTIVE_DRAWER_REPLACEMENT = replacement;
  try {
    const data = await apiFetch(parentId === null ? "/api/root-catalog" : `/api/catalog/${parentId}`);
    if (requestId !== DRAWER_REQUEST_ID) return;
    ACTIVE_DRAWER_BLOCKS = (data.blocks || []).filter(block => block.block_id !== "export_sink" &&
      (!(edge || replacement) || (!block.is_root && !["partition_area", "spatial_crop"].includes(block.block_id))) &&
      (!replacement || block.block_id !== replacement.block_id));
    if (replacement) ACTIVE_DRAWER_CAT = drawerGroup(replacement);
    const groups = drawerGroups();
    if (!groups.some(([key]) => key === ACTIVE_DRAWER_CAT)) ACTIVE_DRAWER_CAT = groups[0]?.[0] || null;
    document.getElementById("drawer-modal-title").textContent = replacement ? "替换选中积木" : parentId === null ? "新增独立起点" : edge ? "在连线中插入步骤" : "选择要拼接的积木块";
    document.getElementById("drawer-upstream-info").textContent = replacement ?
      `替换「${blockLabel(replacement)}」 · 保留位置、后续连接和下游设置；当前块参数重置，旧图件勾选清除。普通块需点 ▶，拟合块实时更新。输入轴 [${(data.upstream_axes || []).join(", ")}]` :
      parentId === null ? "新起点独立选择数据；不替换已有起点或分支。可先使用相同文件，再在导入中切换。" :
      `${edge ? `插入 ${parentId} → ${edge.child_id} · 只改这一条连线` : `追加 / 分叉于 ${parentId}`} · 输入轴 [${(data.upstream_axes || []).join(", ")}]`;
    renderDrawerTabs();
    renderDrawerGrid();
    document.getElementById("drawer-modal").classList.add("open");
  } catch (err) {
    if (requestId === DRAWER_REQUEST_ID) showToast("加载积木抽屉失败: " + err.message);
  }
}

const DRAWER_GROUPS = {
  ingest: { label: "导入与标定", categories: ["ingest"] },
  image: { label: "图像处理", categories: ["geometry", "integrate", "partition"] },
  background: { label: "背底扣除", categories: ["zlp", "spectral"] },
  physics: { label: "物理量计算", categories: ["physics"] },
  advisor: { label: "AI 直觉参谋", categories: ["advisor"] },
};

function drawerGroup(block) {
  return block.category_group || Object.keys(DRAWER_GROUPS).find(key => DRAWER_GROUPS[key].categories.includes(block.category)) || "background";
}

function drawerGroups() {
  return Object.entries(DRAWER_GROUPS).filter(([key]) =>
    (ACTIVE_DRAWER_PARENT === null ? key === "ingest" : key !== "ingest") &&
    ACTIVE_DRAWER_BLOCKS.some(block => drawerGroup(block) === key));
}

function renderDrawerTabs() {
  const tabs = document.getElementById("drawer-cat-tabs");
  tabs.replaceChildren();
  drawerGroups().forEach(([key, meta]) => {
    const button = element("button", "btn" + (ACTIVE_DRAWER_CAT === key ? " btn-primary" : ""), meta.label);
    button.onclick = () => { ACTIVE_DRAWER_CAT = key; renderDrawerTabs(); renderDrawerGrid(); };
    tabs.appendChild(button);
  });
}

function renderDrawerGrid() {
  const grid = document.getElementById("drawer-blocks-grid");
  const replacement = ACTIVE_DRAWER_REPLACEMENT, edge = ACTIVE_DRAWER_EDGE, parentId = ACTIVE_DRAWER_PARENT;
  grid.replaceChildren();
  const definition = DRAWER_GROUPS[ACTIVE_DRAWER_CAT];
  if (!definition) { grid.appendChild(element("p", "empty-hint", "此位置暂无可追加的处理块。")); return; }
  const blocks = ACTIVE_DRAWER_BLOCKS.filter(block => drawerGroup(block) === ACTIVE_DRAWER_CAT);
  blocks.sort((a, b) => {
    const rank = block => { const i = definition.categories.indexOf(block.category); return i < 0 ? 99 : i; };
    return rank(a) - rank(b);
  });
  let section = "", submitting = false;
  blocks.forEach(blk => {
    const subsection = blk.category_section || (blk.category === "zlp" ? "零峰" : "远端");
    if (ACTIVE_DRAWER_CAT === "background" && subsection !== section) {
      grid.appendChild(element("h4", "drawer-section-title", subsection)); section = subsection;
    }
    const item = element("div", "drawer-item" + (blk.compatible ? "" : " incompatible"));
    const add = element("button", "drawer-add", blockLabel(blk));
    if (!blk.compatible) add.title = blk.compatibility_reason || "待上游执行后检查条件";
    const badge = element("span", "cat-badge", ACTIVE_DRAWER_CAT === "background" ? subsection : definition.label);
    badge.style.color = blk.color || "#475569"; badge.style.background = blk.tint || "#F1F5F9";
    const details = element("details", "drawer-description");
    details.append(element("summary", "", "简介"), element("p", "", blk.summary || ""),
      element("small", "", blk.compatible ? blk.produces_desc || "" : blk.compatibility_reason || ""));
    details.addEventListener("click", event => event.stopPropagation());
    item.append(badge, add, details);
    if (!blk.compatible) item.appendChild(element("small", "", replacement ? "可替换 · 当前不可执行" : "可添加 · 当前不可执行"));
    item.addEventListener("click", async () => {
      if (submitting) return;
      submitting = true; add.disabled = true;
      if (!replacement) closeBlockDrawer();
      try {
        if (replacement) {
          await API_WRITE_QUEUE.catch(() => {});
          const target = APP_STATE.nodes.find(n => n.node_id === replacement.node_id);
          if (!canReplaceNode(target) || target.block_id !== replacement.block_id || target.parent_id !== replacement.parent_id ||
              rootDatasetSignature() !== replacement.datasetSignature)
            throw new Error("所选块或数据集已改变，请关闭抽屉后重新选择替换");
        }
        const url = replacement ? `/api/nodes/${replacement.node_id}/replace` : parentId === null ? "/api/roots" : edge ? "/api/edges/insert" : "/api/nodes";
        const res = await apiFetch(url, { method: "POST",
          body: JSON.stringify(replacement ? { block_id: blk.block_id } : { parent_id: parentId, block_id: blk.block_id, ...(edge || {}) }) });
        closeBlockDrawer();
        applyState(res.state, res.replaced_node_id || res.added_node_id);
        showToast(replacement ? `已替换为：${blockLabel(blk)}` : `已拼接积木：${blockLabel(blk)}`);
      } catch (err) { showToast((replacement ? "替换失败: " : "拼接失败: ") + err.message, 3500); }
      finally { submitting = false; add.disabled = false; }
    });
    grid.appendChild(item);
  });
}

/* --- Pi Agent Temporary Block Smith Modal --- */
function openSmithModal(node) {
  ACTIVE_SMITH_PARENT = node.node_id;
  document.getElementById("smith-claim-check").textContent = JSON.stringify(node.claim_check || {});
  document.getElementById("smith-verify-feedback").style.display = "none";
  document.getElementById("smith-modal").classList.add("open");
  // Reopening the workshop must not replace code that was already generated or edited.
  if (!document.getElementById("smith-code-editor").value.trim()) generateSmithCode();
}

async function generateSmithCode() {
  const prompt = document.getElementById("smith-prompt-input").value.trim();
  const editor = document.getElementById("smith-code-editor"), button = document.getElementById("btn-smith-generate");
  if (!prompt || !ACTIVE_SMITH_PARENT || button.disabled) return;
  const before = editor.value;
  button.disabled = true;
  try {
    const res = await apiFetch("/api/agent/forge-template", {
      method: "POST",
      body: JSON.stringify({ parent_id: ACTIVE_SMITH_PARENT, prompt }),
    });
    if (editor.value === before) {
      editor.value = res.code;
      editor.dataset.templatePrompt = prompt;
    }
    else showToast("生成期间代码已被修改，未覆盖；需要替换请再次点击生成", 4000);
  } catch (err) {
    showToast("生成代码失败: " + err.message);
  } finally {
    button.disabled = false;
  }
}

async function verifyOrAttachTempBlock(attachToTree) {
  const {value: code, dataset: {templatePrompt}} = document.getElementById("smith-code-editor");
  const fb = document.getElementById("smith-verify-feedback");
  try {
    const res = await apiFetch("/api/agent/verify-temp-block", {
      method: "POST", previewOnly: !attachToTree,
      body: JSON.stringify({ parent_id: ACTIVE_SMITH_PARENT, code, template_prompt: templatePrompt, attach_to_tree: attachToTree }),
    });
    const hc = res.hardcoded_warnings || [];
    const hcMsg = hc.length
      ? `（提示：检测到 ${hc.length} 处数值常量如 ${hc[0].value}，建议转正前确认为滑块参数）`
      : "（未发现待提示的数值常量，仍需人工复核）";
    fb.style.display = "block";
    fb.style.background = "#F0FDF4";
    fb.style.color = "#166534";
    fb.textContent = `✓ 契约干跑通过！产出积木 [${res.title}] ${hcMsg}`;
    document.getElementById("smith-promote-title").value = res.title.replace(/\s*\(临时块\)\s*/, "") + " (正式版)";
    if (attachToTree) {
      applyState(res.state);
      document.getElementById("smith-modal").classList.remove("open");
      showToast("已将临时块挂载到画布！");
    }
  } catch (err) {
    fb.style.display = "block";
    fb.style.background = "#FEF2F2";
    fb.style.color = "#B91C1C";
    fb.textContent = "✕ " + err.message;
  }
}

async function promoteTempBlock() {
  const {value: code, dataset: {templatePrompt}} = document.getElementById("smith-code-editor");
  const title = document.getElementById("smith-promote-title").value.trim() || "自定义转正积木";
  const category = document.getElementById("smith-promote-cat").value;
  try {
    const res = await apiFetch("/api/agent/promote-block", {
      method: "POST",
      body: JSON.stringify({
        parent_id: ACTIVE_SMITH_PARENT,
        code,
        template_prompt: templatePrompt,
        title,
        category,
        attach_to_tree: true,
      }),
    });
    applyState(res.state);
    document.getElementById("smith-modal").classList.remove("open");
    showToast(res.promoted.warning || `已转正入库：${res.promoted.title}（已同步写入 .pi/skills/）`, 3500);
  } catch (err) {
    showToast("转正失败: " + err.message, 3500);
  }
}

function showBlockInfo(nodeId) {
  const node = APP_STATE?.nodes.find(n => n.node_id === nodeId);
  if (!node) return;
  document.getElementById("block-info-title").textContent = blockLabel(node);
  document.getElementById("block-info-summary").textContent = node.summary || node.title;
  document.getElementById("block-info-axes").textContent = `轴: ${(node.axes || []).join(", ")} · 形状: ${(node.shape || []).join(" × ")}`;
  document.getElementById("block-info-metrics").replaceChildren(...Object.entries(node.metrics || {}).map(([key, value]) => element("span", "metric-tag", `${key}: ${value}`)));
  const dialog = document.getElementById("block-info-dialog");
  if (!dialog.open) dialog.showModal();
}

function openLightbox(url, title, source = document.activeElement) {
  LIGHTBOX_SOURCE = source;
  const img = document.getElementById("lightbox-img");
  img.src = url;
  img.alt = title;
  document.getElementById("lightbox-modal").classList.add("open");
  document.getElementById("btn-close-lightbox").focus();
}

function closeLightbox() {
  document.getElementById("lightbox-modal").classList.remove("open");
  if (LIGHTBOX_SOURCE?.isConnected) LIGHTBOX_SOURCE.focus();
}

function rootDatasetSignature() {
  return JSON.stringify([APP_STATE?.active_dataset?.group_key,
    ...(APP_STATE?.nodes || []).filter(n => n.is_root).map(n => [n.node_id, n.dataset?.group_key])]);
}

async function flushExportUpdates() {
  // Wait for staged configuration writes, never start computations here.
  await API_WRITE_QUEUE.catch(() => {});
}

function renderExportSettings() {
  const settings = APP_STATE?.export_settings || {image_format:"png",data_format:"npy"};
  document.getElementById("export-image-format").value = settings.image_format;
  document.getElementById("export-data-format").value = settings.data_format;
}

function syncVisibleFigureControls() {
  const node = APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID);
  const figures = [...(node?.figures || []), ...(node?.linked_figures || [])];
  document.querySelectorAll("#active-node-root .fig-item, #active-node-root .linked-export").forEach(item => {
    const figure = figures.find(f => f.slot_id === item.dataset.slotId);
    if (figure) syncFigureToolbar(item, figure);
  });
}

async function updateExportSettings() {
  const controls = [document.getElementById("export-image-format"), document.getElementById("export-data-format")];
  const settings = {image_format: controls[0].value, data_format: controls[1].value};
  controls.forEach(control => { control.disabled = true; });
  try {
    const result = await apiFetch("/api/export/settings", {method:"PATCH",body:JSON.stringify(settings)});
    APP_STATE = result.state;
    renderExportSettings(); syncVisibleFigureControls();
    document.querySelector(".spectrum-view")?.dispatchEvent(new Event("measure-export"));
    renderExportSlides(APP_STATE.export_cart || []);
  } catch (error) { renderExportSettings(); showToast("导出设置失败: " + error.message); }
  finally { controls.forEach(control => { control.disabled = false; }); }
}

function figureDownloadName(disposition, node, slotId, target, format) {
  const plain = disposition.match(/\bfilename\s*=\s*(?:"([^"]+)"|([^;\s]+))/i);
  let filename = plain?.[1] || plain?.[2];
  const encoded = disposition.match(/\bfilename\*\s*=\s*utf-8'[^']*'([^;]+)/i)?.[1];
  if (encoded) {
    try { filename = decodeURIComponent(encoded.trim()); } catch { /* use the plain name or the local label */ }
  }
  if (target === "image") return filename || `EELS_Figure.${format}`;
  // An older running service may still send the original generic name.
  if (/\.zip$/i.test(filename || "") && !/^EELS_Figure(?:_(?:npy|mat|txt))?\.zip$/i.test(filename)) {
    return filename;
  }
  const labels = {linked_eels: "EELS", linked_haadf: "HAADF", linked_fit: "原谱与拟合", linked_residual: "残差"};
  const figure = [...(node?.figures || []), ...(node?.linked_figures || [])].find(f => f.slot_id === slotId);
  const safe = value => [...value.replace(/[^\p{L}\p{N}_-]+/gu, "_").replace(/^[_-]+/, "")]
    .slice(0, 32).join("").replace(/[_-]+$/, "") || "figure";
  return `${safe((node && blockLabel(node)) || "积木")}-${safe(labels[slotId] || figure?.title || slotId)}.zip`;
}

async function downloadFigure(nodeId, slotId, target, button) {
  if (button.closest('.spectrum-view[data-fit-refreshing]')) {
    showToast('正在更新此位置的拟合曲线，请稍后导出。');
    return;
  }
  button.dataset.exporting = "true";
  button.disabled = true;
  const dataset = rootDatasetSignature();
  const wholeFitField = target === 'data' && ['linked_fit','linked_residual'].includes(slotId);
  const indices = !wholeFitField && button.closest('.spectrum-view')?.exportIndices?.();
  const query = indices ? '&indices=' + encodeURIComponent(JSON.stringify(indices)) : '';
  const task = ProjectStatus.begin(target === "image" ? "正在导出图片…" : "正在导出数据与说明…");
  try {
    await flushExportUpdates();
    if (rootDatasetSignature() !== dataset) throw new Error("数据来源已切换，请重新选择图件");
    const node = APP_STATE.nodes.find(n => n.node_id === nodeId);
    if (node?.pending) throw new Error(node.live_fit ? '图件待更新，请等实时拟合完成' : '图件待更新，请先点 ▶ 执行当前块');
    const format = APP_STATE?.export_settings?.[`${target}_format`] || (target === "image" ? "png" : "npy");
    const response = await fetch(`/api/nodes/${encodeURIComponent(nodeId)}/figures/${encodeURIComponent(slotId)}/export?format=${format}${query}`);
    if (!response.ok) throw new Error((await response.json()).detail || "图件数据导出失败");
    const filename = figureDownloadName(response.headers.get("Content-Disposition") || "", node, slotId, target, format);
    downloadBlob(await response.blob(), filename);
    task.end(target === "image" ? "已生成图片。" : "已生成数据与说明。");
    showToast(target === "image" ? "已导出图片，不改变流程勾选。" : "已导出数据与说明，不改变流程勾选。", 3500);
  } catch (error) { task.end(error.message, true); showToast("导出失败: " + error.message, 4500); }
  finally { delete button.dataset.exporting; button.disabled = APP_STATE.nodes.find(n => n.node_id === nodeId)?.can_export === false; }
}

async function downloadWorkflowImage(event) {
  const button = event.currentTarget;
  button.dataset.exporting = "true";
  button.disabled = true;
  try {
    await flushExportUpdates();
    await document.fonts.ready;
    if (TREE_LAYOUT_FRAME) {
      cancelAnimationFrame(TREE_LAYOUT_FRAME);
      TREE_LAYOUT_FRAME = 0;
      layoutWorkflow();
    }
    const format = APP_STATE?.export_settings?.image_format === "svg" ? "svg" : "png";
    const image = await WorkflowImage.create(document.querySelector("#tree-canvas-root .tree-content"), format);
    downloadBlob(image, `EELS_Workflow.${format}`);
    showToast("已导出流程图。");
  } catch (err) {
    showToast("流程图导出失败：" + err.message, 4500);
  } finally {
    delete button.dataset.exporting;
    syncTreeActions();
    if (!button.disabled && document.activeElement === document.body) button.focus();
  }
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = filename;
  document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

// Shared by manual Play and backend Pi: only animate actual engine progress.
function showRunProgress(progress, base = APP_STATE) {
  if (!base || !progress) return;
  const nodes = progress.nodes.map(n => {
    const saved = base.nodes.find(b => b.node_id === n.node_id) || {};
    return {...saved,...n, running:n.node_id === progress.current, spectrum_preview:false,
      geometry_editor:false, figures:[], linked_figures:[], can_export:false,
      status_reason:n.node_id === progress.current ? "正在执行：" + blockLabel(n) : "", status:"running"};
  });
  setTreeFlow(progress.current);
  applyState({...base,nodes,export_cart:[]},progress.current,false);
  document.getElementById("card-"+progress.current)?.closest(".figure-stage")?.setAttribute("aria-busy","true");
  document.querySelector("#tree-canvas-root .is-running")?.scrollIntoView({block:"nearest",inline:"nearest"});
}

// Poll a small immutable progress projection only during an explicit run. Never read live arrays.
async function followExecution(url, requestedNode = null) {
  const base = APP_STATE, workspace = document.querySelector(".workspace");
  const priority = [...document.querySelectorAll("#tree-canvas-root .workflow-node")]
    .map(b => [b.getBoundingClientRect().y, b.dataset.nodeId]).sort((a,b) => a[0]-b[0]).map(a=>a[1]);
  workspace.inert = true;
  const controller = new AbortController();
  let timer, previous;
  async function poll() {
    try {
      const response = await fetch("/api/workflow/progress", {signal:controller.signal});
      const {progress} = await response.json();
      if (progress && !controller.signal.aborted && JSON.stringify(progress) !== previous) {
        previous = JSON.stringify(progress);
        showRunProgress(progress, base);
      }
    } catch (_) { /* progress must not interrupt computation */ }
    if (!controller.signal.aborted) timer = setTimeout(poll,160);
  }
  timer = setTimeout(poll,80);
  try {
    if (requestedNode) setTreeFlow(requestedNode);
    return await apiFetch(url, {method:"POST", body:JSON.stringify({priority}), allowZip:true,statusText:"正在执行流程…"});
  } finally {
    controller.abort(); clearTimeout(timer); workspace.inert = false;
    setTreeFlow(null);
    document.querySelector(".figure-stage").removeAttribute("aria-busy");
  }
}

/* --- Event Bindings --- */
document.addEventListener("DOMContentLoaded", () => {
  // Parameter drags have a local, uncommitted phase. A late worker response
  // must not replace its slider/geometry SVG before pointerup commits it.
  document.addEventListener('pointerdown', e => {
    if (!e.isPrimary || e.button || e.ctrlKey || !e.target.closest(
      '.params-box input[type=range], .geometry-editor svg:not([data-readonly]), [data-stitch-edit], .local-spectrum-plot [data-window]')) return;
    editingPointer = e.pointerId;
    Live.stop();
  }, true);
  const endEdit = e => {
    if (e.pointerId === editingPointer) { editingPointer = null; Live.schedule(); }
  };
  for (const type of ['pointerup','pointercancel','lostpointercapture']) document.addEventListener(type, endEdit, true);
  window.addEventListener('pagehide', Live.stop);
  bootstrap(bindRecipeLibrary());
  ["export-image-format", "export-data-format"].forEach(id => document.getElementById(id).addEventListener("change", updateExportSettings));
  const tree = document.getElementById("tree-canvas-root");
  bindTreePan(tree);
  new ResizeObserver(scheduleTreeLayout).observe(tree);
  document.fonts.ready.then(scheduleTreeLayout);
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    if (document.querySelector('dialog[open]')) return; // native dialog handles Escape/focus
    if (document.getElementById("lightbox-modal").classList.contains("open")) closeLightbox();
    else { closeBlockDrawer(); document.getElementById("smith-modal").classList.remove("open"); }
    document.getElementById("export-options").open = false;
  });

  document.getElementById("btn-add-root").addEventListener("click", () => openBlockDrawer(null));
  document.getElementById("btn-add-endpoint").addEventListener("click", async event => {
    const button = event.currentTarget; button.disabled = true;
    try {
      const result = await apiFetch("/api/endpoints", { method: "POST", body: "{}" });
      applyState(result.state, result.added_node_id); showToast("已添加右侧终点，仅连接各分支最右端块；Play 才导出");
    } catch (error) { showToast("添加终点失败: " + error.message, 4000); }
    finally { button.disabled = false; }
  });
  ImportUI.init({ api: apiFetch, state: applyState, status: ProjectStatus.set });
  document.getElementById("btn-close-block-info").onclick = () => document.getElementById("block-info-dialog").close();
  document.getElementById("btn-release").onclick = async event => {
    if (event.currentTarget.disabled || outputActionPending) return;
    const nid = ACTIVE_NODE_ID;
    outputActionPending = true;
    syncTreeActions();
    try {
      await flushExportUpdates();
      const res = await apiFetch(`/api/nodes/${encodeURIComponent(nid)}/release`, {method:"POST"});
      applyState(res.state, ACTIVE_NODE_ID, false);
      showToast("已释放当前块的结果；保留导出勾选和 PPT 页码。");
    } catch (e) { showToast(e.message,4000); }
    finally { outputActionPending = false; syncTreeActions(); }
  };
  document.getElementById("btn-checkpoint").onclick = async event => {
    if (event.currentTarget.disabled || outputActionPending) return;
    const n = APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID);
    if (!n) return;
    const enabled = !n.checkpoint;
    if (enabled && !confirm("固定当前块的结果并封存上游路径？当前块不会释放；已消费的上游结果可能释放，若释放了导入起点，恢复它须先解除存档并重新上传。")) return;
    outputActionPending = true;
    syncTreeActions();
    try {
      const res = await apiFetch(`/api/nodes/${encodeURIComponent(n.node_id)}/checkpoint?enabled=${enabled}`, {method:"PUT"});
      applyState(res.state, ACTIVE_NODE_ID);
      showToast(enabled ? "已设为存档点，当前块的结果已固定。" : "已解除存档，结果恢复普通释放规则。");
    } catch (e) { showToast(e.message,4000); }
    finally { outputActionPending = false; syncTreeActions(); }
  };
  document.getElementById("btn-replace-selected").onclick = replaceSelectedNode;
  document.getElementById("btn-delete-selected").onclick = () => deleteNode(ACTIVE_NODE_ID);
  document.getElementById("btn-clear-tree").onclick = clearTree;
  document.getElementById("btn-export-workflow-image").onclick = downloadWorkflowImage;



  document.getElementById("btn-cancel-delete").onclick = closeDeleteDialog;
  document.getElementById("btn-confirm-delete").onclick = confirmNodeDeletion;
  document.getElementById("delete-dialog").addEventListener("cancel", event => {
    event.preventDefault();
    if (!PENDING_DELETE?.busy) closeDeleteDialog();
  });

  // Modals close
  document.getElementById("btn-close-drawer").onclick = closeBlockDrawer;
  document.getElementById("btn-close-smith").onclick = () =>
    document.getElementById("smith-modal").classList.remove("open");
  document.getElementById("btn-close-lightbox").onclick = closeLightbox;

  document.getElementById("btn-smith-generate").onclick = generateSmithCode;
  document.getElementById("btn-smith-dryrun").onclick = () => verifyOrAttachTempBlock(false);
  document.getElementById("btn-smith-attach-temp").onclick = () => verifyOrAttachTempBlock(true);
  document.getElementById("btn-smith-promote").onclick = promoteTempBlock;

  document.getElementById("btn-play").onclick = async () => {
    const button = document.getElementById("btn-play");
    button.disabled = true;
    playing = true;
    Live.stop();
    const task = ProjectStatus.begin("正在执行整棵积木树…");
    try {
      await Live.drained();
      await flushExportUpdates();
      const result = await followExecution("/api/play");
      let message;
      if (result instanceof Blob) {
        downloadBlob(result, "EELS_Outputs.zip");
        const state = (await apiFetch("/api/workflow/state")).state;
        applyState(state, state.export_node || ACTIVE_NODE_ID);
        message = "整树执行完成，已生成导出包；跳过项和警告见 outputs.json。";
      } else {
        applyState(result.state, result.state.export_node || ACTIVE_NODE_ID);
        message = `全局 Play：已执行 ${result.update.recomputed_nodes.length} 个，跳过 ${Object.keys(result.update.skipped).length} 个；无终点，不导出。`;
      }
      task.end(message); showToast(message, 4500);
    } catch (err) {
      // Export validation can fail after the new results have already been published.
      try { applyState((await apiFetch("/api/workflow/state")).state, ACTIVE_NODE_ID); } catch (_) {}
      task.end("Play 失败：" + err.message, true); showToast(err.message, 4500);
    }
    finally {
      playing = false;
      button.disabled = false;
      syncExecuteButton(document.querySelector('.btn-execute'), APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID));
      // Play may leave a fit pending, but never starts a second run implicitly.
    }
  };
});
