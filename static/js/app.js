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
const lightDebounceTimers = {};
let ACTIVE_DRAWER_EDGE = null;
let LIGHTBOX_SOURCE = null;
let PENDING_DELETE = null;
let API_WRITE_QUEUE = Promise.resolve();
const PENDING_LIGHT_UPDATES = new Map();
const FIT_WINDOW_UPDATES = new Map();
let TREE_SIGNATURE = "";
let TREE_LAYOUT_FRAME = 0;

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
  search_hi_pct: "寻峰终点 (%)", rezero_axis: "零峰归零", zoom_halfwidth: "显示半宽",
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

async function apiFetch(url, options = {}) {
  const { statusText, onUploadProgress, fitAttempt, ...fetchOptions } = options;
  const request = async () => {
    const text = statusText || (url.includes("/params") ? "正在更新参数…" : "正在处理…");
    const task = ProjectStatus.begin(text);
    try {
      if (fitAttempt) {
        fitAttempt.status = task;
        if (!fitAttempt.obsolete) {
          const res = await fetch(fitAttempt.url, {method:'POST'});
          if (!res.ok) throw new Error(`拟合任务未启动 (${res.status})`);
          fitAttempt.token = (await res.json()).token;
          if (!fitAttempt.token) throw new Error('拟合任务未返回标识，请重试');
        }
        if (fitAttempt.obsolete) { task.end('已切换到新的拟合窗口'); return {cancelled:true}; }
        if (fitAttempt.paused) signalFit(fitAttempt, 'pause');
        fetchOptions.body = JSON.stringify({...JSON.parse(fetchOptions.body), fit_job:fitAttempt.token});
      }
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
        result = await res.json();
      }
      task.end(); return result;
    } catch (error) { task.end("处理失败：" + error.message, true); throw error; }
  };
  if (options.method && options.method !== "GET") {
    const operation = API_WRITE_QUEUE.catch(() => {}).then(request);
    API_WRITE_QUEUE = operation;
    return operation;
  }
  return request();
}

async function bootstrap() {
  try {
    const data = await apiFetch("/api/bootstrap");
    CATEGORIES = data.categories || {};
    const badge = document.getElementById("pi-status-badge");
    badge.textContent = data.pi_env?.pi_cli_found ? "Pi CLI 已连接" : "受限沙盒模具模式";
    populateRecipes(data.recipes);
    ImportUI.restoreQueue(data.import_queue);
    applyState(data.state);
  } catch (err) {
    showToast("初始化失败: " + err.message, 4000);
  }
}

function populateRecipes(recipes) {
  const sel = document.getElementById("recipe-select");
  sel.innerHTML = '<option value="">— 选择已存自动线加载 —</option>';
  (recipes || []).forEach((r) => {
    const opt = document.createElement("option");
    opt.value = r.filename;
    opt.textContent = `${r.name} (${r.node_count}步)`;
    sel.appendChild(opt);
  });
}

function applyState(state, preferredNode = null) {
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
  // Drafts of blocks that no longer exist can never be committed; left queued they block Play.
  const kept = new Set(nodes.map(n => n.node_id));
  cancelNodeUpdates((APP_STATE?.nodes || []).filter(n => !kept.has(n.node_id)));
  APP_STATE = state;
  document.getElementById('recipe-select').value = state.recipe_filename || '';
  renderExportSettings();
  renderScratchTree(nodes);
  renderActiveNode();
  renderExportSlides(state.export_cart || []);
}

function selectActiveNode(nodeId) {
  if (nodeId !== ACTIVE_NODE_ID && FIT_WINDOW_UPDATES.has(ACTIVE_NODE_ID)) {
    return flushFitWindows(ACTIVE_NODE_ID).then(() => selectActiveNode(nodeId))
      .catch(error => showToast("拟合参数未提交，暂未切换积木：" + error.message, 4000));
  }
  ACTIVE_NODE_ID = nodeId;
  document.querySelectorAll(".workflow-node").forEach((button) => {
    const active = button.dataset.nodeId === nodeId;
    button.classList.toggle("active", active);
    button.closest(".workflow-node-card").classList.toggle("is-active", active);
    if (active) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
  renderActiveNode();
  renderExportSlides(APP_STATE?.export_cart || []);
}

function renderActiveNode() {
  syncTreeActions();
  const root = document.getElementById("active-node-root");
  const previousCard = root.querySelector(".block-card");
  const zoomedPlot = previousCard?.querySelector(".spectrum-view")?.dataset.zoom;
  const inspector = document.getElementById("node-inspector");
  const sameNode = previousCard?.id === `card-${ACTIVE_NODE_ID}`;
  const scrollTop = sameNode ? inspector.querySelector(".params-panel")?.scrollTop || 0 : 0;
  const openSections = sameNode ? Array.from(inspector.querySelectorAll("details[open]")).map(el => el.className) : [];
  const node = APP_STATE?.nodes?.find((n) => n.node_id === ACTIVE_NODE_ID);
  const storage = document.getElementById("control-storage");
  storage.appendChild(document.getElementById("dataset-controls"));
  previousCard?.querySelectorAll('.spectrum-view,.geometry-editor,.curve-preview').forEach(view => view.dispose?.());
  root.replaceChildren();
  inspector.replaceChildren(document.getElementById("project-status"));
  if (!node) {
    const panel = element("div", "params-panel");
    panel.appendChild(document.getElementById("dataset-controls"));
    inspector.appendChild(panel);
    ImportUI.sync(null, null);
    root.textContent = "积木树为空。请选择文件并应用导入，或从“＋起点”开始。";
    return;
  }
  const viewSource = JSON.stringify([APP_STATE.active_dataset?.group_key, node.dataset?.group_key, node.block_id]);
  const { preview, controls } = buildBlockCardDOM(node, sameNode && previousCard.viewSource === viewSource ? previousCard.views : {});
  preview.viewSource = viewSource;
  root.appendChild(preview);
  inspector.appendChild(controls);
  if (sameNode && zoomedPlot) preview.querySelector(".spectrum-view")?.openZoom(zoomedPlot);
  const draft = FIT_WINDOW_UPDATES.get(node.node_id)?.windows;
  if (draft) showFitWindowDraft(node.node_id, draft);
  if (node.is_root) ImportUI.sync(node.node_id, node.dataset, node.params_values);
  inspector.querySelectorAll("details").forEach(el => {
    el.open = openSections.includes(el.className);
  });
  inspector.querySelector(".params-panel").scrollTop = scrollTop;
}

/* --- Compact Branching Workflow Navigator --- */
function comparisonInputs(node) {
  if (node.block_id === "export_sink") {
    if (node.input_ids) return node.input_ids;
    const producers = (APP_STATE?.nodes || []).filter(n => n.block_id !== "export_sink");
    const upstream = new Set(producers.flatMap(n => comparisonInputs(n)));
    return producers.filter(n => !upstream.has(n.node_id)).map(n => n.node_id);
  }
  return [...new Set([node.parent_id, ...(node.params_values?.ref_node_ids || []), node.params_values?.ref_node_id].filter(Boolean))];
}

function renderScratchTree(nodes) {
  const root = document.getElementById("tree-canvas-root");
  // Parameters/figures do not change the tree. Keep DOM, focus, scroll and animations.
  const signature = JSON.stringify(nodes.map(n => [n.node_id, n.parent_id, n.block_id, n.title, n.color,
    n.status, n.status_reason, n.is_temporary, n.unavailable, n.dataset?.group_key, comparisonInputs(n)]));
  if (signature === TREE_SIGNATURE && root.firstChild) {
    root.querySelectorAll(".workflow-node").forEach(button => {
      const active = button.dataset.nodeId === ACTIVE_NODE_ID;
      button.classList.toggle("active", active);
      button.closest(".workflow-node-card").classList.toggle("is-active", active);
      if (active) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    });
    return;
  }
  TREE_SIGNATURE = signature;
  const scroll = [root.scrollLeft, root.scrollTop];
  root.replaceChildren();
  document.getElementById("workflow-node-count").textContent = `${nodes.length} 步`;
  const canvas = element("div", "tree-content"), main = element("div", "tree-main");
  const byId = new Map(nodes.map(n => [n.node_id, n]));
  const children = Object.fromEntries(nodes.map(n => [n.node_id, []]));
  nodes.forEach(n => {
    if (byId.has(n.parent_id) && !["cross_branch_compare", "export_sink"].includes(n.block_id)) children[n.parent_id].push(n);
  });
  nodes.filter(n => !byId.has(n.parent_id) && !["cross_branch_compare", "export_sink"].includes(n.block_id))
    .forEach(n => main.appendChild(buildBranchDOM(n, children)));
  canvas.appendChild(main);
  nodes.filter(n => n.block_id === "cross_branch_compare").forEach(n => {
    const group = buildBranchDOM(n, children);
    group.classList.add("floating-comparison");
    group.dataset.comparisonId = n.node_id;
    canvas.appendChild(group);
  });
  nodes.filter(n => n.block_id === "export_sink").forEach(n => {
    const group = buildBranchDOM(n, children);
    group.classList.add("workflow-endpoint"); group.dataset.endpointId = n.node_id;
    canvas.appendChild(group);
  });
  root.appendChild(canvas);
  root.scrollLeft = scroll[0]; root.scrollTop = scroll[1];
  scheduleTreeLayout();
}

function scheduleTreeLayout() {
  if (!TREE_LAYOUT_FRAME) TREE_LAYOUT_FRAME = requestAnimationFrame(() => {
    TREE_LAYOUT_FRAME = 0;
    layoutWorkflow();
  });
}

function layoutWorkflow() {
  const canvas = document.querySelector(".tree-content");
  if (!canvas) return;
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
  const nodes = new Map((APP_STATE?.nodes || []).map(n => [n.node_id, n]));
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
    let index = pending.findIndex(g => comparisonInputs(g.node).every(id => rects.has(id) || !nodes.has(id)));
    if (index < 0) index = 0; // tolerate a temporarily incomplete UI fixture
    const { group, box, cards, node } = pending.splice(index, 1)[0];
    const inputs = comparisonInputs(node).map(id => rects.get(id)).filter(Boolean);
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
  drawInputLinks(canvas, rects, nodes, width + 20, height + 20);
}

function drawInputLinks(canvas, rects, nodes, width, height) {
  canvas.querySelector(".input-links")?.remove();
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.classList.add("input-links");
  svg.setAttribute("width", String(width)); svg.setAttribute("height", String(height));
  nodes.forEach(node => {
    const dest = rects.get(node.node_id);
    if (!dest) return;
    const edges = comparisonInputs(node).map(id => ({ id, kind: id === node.parent_id ? "parent" : "reference" }));
    edges.forEach(edge => {
      const from = rects.get(edge.id);
      if (!from) return;
      const collector = node.block_id === "export_sink";
      const floating = node.block_id === "cross_branch_compare";
      const { d, a, b } = WorkflowLayout.connector(from, dest, floating);
      const group = document.createElementNS(svg.namespaceURI, "g");
      group.classList.add("workflow-edge", collector ? "collection" : edge.kind);
      if (collector) group.classList.add("collector");
      if (collector && nodes.get(edge.id)?.unavailable) group.classList.add("is-paused");
      if (floating) group.classList.add("comparison-link");
      const line = document.createElementNS(svg.namespaceURI, "path");
      line.setAttribute("d", d); line.classList.add("edge-line");
      if (collector) {
        const title = document.createElementNS(svg.namespaceURI, "title");
        title.textContent = "终点图件收集线：不合并科学数据；处理步骤请在源块后追加";
        group.append(title, line); svg.appendChild(group); return;
      }
      const hit = document.createElementNS(svg.namespaceURI, "path");
      hit.setAttribute("d", d); hit.classList.add("edge-hit");
      hit.dataset.from = edge.id; hit.dataset.to = node.node_id; hit.dataset.kind = edge.kind;
      hit.dataset.fromPort = a.side; hit.dataset.toPort = b.side;
      const source = nodes.get(edge.id);
      const label = `在 ${source ? blockLabel(source) : edge.id} → ${blockLabel(node)} 连线中插入步骤`;
      hit.setAttribute("role", "button"); hit.setAttribute("tabindex", "0");
      hit.setAttribute("aria-label", label);
      const title = document.createElementNS(svg.namespaceURI, "title");
      title.textContent = node.block_id === "partition_area" ? "分区输出端口：请在 area 下游插入步骤" : label;
      const insert = () => {
        if (node.block_id === "partition_area") showToast("这是分区的区域输出端口，请在 area 后追加或在其下游连线插入。");
        else openBlockDrawer(edge.id, { child_id: node.node_id, edge_kind: edge.kind });
      };
      hit.addEventListener("click", insert);
      hit.addEventListener("keydown", event => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); insert(); }
      });
      group.append(title, line);
      if (floating) [a, b].forEach(port => {
        const dot = document.createElementNS(svg.namespaceURI, "circle");
        dot.setAttribute("cx", port.x); dot.setAttribute("cy", port.y); dot.setAttribute("r", "2.5");
        dot.classList.add("connection-port"); group.appendChild(dot);
      });
      group.appendChild(hit); svg.appendChild(group);
    });
  });
  canvas.prepend(svg);
}

function buildBranchDOM(node, childrenMap) {
  const wrap = document.createElement("div");
  wrap.className = "tree-branch";
  const nodeCard = document.createElement("div");
  nodeCard.className = "workflow-node-card" + (node.node_id === ACTIVE_NODE_ID ? " is-active" : "");
  nodeCard.style.setProperty("--node-color", node.color || "#1D4ED8");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "workflow-node" + (node.node_id === ACTIVE_NODE_ID ? " active" : "");
  button.dataset.nodeId = node.node_id;
  button.title = `${node.title} · ${node.node_id}${node.status_reason ? " · " + node.status_reason : ""}`;
  if (node.node_id === ACTIVE_NODE_ID) button.setAttribute("aria-current", "step");

  const title = document.createElement("strong");
  title.textContent = blockLabel(node);
  button.appendChild(title);
  if (node.is_root && node.dataset?.eels_file) {
    const source = element("span", "workflow-node-detail", `${node.dataset.acq_mode} #${node.dataset.acq_id}`);
    source.title = node.dataset.eels_file;
    button.appendChild(source);
  }
  if (node.block_id === "export_sink") {
    button.appendChild(element("span", "workflow-node-detail endpoint-detail", `接收 ${comparisonInputs(node).length} 个块`));
  }
  if (node.status === "needs_review" || node.is_temporary) {
    const status = document.createElement("span");
    status.className = "workflow-node-detail";
    status.textContent = node.status === "needs_review" ? "⚠ 需复核" : "临时块";
    button.appendChild(status);
  }
  button.addEventListener("click", () => selectActiveNode(node.node_id));
  button.addEventListener("dblclick", () => showBlockInfo(node.node_id));
  button.addEventListener("keydown", event => {
    if (event.key === "F1") { event.preventDefault(); showBlockInfo(node.node_id); }
  });
  const plus = document.createElement("button");
  plus.type = "button";
  plus.className = "node-add";
  plus.textContent = "+";
  plus.setAttribute("aria-label", `在 ${blockLabel(node)} 后追加或分叉`);
  plus.addEventListener("click", () => openBlockDrawer(node.node_id));
  nodeCard.appendChild(button);
  if (node.block_id !== "export_sink") nodeCard.appendChild(plus);
  if (node.block_id === "cross_branch_compare") {
    const inputs = element("div", "node-inputs");
    comparisonInputs(node).forEach(id => {
      const source = APP_STATE.nodes.find(n => n.node_id === id);
      const pin = element("button", "input-port", source ? blockLabel(source) : id);
      pin.title = `输入: ${id}`;
      pin.onclick = () => selectActiveNode(id);
      inputs.appendChild(pin);
    });
    nodeCard.appendChild(inputs);
  }
  nodeCard.classList.toggle("is-unavailable", !!node.unavailable);
  wrap.appendChild(nodeCard);

  const kids = childrenMap[node.node_id] || [];
  if (kids.length) {
    const children = document.createElement("div");
    children.className = "tree-children-list";
    kids.forEach((child) => children.appendChild(buildBranchDOM(child, childrenMap)));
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
  return ['spatial_image','spatial_profile','raw_eq_preview','raw_local_eels','zlp_aligned_eq','zlp_aligned_spectra','area_mean_eels'].includes(fig.slot_id);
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
    label.title = "勾选加入终点自动导出；仅 Play 时执行";
    label.append(check, element("span", "", caption));
    group.appendChild(label);
    if (target !== "ppt") {
      const button = element("button", `btn figure-${target}-download`, `导出${caption}`);
      button.type = "button";
      button.disabled = check.disabled;
      button.setAttribute("aria-label", `${fig.title} 即时导出${caption}`);
      button.title = "立即下载此节点图件；不改变流程勾选。格式在图区右上角统一设置";
      button.onclick = () => downloadFigure(node.node_id, fig.slot_id, target, button);
      group.appendChild(button);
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
      item.append(StitchEditor.create(node.stitch_editor, patch => patchNodeParam(node.node_id, patch, false), viewState));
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
    button.disabled = button.dataset.exporting === "true" || (isData && figure.data_export_available === false);
    button.setAttribute("aria-label", `${figure.title} 即时导出${isData ? "数据" : "图片"}`);
  });
}

function buildBlockCardDOM(node, views = {}) {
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
  warn.hidden = node.status !== "needs_review" || !node.status_reason;
  panel.appendChild(warn);

  if (node.is_root) {
    const datasetControls = document.getElementById("dataset-controls");
    panel.appendChild(datasetControls);
  }
  if (node.spectrum_preview) gallery.appendChild(SpectrumView.create(node,
    (windows, dragging, released) => queueFitWindows(node.node_id, windows, dragging, released), fig => figureToolbar(node,fig),
    active => pointFitPriority(node.node_id, active), views.spectrum ??= {}, () => layoutGallery(gallery)));
  if (node.geometry_editor) gallery.appendChild(GeometryEditor.create(node, patch => patchNodeParam(node.node_id,patch,false)));
  const pBox = element("div", "params-box");
  const advanced = element("details", "advanced-params");
  advanced.appendChild(element("summary", "panel-title", "高级拟合设置"));
  const advancedBox = element("div", "params-box");
  (node.params_schema || []).filter(spec => spec.kind !== "hidden").forEach(spec => {
    let value = node.params_values?.[spec.name] ?? spec.default;
    if (!value && node.window_editor && spec.name === "primary_windows")
      value = node.window_editor.primary;
    (spec.advanced ? advancedBox : pBox).appendChild(buildParamControlDOM(node, spec, value));
  });
  panel.appendChild(pBox);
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
  if (node.can_delete ?? (node.block_id !== "partition_area")) {
    const del = element("button", "btn btn-icon-del", "删除");
    del.onclick = () => deleteNode(node.node_id);
    actions.appendChild(del);
  }
  head.appendChild(actions);
  return { preview: card, controls: shell };
}

// Display units are local to the controls. Neither PATCHes nor saved recipes change units.
function paramUnits(node, spec) {
  const axis = node.energy_axis, name = spec.name;
  const axisBased = ['zoom_halfwidth','half_width','override_dispersion','expected_edge_eV','manual_nudge_eV'].includes(name);
  const mixed = node.block_id === 'zlp_toolbox_pearson' && ['initial_guess','lower_bounds','upper_bounds'].includes(name);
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
  lbl.textContent = PARAM_LABELS[spec.name] || spec.label.replace(/\s*[（(][^()（）]*实时[^()（）]*[）)]/g, "");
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
  tBadge.title = spec.tier === "light" ? "仅刷新显示" : "提交后重算下游";
  valWrap.appendChild(tBadge);

  const valDisplay = document.createElement("span");
  valDisplay.className = "param-val";
  // Numeric editing is commit-only; typing never starts an expensive computation.
  valWrap.appendChild(valDisplay);
  labelLine.appendChild(valWrap);
  row.appendChild(labelLine);

  if (isWindows) {
    row.appendChild(FitWindowUI.intervals({ value, label: lbl.textContent, id: controlId,
      factor:units.factor, step:FitWindowUI.channelStep(node.energy_axis, units.unit || 'meV', node.window_editor?.x, units.factor),
      onCommit: windows => {
        if (spec.name === "primary_windows") queueFitWindows(nodeId, windows || [], false);
        else patchNodeParam(nodeId, { [spec.name]: windows, window_mode: "manual" }, true);
      } }));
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
        { [spec.name]: Array.from(choices.querySelectorAll("input:checked")).map(i => i.value) }, spec.tier === "light"));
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
      number.value = inp.value;
      number.setCommitted(inp.value);
      if (spec.tier === "light") {
        // Debounced real-time slice/display refresh!
        const key = `${nodeId}_${spec.name}`;
        clearTimeout(lightDebounceTimers[key]);
        const send = () => {
          PENDING_LIGHT_UPDATES.delete(key);
          return patchNodeParam(nodeId, { [spec.name]: units.store(Number(inp.value)) }, true);
        };
        PENDING_LIGHT_UPDATES.set(key, send);
        lightDebounceTimers[key] = setTimeout(send, 110);
      }
    });

    inp.addEventListener("change", () => {
      if (spec.tier !== "light") {
        patchNodeParam(nodeId, { [spec.name]: units.store(Number(inp.value)) }, false);
      }
    });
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
        // A queued manual draft would otherwise switch the mode back two seconds later.
        cancelFitWindows(nodeId);
      }
      patchNodeParam(nodeId, patch, spec.tier === "light");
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
          if (matches.length === 1) await patchNodeParam(nodeId, { [spec.name]: matches[0].group_key, ref_node_id: "" }, false);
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
      patchNodeParam(nodeId, { [spec.name]: chk.checked }, spec.tier === "light");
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
      patchNodeParam(nodeId, { [spec.name]: stored }, false);
    });
    row.appendChild(txt);
  }
  if (spec.kind !== "slider") row.querySelector("input, select").id = controlId;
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
    const key = `${nodeId}_${spec.name}`;
    clearTimeout(lightDebounceTimers[key]); PENDING_LIGHT_UPDATES.delete(key);
    patchNodeParam(nodeId, { [spec.name]: store(next) }, spec.tier === "light");
  };
  input.addEventListener("change", commit);
  input.addEventListener("keydown", event => {
    if (event.key === "Enter") { event.preventDefault(); commit(); }
    if (event.key === "Escape") { input.value = String(committed); input.dispatchEvent(new Event("input")); }
  });
  return input;
}

function showFitWindowDraft(nodeId, windows) {
  document.getElementById(`card-${nodeId}`)?.querySelector(".spectrum-view")?.previewWindows(windows);
  document.getElementById(`param-${nodeId}-primary_windows`)?.setValues(windows);
}

function syncFitWindowState(nodeId, updated) {
  // A cleared work queue is not an acknowledgement: the draft still owns the
  // controls while its request is queued/in flight, or after a failed commit.
  const keepWindows = FIT_WINDOW_UPDATES.has(nodeId);
  document.getElementById(`card-${nodeId}`)?.querySelector(".spectrum-view")?.updateNode(updated, keepWindows);
  if (updated.window_editor && !keepWindows) {
    const mode = document.getElementById(`param-${nodeId}-window_mode`);
    if (mode?.tagName === "SELECT") mode.value = updated.params_values.window_mode;
    document.getElementById(`param-${nodeId}-primary_windows`)?.setValues(updated.window_editor.primary || []);
  }
}

// Control messages bypass the ordered graph-write queue (the PATCH may itself be paused).
function signalFit(attempt, action) {
  if (!attempt || attempt.obsolete) return;
  attempt.obsolete = action === 'cancel';
  attempt.paused = action === 'pause';
  attempt.status?.update(action === 'cancel' ? '已改窗，优先预览当前谱…' :
    attempt.paused ? '优先预览 HAADF 当前位置，保留整份拟合进度…' : '正在拟合整份 EELS…');
  if (!attempt.token) return;
  const sequence = ++attempt.sequence;
  const send = async () => {
    if (attempt.finished || sequence !== attempt.sequence) return;
    try {
      const res = await fetch(`${attempt.url}/${attempt.token}`, {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({action, sequence})});
      if (!res.ok) throw new Error(String(res.status));
    } catch (_) { setTimeout(send, 300); } // Only retry the current intent, never a stale pause.
  };
  void send();
}

function pointFitPriority(nodeId, active) {
  const job = FIT_WINDOW_UPDATES.get(nodeId);
  if (!job) return;
  job.pointDrag = active;
  signalFit(job.attempt, active ? 'pause' : 'resume');
}

function queueFitWindows(nodeId, windows, dragging, released = false) {
  const key = `${nodeId}_fit_windows`;
  let job = FIT_WINDOW_UPDATES.get(nodeId);
  if (!job) { job = { running: null, pending: null }; FIT_WINDOW_UPDATES.set(nodeId, job); }
  signalFit(job.attempt, 'cancel');
  job.windows = windows.map(pair => pair.slice());
  job.pending = job.windows; job.dragging = dragging;
  job.due = dragging ? Infinity : Date.now() + (released ? 0 : 2000); job.failed = false;
  showFitWindowDraft(nodeId, job.windows);
  clearTimeout(lightDebounceTimers[key]);
  PENDING_LIGHT_UPDATES.set(key, () => flushFitWindows(nodeId));
  if (!dragging) lightDebounceTimers[key] = setTimeout(() => commitFitJob(nodeId, job).catch(() => {}), released ? 0 : 2000);
}

async function commitFitJob(nodeId, job, force = false) {
  const key = `${nodeId}_fit_windows`;
  while (job.running) await job.running;
  if (job.cancelled || job.pending === null) return;
  if (!force && (job.dragging || job.failed || Date.now() < job.due)) {
    if (!job.dragging && !job.failed) lightDebounceTimers[key] = setTimeout(() => commitFitJob(nodeId, job).catch(() => {}), Math.max(0, job.due - Date.now()));
    return;
  }
  clearTimeout(lightDebounceTimers[key]); PENDING_LIGHT_UPDATES.delete(key);
  const values = job.pending; job.pending = null;
  const attempt = job.attempt = {url:`/api/nodes/${encodeURIComponent(nodeId)}/fit-jobs`, sequence:0, paused:!!job.pointDrag};
  const work = (async () => {
    const ok = await patchNodeParam(nodeId, { primary_windows: values.length ? values : "", window_mode: "manual" }, true, attempt);
    // Cancellation may happen while this write is queued or in flight; never revive its draft.
    if (job.cancelled || attempt.obsolete) return;
    if (!ok) {
      if (job.pending === null) job.pending = values;
      job.failed = true; PENDING_LIGHT_UPDATES.set(key, () => flushFitWindows(nodeId));
      document.getElementById(`card-${nodeId}`)?.querySelector(".spectrum-view")?.previewWindows(job.pending);
      throw new Error("请检查窗口/后端错误后重试；下游保持上一次正式参数");
    }
  })();
  job.running = work;
  try { await work; }
  finally {
    attempt.finished = true; job.attempt = null; job.running = null;
    if (job.pending === null && FIT_WINDOW_UPDATES.get(nodeId) === job) {
      FIT_WINDOW_UPDATES.delete(nodeId); PENDING_LIGHT_UPDATES.delete(key);
      const updated = APP_STATE?.nodes?.find(n => n.node_id === nodeId);
      if (updated) syncFitWindowState(nodeId, updated);
      document.getElementById(`card-${nodeId}`)?.querySelector(".spectrum-view")?.clearPreviewWindows();
    }
  }
}

function cancelFitWindows(nodeId) {
  const job = FIT_WINDOW_UPDATES.get(nodeId), key = `${nodeId}_fit_windows`;
  if (!job) return;
  clearTimeout(lightDebounceTimers[key]); PENDING_LIGHT_UPDATES.delete(key);
  signalFit(job.attempt, 'cancel');
  job.cancelled = true; job.pending = null; FIT_WINDOW_UPDATES.delete(nodeId);
  document.getElementById(`card-${nodeId}`)?.querySelector(".spectrum-view")?.clearPreviewWindows();
}

async function flushFitWindows(nodeId) {
  const job = FIT_WINDOW_UPDATES.get(nodeId);
  while (job && !job.cancelled && (job.running || job.pending !== null)) await commitFitJob(nodeId, job, true);
}

async function patchNodeParam(nodeId, patch, isLight, fitAttempt = null) {
  try {
    const res = await apiFetch(`/api/nodes/${nodeId}/params`, {
      method: "PATCH", body: JSON.stringify({ params: patch }), fitAttempt,
      statusText:fitAttempt ? '正在拟合整份 EELS…' : undefined,
    });
    if (res.cancelled || fitAttempt?.obsolete) return true;
    if (isLight) {
      const updated = (res.state.nodes || []).find(n => n.node_id === nodeId);
      const card = document.getElementById(`card-${nodeId}`);
      const panel = document.querySelector("#node-inspector .params-panel");
      if (updated && card) {
        const oldSlots = Array.from(card.querySelectorAll(".fig-item"), item => [item.dataset.slotId, item.dataset.kind]);
        const nextSlots = updated.figures.filter(f => !hiddenByLinkedPlot(updated,f)).map(f => [f.slot_id, previewKind(updated,f)]);
        if (JSON.stringify(oldSlots) !== JSON.stringify(nextSlots)) {
          // Replace only the changed output widgets; leave the live viewers and parameters mounted.
          const gallery = card.querySelector(".plot-gallery");
          gallery.querySelectorAll(".curve-preview").forEach(view => view.dispose());
          gallery.querySelectorAll(".fig-item, .empty-hint").forEach(item => item.remove());
          card.querySelector(".legacy-figure-controls")?.remove();
          if (updated.figures.length) appendFigureControls(updated, card, gallery);
          else if (!gallery.childElementCount) gallery.appendChild(element("p", "empty-hint", updated.status_reason || "此位置暂未生成有效图件。"));
          layoutGallery(gallery);
        }
        card.querySelectorAll(".fig-item").forEach(item => {
          const figure = updated.figures.find(f => f.slot_id === item.dataset.slotId);
          if (!figure) return;
          const img = item.querySelector(".fig-img");
          const curve = item.querySelector('.curve-preview');
          if (curve) curve.update(figure);
          else if (img) { img.src = figure.data_url; img.alt = figure.title; }
          syncFigureToolbar(item, figure);
        });
        syncFitWindowState(nodeId, updated);
        const metrics = panel.querySelector(".metrics-bar");
        metrics?.replaceChildren(...Object.entries(updated.metrics || {}).map(([k, v]) => element("span", "metric-tag", `${k}: ${v}`)));
        const warn = panel.querySelector(".status-strip");
        warn.hidden = updated.status !== "needs_review" || !updated.status_reason;
        warn.textContent = updated.status_reason || "";
      }
      APP_STATE = res.state;
      if (!card) renderActiveNode();
      renderScratchTree(res.state.nodes || []);
      renderExportSlides(res.state.export_cart || []);
    } else {
      applyState(res.state);
      showToast("已更新节点与下游分支", 1400);
    }
    return true;
  } catch (err) {
    if (fitAttempt?.obsolete) return true;
    renderActiveNode();
    showToast("参数更新失败： " + err.message, 3500);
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

function syncTreeActions() {
  const node = APP_STATE?.nodes.find(n => n.node_id === ACTIVE_NODE_ID);
  document.getElementById("btn-delete-selected").disabled = !node || !(node.can_delete ?? node.block_id !== "partition_area");
  document.getElementById("btn-clear-tree").disabled = !APP_STATE?.nodes.length;
}

function clearTree() {
  if (PENDING_DELETE || !APP_STATE?.nodes.length) return;
  PENDING_DELETE = { kind: "clear", source: document.activeElement, busy: false, dataset: rootDatasetSignature() };
  document.getElementById("delete-error").hidden = true;
  showDeleteScope(APP_STATE.nodes);
  document.getElementById("delete-dialog").showModal();
}

function cancelNodeUpdates(nodes) {
  for (const node of nodes) {
    for (const key of [...PENDING_LIGHT_UPDATES.keys()]) if (key.startsWith(node.node_id + "_")) {
      clearTimeout(lightDebounceTimers[key]); PENDING_LIGHT_UPDATES.delete(key);
    }
    const job = FIT_WINDOW_UPDATES.get(node.node_id);
    if (job) cancelFitWindows(node.node_id);
  }
}

function showDeleteScope(nodes) {
  const clearing = PENDING_DELETE.kind === "clear";
  document.getElementById("delete-title").textContent = clearing ? "确认清空积木树" : "确认删除";
  document.getElementById("delete-message").textContent = clearing ?
    `清空全部 ${nodes.length} 个积木及终点？不删除数据和已保存的配方；确认后立即执行。` :
    `删除「${blockLabel(nodes.find(n => n.node_id === PENDING_DELETE.nodeId))}」？包括下游及依赖它的对比，共 ${nodes.length} 个块；确认即执行。`;
  document.getElementById("delete-affected").replaceChildren(
    ...nodes.map(node => element("li", "", `${blockLabel(node)} · ${node.node_id}`)));
  PENDING_DELETE.scope = JSON.stringify(nodes.map(n => n.node_id).sort());
}

function deleteNode(nodeId) {
  if (PENDING_DELETE) return;
  const node = APP_STATE?.nodes.find(n => n.node_id === nodeId);
  if (!node || !(node.can_delete ?? (node.block_id !== "partition_area"))) return;
  PENDING_DELETE = { nodeId, source: document.activeElement, busy: false,
    dataset: rootDatasetSignature() };
  document.getElementById("delete-error").hidden = true;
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
    if (JSON.stringify(affected.map(n => n.node_id).sort()) !== pending.scope) {
      showDeleteScope(affected);
      throw new Error("等待中的参数更新改变了删除范围，已刷新列表，请确认当前范围。");
    }
    cancelNodeUpdates(affected);
    const res = await apiFetch(clearing ? "/api/workflow/clear" : `/api/nodes/${pending.nodeId}`,
      clearing ? { method: "POST", body: JSON.stringify({ confirm: true }) } : { method: "DELETE" });
    applyState(res.state);
    closeDeleteDialog();
    showToast("已删除所选块及其依赖分支");
  } catch (err) {
    error.textContent = err.message; error.hidden = false;
  } finally {
    pending.busy = false;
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
async function openBlockDrawer(parentId, edge = null) {
  ACTIVE_DRAWER_PARENT = parentId;
  ACTIVE_DRAWER_EDGE = edge;
  try {
    const data = await apiFetch(parentId === null ? "/api/root-catalog" : `/api/catalog/${parentId}`);
    ACTIVE_DRAWER_BLOCKS = (data.blocks || []).filter(block => block.block_id !== "export_sink" &&
      (!edge || (!block.is_root && block.block_id !== "partition_area")));
    const groups = drawerGroups();
    if (!groups.some(([key]) => key === ACTIVE_DRAWER_CAT)) ACTIVE_DRAWER_CAT = groups[0]?.[0] || null;
    document.getElementById("drawer-modal-title").textContent = parentId === null ? "新增独立起点" : edge ? "在连线中插入步骤" : "选择要拼接的积木块";
    document.getElementById("drawer-upstream-info").textContent =
      parentId === null ? "新起点独立选择数据；不替换已有起点或分支。可先使用相同文件，再在导入中切换。" :
      `${edge ? `插入 ${parentId} → ${edge.child_id} · 只改这一条连线` : `追加 / 分叉于 ${parentId}`} · 输入轴 [${(data.upstream_axes || []).join(", ")}]`;
    renderDrawerTabs();
    renderDrawerGrid();
    document.getElementById("drawer-modal").classList.add("open");
  } catch (err) {
    showToast("加载积木抽屉失败: " + err.message);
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
  grid.replaceChildren();
  const definition = DRAWER_GROUPS[ACTIVE_DRAWER_CAT];
  if (!definition) { grid.appendChild(element("p", "empty-hint", "此位置暂无可追加的处理块。")); return; }
  const blocks = ACTIVE_DRAWER_BLOCKS.filter(block => drawerGroup(block) === ACTIVE_DRAWER_CAT);
  blocks.sort((a, b) => {
    const rank = block => { const i = definition.categories.indexOf(block.category); return i < 0 ? 99 : i; };
    return rank(a) - rank(b);
  });
  let section = "";
  blocks.forEach(blk => {
    const subsection = blk.category_section || (blk.category === "zlp" ? "零峰" : "远端");
    if (ACTIVE_DRAWER_CAT === "background" && subsection !== section) {
      grid.appendChild(element("h4", "drawer-section-title", subsection)); section = subsection;
    }
    const item = element("div", "drawer-item" + (blk.compatible ? "" : " disabled"));
    const add = element("button", "drawer-add", blockLabel(blk));
    add.disabled = !blk.compatible;
    const badge = element("span", "cat-badge", ACTIVE_DRAWER_CAT === "background" ? subsection : definition.label);
    badge.style.color = blk.color || "#475569"; badge.style.background = blk.tint || "#F1F5F9";
    const details = element("details", "drawer-description");
    details.append(element("summary", "", "简介"), element("p", "", blk.summary || ""),
      element("small", "", blk.compatible ? blk.produces_desc || "" : blk.compatibility_reason || ""));
    details.addEventListener("click", event => event.stopPropagation());
    item.append(badge, add, details);
    if (blk.compatible) item.addEventListener("click", async () => {
      document.getElementById("drawer-modal").classList.remove("open");
      try {
        const edge = ACTIVE_DRAWER_EDGE;
        await flushFitWindows(ACTIVE_NODE_ID);
        const res = await apiFetch(ACTIVE_DRAWER_PARENT === null ? "/api/roots" : edge ? "/api/edges/insert" : "/api/nodes", { method: "POST",
          body: JSON.stringify({ parent_id: ACTIVE_DRAWER_PARENT, block_id: blk.block_id, ...(edge || {}) }) });
        applyState(res.state, res.added_node_id);
        showToast(`已拼接积木：${blockLabel(blk)}`);
      } catch (err) { showToast("拼接失败: " + err.message, 3500); }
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
    if (editor.value === before) editor.value = res.code;
    else showToast("生成期间代码已被修改，未覆盖；需要替换请再次点击生成", 4000);
  } catch (err) {
    showToast("生成代码失败: " + err.message);
  } finally {
    button.disabled = false;
  }
}

async function verifyOrAttachTempBlock(attachToTree) {
  const code = document.getElementById("smith-code-editor").value;
  const fb = document.getElementById("smith-verify-feedback");
  try {
    const res = await apiFetch("/api/agent/verify-temp-block", {
      method: "POST",
      body: JSON.stringify({ parent_id: ACTIVE_SMITH_PARENT, code, attach_to_tree: attachToTree }),
    });
    const hc = res.hardcoded_warnings || [];
    const hcMsg = hc.length
      ? `（提示：检测到 ${hc.length} 处数值常量如 ${hc[0].value}，建议转正前确认为滑块参数）`
      : "（未发现硬编码魔法常数，完全符合参数化规范！）";
    fb.style.display = "block";
    fb.style.background = "#F0FDF4";
    fb.style.color = "#166534";
    fb.textContent = `✓ 沙盒干跑验算通过！产出积木 [${res.title}] ${hcMsg}`;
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
  const code = document.getElementById("smith-code-editor").value;
  const title = document.getElementById("smith-promote-title").value.trim() || "自定义转正积木";
  const category = document.getElementById("smith-promote-cat").value;
  try {
    const res = await apiFetch("/api/agent/promote-block", {
      method: "POST",
      body: JSON.stringify({
        parent_id: ACTIVE_SMITH_PARENT,
        code,
        title,
        category,
        attach_to_tree: true,
      }),
    });
    applyState(res.state);
    document.getElementById("smith-modal").classList.remove("open");
    showToast(`已转正入库：${res.promoted.title}（已同步写入 .pi/skills/）`, 3500);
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
  for (const [key, send] of Array.from(PENDING_LIGHT_UPDATES)) {
    clearTimeout(lightDebounceTimers[key]);
    if (await send() === false) throw new Error("参数未成功应用，请修正后重试导出");
  }
  await Promise.all([...FIT_WINDOW_UPDATES.keys()].map(nodeId => flushFitWindows(nodeId)));
  // Current draft failures above still block export; already reported writes must not poison later downloads.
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
    renderExportSettings();
    renderExportSlides(APP_STATE.export_cart || []);
  } catch (error) { renderExportSettings(); showToast("导出设置失败: " + error.message); }
  finally { controls.forEach(control => { control.disabled = false; }); }
}

async function downloadFigure(nodeId, slotId, target, button) {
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
    const format = APP_STATE?.export_settings?.[`${target}_format`] || (target === "image" ? "png" : "npy");
    const response = await fetch(`/api/nodes/${encodeURIComponent(nodeId)}/figures/${encodeURIComponent(slotId)}/export?format=${format}${query}`);
    if (!response.ok) throw new Error((await response.json()).detail || "图件数据导出失败");
    downloadBlob(await response.blob(), target === "image" ? `EELS_Figure.${format}` : `EELS_Figure_${format}.zip`);
    task.end(target === "image" ? "已生成图片。" : "已生成数据与说明。");
    showToast(target === "image" ? "已导出图片，不改变流程勾选。" : "已导出数据与说明，不改变流程勾选。", 3500);
  } catch (error) { task.end(error.message, true); showToast("导出失败: " + error.message, 4500); }
  finally { delete button.dataset.exporting; button.disabled = false; }
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = filename;
  document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

/* --- Event Bindings --- */
document.addEventListener("DOMContentLoaded", () => {
  bootstrap();
  ["export-image-format", "export-data-format"].forEach(id => document.getElementById(id).addEventListener("change", updateExportSettings));
  new ResizeObserver(scheduleTreeLayout).observe(document.getElementById("tree-canvas-root"));
  document.fonts.ready.then(scheduleTreeLayout);
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    if (document.querySelector('dialog[open]')) return; // native dialog handles Escape/focus
    if (document.getElementById("lightbox-modal").classList.contains("open")) closeLightbox();
    else ["drawer-modal", "smith-modal"].forEach(id => document.getElementById(id).classList.remove("open"));
    document.querySelector(".agent-composer").open = false;
    document.getElementById("export-options").open = false;
  });

  document.getElementById("btn-add-root").addEventListener("click", () => openBlockDrawer(null));
  document.getElementById("btn-add-endpoint").addEventListener("click", async event => {
    const button = event.currentTarget; button.disabled = true;
    try {
      await flushFitWindows(ACTIVE_NODE_ID);
      const result = await apiFetch("/api/endpoints", { method: "POST", body: "{}" });
      applyState(result.state, result.added_node_id); showToast("已添加右侧终点，仅连接各分支最右端块；Play 才导出");
    } catch (error) { showToast("添加终点失败: " + error.message, 4000); }
    finally { button.disabled = false; }
  });
  ImportUI.init({ api: apiFetch, state: applyState, status: ProjectStatus.set });
  document.getElementById("btn-close-block-info").onclick = () => document.getElementById("block-info-dialog").close();
  document.getElementById("btn-delete-selected").onclick = () => deleteNode(ACTIVE_NODE_ID);
  document.getElementById("btn-clear-tree").onclick = clearTree;

  bindRecipeLibrary();

  document.getElementById("btn-agent-compose").addEventListener("click", async () => {
    const goal = document.getElementById("agent-goal-input").value.trim() || "标准对齐、AI选窗扣背景与自动分区对比";
    try {
      const res = await apiFetch("/api/agent/compose-workflow", {
        method: "POST",
        body: JSON.stringify({ goal }),
      });
      applyState(res.state);
      showToast("Agent 已基于注册积木拼装出完整工作流！");
    } catch (err) {
      showToast("Agent 编排失败: " + err.message);
    }
  });

  document.getElementById("btn-cancel-delete").onclick = closeDeleteDialog;
  document.getElementById("btn-confirm-delete").onclick = confirmNodeDeletion;
  document.getElementById("delete-dialog").addEventListener("cancel", event => {
    event.preventDefault();
    if (!PENDING_DELETE?.busy) closeDeleteDialog();
  });

  // Modals close
  document.getElementById("btn-close-drawer").onclick = () =>
    document.getElementById("drawer-modal").classList.remove("open");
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
    const task = ProjectStatus.begin("正在执行各终点导出…");
    try {
      showToast("正在执行各终点导出…");
      await flushExportUpdates();
      const response = await fetch("/api/play", { method: "POST" });
      if (!response.ok) throw new Error((await response.json()).detail || "导出失败");
      downloadBlob(await response.blob(), "EELS_Outputs.zip");
      task.end("已生成导出包，警告见 outputs.json。");
      showToast("已生成导出包；各终点分目录保存，警告见 outputs.json。", 4500);
    } catch (err) { task.end("导出失败：" + err.message, true); showToast(err.message, 4500); }
    finally { button.disabled = false; }
  };
});
