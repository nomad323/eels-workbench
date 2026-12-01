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
let ACTIVE_DRAWER_CAT = "all";
let ACTIVE_SMITH_PARENT = null;
const lightDebounceTimers = {};

function showToast(msg, ms = 2600) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.remove("show"), ms);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: options.body instanceof FormData ? {} : { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

async function bootstrap() {
  try {
    const data = await apiFetch("/api/bootstrap");
    CATEGORIES = data.categories || {};
    const badge = document.getElementById("pi-status-badge");
    badge.textContent = data.pi_env?.pi_cli_found ? "Pi CLI 已连接" : "受限沙盒模具模式";
    populateDatasets(data.datasets, data.state?.active_dataset?.group_key);
    populateRecipes(data.recipes);
    applyState(data.state);
  } catch (err) {
    showToast("初始化失败: " + err.message, 4000);
  }
}

function populateDatasets(datasets, activeKey) {
  const sel = document.getElementById("dataset-select");
  sel.innerHTML = "";
  (datasets || []).forEach((d) => {
    const opt = document.createElement("option");
    opt.value = d.group_key;
    const haadfTag = d.haadf_file ? "+HAADF" : "单谱";
    opt.textContent = `${d.acq_mode} #${d.acq_id} (${d.modality} ${haadfTag})`;
    if (d.group_key === activeKey) opt.selected = true;
    sel.appendChild(opt);
  });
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

function applyState(state) {
  APP_STATE = state;
  renderScratchTree(state.nodes || []);
  renderExportSlides(state.export_cart || []);
}

/* --- Recursive Branching Scratch Tree Renderer --- */
function renderScratchTree(nodes) {
  const rootEl = document.getElementById("tree-canvas-root");
  rootEl.innerHTML = "";
  if (!nodes.length) return;

  const byId = {};
  const childrenMap = {};
  let rootNode = null;

  nodes.forEach((n) => {
    byId[n.node_id] = n;
    childrenMap[n.node_id] = [];
  });
  nodes.forEach((n) => {
    if (!n.parent_id || !byId[n.parent_id]) {
      rootNode = n;
    } else {
      childrenMap[n.parent_id].push(n);
    }
  });

  if (rootNode) {
    rootEl.appendChild(buildBranchDOM(rootNode, childrenMap));
  }
}

function buildBranchDOM(node, childrenMap) {
  const wrap = document.createElement("div");
  wrap.className = "tree-branch";
  wrap.appendChild(buildBlockCardDOM(node));

  const kids = childrenMap[node.node_id] || [];
  if (kids.length > 0) {
    const stem = document.createElement("div");
    stem.className = "tree-stem-down";
    wrap.appendChild(stem);

    const row = document.createElement("div");
    row.className = "tree-children-row" + (kids.length > 1 ? " multi" : "");
    kids.forEach((child) => {
      const col = document.createElement("div");
      col.className = "tree-child-col";
      col.appendChild(buildBranchDOM(child, childrenMap));
      row.appendChild(col);
    });
    wrap.appendChild(row);
  }
  return wrap;
}

function buildBlockCardDOM(node) {
  const card = document.createElement("article");
  card.className = "block-card";
  card.id = `card-${node.node_id}`;

  const topBar = document.createElement("div");
  topBar.className = "block-card-bar";
  topBar.style.background = node.color || "#1E40AF";
  card.appendChild(topBar);

  // Header
  const head = document.createElement("div");
  head.className = "block-head";
  const left = document.createElement("div");
  left.className = "block-head-left";

  const badge = document.createElement("span");
  badge.className = "cat-badge";
  badge.style.background = node.tint || "#EFF6FF";
  badge.style.color = node.color || "#1E40AF";
  badge.textContent = node.category_label;
  left.appendChild(badge);

  if (node.is_temporary) {
    const tb = document.createElement("span");
    tb.className = "temp-badge";
    tb.textContent = "临时块";
    left.appendChild(tb);
  }

  const title = document.createElement("h3");
  title.className = "block-title";
  title.title = `${node.title} (${node.node_id})`;
  title.textContent = node.title;
  left.appendChild(title);
  head.appendChild(left);

  const right = document.createElement("div");
  right.style.display = "flex";
  right.style.alignItems = "center";
  right.style.gap = "6px";

  const axesPill = document.createElement("span");
  axesPill.className = "axes-pill";
  axesPill.textContent = `[${(node.axes || []).join(",")}]`;
  axesPill.title = `形状: ${(node.shape || []).join(" × ")}`;
  right.appendChild(axesPill);

  if (!node.is_root) {
    const delBtn = document.createElement("button");
    delBtn.className = "btn-icon-del";
    delBtn.type = "button";
    delBtn.title = "删除此节点及下游分支";
    delBtn.textContent = "×";
    delBtn.addEventListener("click", () => deleteNode(node.node_id));
    right.appendChild(delBtn);
  }
  head.appendChild(right);
  card.appendChild(head);

  // Yellow-light warning strip if needs_review
  if (node.status === "needs_review" && node.status_reason) {
    const warn = document.createElement("div");
    warn.className = "status-strip";
    warn.textContent = `⚠ 需复核：${node.status_reason}`;
    card.appendChild(warn);
  }

  // Parameters (Sliders, Selects, Checkboxes, Node-Ref)
  if ((node.params_schema || []).length > 0) {
    const pBox = document.createElement("div");
    pBox.className = "params-box";
    node.params_schema.forEach((spec) => {
      const val = node.params_values?.[spec.name] ?? spec.default;
      pBox.appendChild(buildParamControlDOM(node.node_id, spec, val));
    });
    card.appendChild(pBox);
  }

  // Rendered Figures with ☑ Checkboxes & Page Selector
  if ((node.figures || []).length > 0) {
    const fList = document.createElement("div");
    fList.className = "figures-list";
    node.figures.forEach((fig) => {
      const fItem = document.createElement("div");
      fItem.className = "fig-item";

      const bar = document.createElement("div");
      bar.className = "fig-toolbar";

      const chkLabel = document.createElement("label");
      chkLabel.className = "fig-check-label";
      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.checked = !!fig.checked;
      chkLabel.appendChild(chk);
      const spanTxt = document.createElement("span");
      spanTxt.textContent = fig.title;
      chkLabel.appendChild(spanTxt);
      bar.appendChild(chkLabel);

      const pageSel = document.createElement("select");
      pageSel.title = "归入 PPT 第几页";
      [1, 2, 3, 4].forEach((pNo) => {
        const op = document.createElement("option");
        op.value = String(pNo);
        op.textContent = `PPT P${pNo}`;
        if (Number(fig.slide_page || 1) === pNo) op.selected = true;
        pageSel.appendChild(op);
      });
      bar.appendChild(pageSel);

      const syncCheck = () =>
        toggleFigureCheck(node.node_id, fig.slot_id, chk.checked, Number(pageSel.value));
      chk.addEventListener("change", syncCheck);
      pageSel.addEventListener("change", () => {
        if (!chk.checked) chk.checked = true;
        syncCheck();
      });

      fItem.appendChild(bar);

      const img = document.createElement("img");
      img.className = "fig-img";
      img.src = fig.data_url;
      img.alt = fig.title;
      img.addEventListener("click", () => openLightbox(fig.data_url, fig.title));
      fItem.appendChild(img);
      fList.appendChild(fItem);
    });
    card.appendChild(fList);
  }

  // Metrics chips
  const mEntries = Object.entries(node.metrics || {});
  if (mEntries.length > 0) {
    const mBar = document.createElement("div");
    mBar.className = "metrics-bar";
    mEntries.forEach(([k, v]) => {
      const chip = document.createElement("span");
      chip.className = "metric-tag";
      chip.textContent = `${k}: ${v}`;
      mBar.appendChild(chip);
    });
    card.appendChild(mBar);
  }

  // Bottom Snap Socket (+ Add/Fork & ✨ Agent Smith)
  const actions = document.createElement("div");
  actions.className = "block-actions";

  const plusBtn = document.createElement("button");
  plusBtn.className = "btn btn-snap-plus";
  plusBtn.type = "button";
  plusBtn.textContent = "＋ 追加积木 / 分叉新支路";
  plusBtn.addEventListener("click", () => openBlockDrawer(node.node_id));
  actions.appendChild(plusBtn);

  const smithBtn = document.createElement("button");
  smithBtn.className = "btn btn-amber";
  smithBtn.type = "button";
  smithBtn.title = "基于此节点数据契约召唤 Agent 编写临时块并可一键转正";
  smithBtn.textContent = "✨ 临时块工坊";
  smithBtn.addEventListener("click", () => openSmithModal(node));
  actions.appendChild(smithBtn);

  card.appendChild(actions);
  return card;
}

function buildParamControlDOM(nodeId, spec, value) {
  const row = document.createElement("div");
  row.className = "param-row" + (spec.kind === "node_ref" || spec.kind === "text" ? " wide" : "");

  const labelLine = document.createElement("div");
  labelLine.className = "param-label-line";

  const lbl = document.createElement("span");
  lbl.textContent = spec.label;
  labelLine.appendChild(lbl);

  const valWrap = document.createElement("span");
  valWrap.style.display = "flex";
  valWrap.style.alignItems = "center";
  valWrap.style.gap = "4px";

  if (spec.tier === "light") {
    const tBadge = document.createElement("span");
    tBadge.className = "tier-tag";
    tBadge.textContent = "实时";
    valWrap.appendChild(tBadge);
  }

  const valDisplay = document.createElement("span");
  valDisplay.className = "param-val";
  if (spec.kind === "slider") valDisplay.textContent = String(value);
  valWrap.appendChild(valDisplay);
  labelLine.appendChild(valWrap);
  row.appendChild(labelLine);

  if (spec.kind === "slider") {
    const inp = document.createElement("input");
    inp.type = "range";
    inp.min = String(spec.min_val ?? 0);
    inp.max = String(spec.max_val ?? 100);
    inp.step = String(spec.step ?? 1);
    inp.value = String(value);

    inp.addEventListener("input", () => {
      valDisplay.textContent = inp.value;
      if (spec.tier === "light") {
        // Debounced real-time slice/display refresh!
        const key = `${nodeId}_${spec.name}`;
        clearTimeout(lightDebounceTimers[key]);
        lightDebounceTimers[key] = setTimeout(() => {
          patchNodeParam(nodeId, { [spec.name]: Number(inp.value) }, true);
        }, 110);
      }
    });

    inp.addEventListener("change", () => {
      if (spec.tier !== "light") {
        patchNodeParam(nodeId, { [spec.name]: Number(inp.value) }, false);
      }
    });
    row.appendChild(inp);
  } else if (spec.kind === "select" || spec.kind === "node_ref") {
    const sel = document.createElement("select");
    (spec.options || []).forEach((opt) => {
      const o = document.createElement("option");
      o.value = opt.value;
      o.textContent = opt.label;
      if (String(opt.value) === String(value)) o.selected = true;
      sel.appendChild(o);
    });
    sel.addEventListener("change", () => {
      patchNodeParam(nodeId, { [spec.name]: sel.value }, spec.tier === "light");
    });
    row.appendChild(sel);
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
    txt.value = String(value ?? "");
    txt.addEventListener("change", () => {
      patchNodeParam(nodeId, { [spec.name]: txt.value }, false);
    });
    row.appendChild(txt);
  }
  return row;
}

async function patchNodeParam(nodeId, patch, isLight) {
  try {
    const res = await apiFetch(`/api/nodes/${nodeId}/params`, {
      method: "PATCH",
      body: JSON.stringify({ params: patch }),
    });
    if (isLight) {
      // Surgical DOM image update so active slider never loses mouse drag focus!
      const updatedNode = (res.state.nodes || []).find((n) => n.node_id === nodeId);
      const card = document.getElementById(`card-${nodeId}`);
      if (updatedNode && card) {
        const imgs = card.querySelectorAll(".fig-img");
        updatedNode.figures.forEach((f, idx) => {
          if (imgs[idx]) imgs[idx].src = f.data_url;
        });
      }
      APP_STATE = res.state;
      renderExportSlides(res.state.export_cart || []);
    } else {
      applyState(res.state);
      showToast("已更新节点并同步刷新下游分支", 1400);
    }
  } catch (err) {
    showToast("参数更新失败: " + err.message, 3500);
  }
}

async function toggleFigureCheck(nodeId, slotId, checked, slidePage) {
  try {
    const res = await apiFetch(`/api/nodes/${nodeId}/check-figure`, {
      method: "POST",
      body: JSON.stringify({ slot_id: slotId, checked, slide_page: slidePage }),
    });
    APP_STATE = res.state;
    renderExportSlides(res.state.export_cart || []);
  } catch (err) {
    showToast("勾选状态保存失败: " + err.message);
  }
}

async function deleteNode(nodeId) {
  try {
    const res = await apiFetch(`/api/nodes/${nodeId}`, { method: "DELETE" });
    applyState(res.state);
    showToast("已移除分支节点");
  } catch (err) {
    showToast(err.message);
  }
}

/* --- Right Export Cart & Rigid 1..9 PPT Grid Wireframe Renderer --- */
function renderExportSlides(cartItems) {
  const container = document.getElementById("export-slides-container");
  container.innerHTML = "";
  if (!cartItems.length) {
    container.innerHTML =
      '<div style="color:#71717A;font-size:12.5px;text-align:center;padding:30px 10px;">暂未勾选图件。<br/>在左侧任意积木图上方勾选 ☑ 即可自动排入 PPT 网格。</div>';
    return;
  }

  const pages = {};
  cartItems.forEach((it) => {
    const p = it.slide_page || 1;
    if (!pages[p]) pages[p] = [];
    pages[p].push(it);
  });

  Object.keys(pages)
    .sort((a, b) => Number(a) - Number(b))
    .forEach((pNo) => {
      const items = pages[pNo];
      const count = Math.min(items.length, 9);
      const splits = GRID_SPLITS[count] || [3, 3, 3];

      const card = document.createElement("div");
      card.className = "slide-preview-card";

      const head = document.createElement("div");
      head.className = "slide-preview-title";
      head.innerHTML = `<span>Slide Page ${pNo}</span><span>${items.length} 张图 (${splits.join("+")} 固定布局)</span>`;
      card.appendChild(head);

      const mock = document.createElement("div");
      mock.className = "slide-canvas-mock";
      let cursor = 0;
      splits.forEach((cols) => {
        const r = document.createElement("div");
        r.className = "slide-mock-row";
        for (let c = 0; c < cols; c++) {
          const cell = document.createElement("div");
          cell.className = "slide-mock-cell";
          const item = items[cursor++];
          if (item) {
            const im = document.createElement("img");
            im.src = item.data_url;
            im.title = item.title;
            cell.appendChild(im);
          }
          r.appendChild(cell);
        }
        mock.appendChild(r);
      });
      card.appendChild(mock);
      container.appendChild(card);
    });
}

/* --- Scratch '+' Block Drawer --- */
async function openBlockDrawer(parentId) {
  ACTIVE_DRAWER_PARENT = parentId;
  ACTIVE_DRAWER_CAT = "all";
  try {
    const data = await apiFetch(`/api/catalog/${parentId}`);
    ACTIVE_DRAWER_BLOCKS = data.blocks || [];
    document.getElementById("drawer-upstream-info").textContent =
      `当前挂接父节点: ${parentId} · 上游数据包输出语义轴: [${(data.upstream_axes || []).join(", ")}]（不满足维度卡扣的积木已自动防呆禁用）`;
    renderDrawerTabs();
    renderDrawerGrid();
    document.getElementById("drawer-modal").classList.add("open");
  } catch (err) {
    showToast("加载积木抽屉失败: " + err.message);
  }
}

function renderDrawerTabs() {
  const tabs = document.getElementById("drawer-cat-tabs");
  tabs.innerHTML = "";
  const allBtn = document.createElement("button");
  allBtn.className = "btn" + (ACTIVE_DRAWER_CAT === "all" ? " btn-primary" : "");
  allBtn.textContent = "全部类别";
  allBtn.onclick = () => {
    ACTIVE_DRAWER_CAT = "all";
    renderDrawerTabs();
    renderDrawerGrid();
  };
  tabs.appendChild(allBtn);

  Object.entries(CATEGORIES).forEach(([catKey, meta]) => {
    if (catKey === "ingest") return;
    const b = document.createElement("button");
    b.className = "btn" + (ACTIVE_DRAWER_CAT === catKey ? " btn-primary" : "");
    b.textContent = meta.label;
    b.onclick = () => {
      ACTIVE_DRAWER_CAT = catKey;
      renderDrawerTabs();
      renderDrawerGrid();
    };
    tabs.appendChild(b);
  });
}

function renderDrawerGrid() {
  const grid = document.getElementById("drawer-blocks-grid");
  grid.innerHTML = "";
  ACTIVE_DRAWER_BLOCKS.filter(
    (b) => ACTIVE_DRAWER_CAT === "all" || b.category === ACTIVE_DRAWER_CAT
  ).forEach((blk) => {
    const div = document.createElement("div");
    div.className = "drawer-item" + (blk.compatible ? "" : " disabled");
    div.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span class="cat-badge" style="background:${blk.tint};color:${blk.color};">${blk.category_label}</span>
        <span style="font-size:11px;color:${blk.compatible ? "#166534" : "#B91C1C"};">
          ${blk.compatible ? "● 卡扣匹配" : "✕ 维度不符"}
        </span>
      </div>
      <strong style="font-size:13.5px;">${blk.title}</strong>
      <p style="margin:0;font-size:12px;color:#52525B;">${blk.summary}</p>
      <small style="color:#71717A;">${blk.compatible ? blk.produces_desc : blk.compatibility_reason}</small>
    `;
    if (blk.compatible) {
      div.addEventListener("click", async () => {
        document.getElementById("drawer-modal").classList.remove("open");
        try {
          const res = await apiFetch("/api/nodes", {
            method: "POST",
            body: JSON.stringify({ parent_id: ACTIVE_DRAWER_PARENT, block_id: blk.block_id }),
          });
          applyState(res.state);
          showToast(`已拼接积木：${blk.title}`);
        } catch (err) {
          showToast("拼接失败: " + err.message, 3500);
        }
      });
    }
    grid.appendChild(div);
  });
}

/* --- Pi Agent Temporary Block Smith Modal --- */
function openSmithModal(node) {
  ACTIVE_SMITH_PARENT = node.node_id;
  document.getElementById("smith-claim-check").textContent = JSON.stringify(node.claim_check || {});
  document.getElementById("smith-verify-feedback").style.display = "none";
  document.getElementById("smith-modal").classList.add("open");
  generateSmithCode();
}

async function generateSmithCode() {
  const prompt = document.getElementById("smith-prompt-input").value.trim();
  if (!prompt || !ACTIVE_SMITH_PARENT) return;
  try {
    const res = await apiFetch("/api/agent/forge-template", {
      method: "POST",
      body: JSON.stringify({ parent_id: ACTIVE_SMITH_PARENT, prompt }),
    });
    document.getElementById("smith-code-editor").value = res.code;
  } catch (err) {
    showToast("生成代码失败: " + err.message);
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

function openLightbox(url, caption) {
  document.getElementById("lightbox-img").src = url;
  document.getElementById("lightbox-caption").textContent = caption;
  document.getElementById("lightbox-modal").classList.add("open");
}

/* --- Event Bindings --- */
document.addEventListener("DOMContentLoaded", () => {
  bootstrap();

  document.getElementById("dataset-select").addEventListener("change", async (e) => {
    try {
      const res = await apiFetch("/api/select-dataset", {
        method: "POST",
        body: JSON.stringify({ group_key: e.target.value }),
      });
      applyState(res.state);
      showToast(`已切换至数据集 ${e.target.value} 并自动套用当前积木树`);
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("file-upload-input").addEventListener("change", async (e) => {
    const files = e.target.files;
    if (!files || !files.length) return;
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    try {
      const res = await apiFetch("/api/upload-files", { method: "POST", body: fd });
      populateDatasets(res.datasets, res.state?.active_dataset?.group_key);
      applyState(res.state);
      showToast(`已上传并正则配对 ${res.saved.length} 个文件`);
    } catch (err) {
      showToast("上传失败: " + err.message);
    }
  });

  document.getElementById("btn-save-recipe").addEventListener("click", async () => {
    const name = window.prompt("为这条自动线命名：", document.getElementById("export-wf-name").value || "我的EELS自动线");
    if (!name) return;
    try {
      const res = await apiFetch("/api/recipes/save", {
        method: "POST",
        body: JSON.stringify({ name, description: "界面保存的自动线配方" }),
      });
      populateRecipes(res.recipes);
      showToast(`已保存自动线：${res.saved}`);
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("recipe-select").addEventListener("change", async (e) => {
    if (!e.target.value) return;
    try {
      const res = await apiFetch("/api/recipes/load", {
        method: "POST",
        body: JSON.stringify({ filename: e.target.value }),
      });
      applyState(res.state);
      showToast("已加载自动线配方");
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("btn-reset-seed").addEventListener("click", async () => {
    const res = await apiFetch("/api/reset-tree", { method: "POST" });
    applyState(res.state);
    showToast("已恢复初始双分支演示树");
  });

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

  // Modals close
  document.getElementById("btn-close-drawer").onclick = () =>
    document.getElementById("drawer-modal").classList.remove("open");
  document.getElementById("btn-close-smith").onclick = () =>
    document.getElementById("smith-modal").classList.remove("open");
  document.getElementById("btn-close-lightbox").onclick = () =>
    document.getElementById("lightbox-modal").classList.remove("open");

  document.getElementById("btn-smith-generate").onclick = generateSmithCode;
  document.getElementById("btn-smith-dryrun").onclick = () => verifyOrAttachTempBlock(false);
  document.getElementById("btn-smith-attach-temp").onclick = () => verifyOrAttachTempBlock(true);
  document.getElementById("btn-smith-promote").onclick = promoteTempBlock;

  // Exports
  const wfName = () => encodeURIComponent(document.getElementById("export-wf-name").value || "STEM-EELS 自动线");
  document.getElementById("btn-export-single-pptx").onclick = () => {
    window.location.href = `/api/export/pptx?batch=false&name=${wfName()}`;
  };
  document.getElementById("btn-export-single-html").onclick = () => {
    window.location.href = `/api/export/html?batch=false&name=${wfName()}`;
  };
  document.getElementById("btn-export-single-zip").onclick = () => {
    window.location.href = `/api/export/bundle-zip?batch=false&name=${wfName()}`;
  };
  document.getElementById("btn-export-batch-pptx").onclick = () => {
    showToast("正在批量运行同模态全部数据并按固定网格累加生成大 PPTX...", 3200);
    window.location.href = `/api/export/pptx?batch=true&name=${wfName()}`;
  };
});
