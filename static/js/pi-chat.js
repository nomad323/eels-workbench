/* A thin, local client. No provider credentials, filesystem upload or RPC tool log in the DOM. */
(() => {
  const $ = id => document.getElementById("pi-" + id);
  const storageKey = 'pi-local-key';
  function savedKey() {
    try { return localStorage.getItem(storageKey) || ''; } catch { return ''; }
  }
  let key = savedKey(); // installed by the private desktop entry, never by the public page
  const panel = $("panel"), launcher = $("toggle"), resume = $("return");
  function showChat() {
    if (!panel.open) {
      panel.showModal();
      $("log").scrollTop = $("log").scrollHeight;
      if (!$("message").disabled) $("message").focus();
    }
    resume.hidden = true;
  }
  launcher.onclick = resume.onclick = showChat;
  $("hide").onclick = () => panel.close();
  panel.addEventListener('close', () => {
    resume.hidden = !document.querySelector('.workspace').inert;
    (resume.hidden ? launcher : resume).focus();
  });
  let state = {}, historyRows = [], dialogKey, progressKey, timer, revision = 0, sending = false;
  const workspace = document.querySelector(".workspace");
  let published, refreshId = 0;
  // Read a completed publication once, between steps. Never queue controls behind this request.
  function refreshCanvas() {
    const id = ++refreshId;
    fetch("/api/workflow/state").then(r=>r.json()).then(v=>{
      if (id===refreshId && !state.progress && v.state) applyState(v.state,v.state.export_node,false);
    }).catch(e=>$("error").textContent=e.message);
  }
  async function request(path, body) {
    const used = key;
    const r = await fetch("/api/pi/" + path, {cache:"no-store", method:body ? "POST" : "GET",
      headers:{"X-Workbench-Key":key,"Content-Type":"application/json"}, body:body ? JSON.stringify(body) : undefined});
    if (r.status === 403 && used === key) {
      key='';
      if (used && savedKey() === used) localStorage.removeItem(storageKey);
      $("help").hidden=false; $("connected").hidden=true;
      workspace.inert=false; resume.hidden=true;
      throw Error("连接已失效。请用当前启动器的本机入口文件重新打开工作台。");
    }
    if (r.status === 404 && path === "projects") throw Error("当前服务没有启用 Pi。请在工作台目录用 python run.py 启动。");
    if (!r.ok) throw Error((await r.json()).detail || r.statusText);
    return r.json();
  }
  const guide = setupExperienceEditor($, request);
  function el(tag, value) { const n = document.createElement(tag); n.textContent = value; return n; }
  function renderHistory(messages) {
    const log = $("log"), rows = messages.map(m => JSON.stringify(m));
    if (rows.length === historyRows.length && rows.every((row,i) => row === historyRows[i])) return;
    const follow = !panel.open || log.scrollHeight - log.scrollTop - log.clientHeight < 32;
    // Append new turns without disturbing text selection or announcing the whole log again.
    const append = historyRows.every((row,i) => row === rows[i]);
    if (!append) log.replaceChildren(); // session reset or the backend's bounded history has rolled
    for (const m of messages.slice(append ? historyRows.length : 0)) {
      const turn = document.createElement('article');
      turn.className = 'pi-turn'; turn.dataset.role = m.role;
      turn.append(el('strong', ({user:'你',pi:'Pi',status:'状态'})[m.role] || '状态'), el('p',m.text));
      for (const f of m.files || []) {
        turn.append(el('code',f.path));
        if (f.windows_path !== f.path) turn.append(el('code',f.windows_path || '此主机无可验证的 Windows 路径'));
      }
      log.append(turn);
    }
    if (follow) log.scrollTop = log.scrollHeight;
    historyRows = rows;
  }
  function dialog(d) {
    if (d?.id === dialogKey) return;
    dialogKey = d?.id;
    const div = $("dialog"); div.replaceChildren();
    if (!d) return;
    div.append(el("p", [d.title,d.message].filter(Boolean).join("：")));
    const answer = value => act("reply",{id:d.id, value});
    const button = (label, fn) => { const b=el("button",label); b.onclick=fn; div.append(b); };
    if (d.method === "confirm") { button("同意",()=>answer(true)); button("拒绝",()=>answer(false)); }
    else if (d.method === "select") (d.options || []).forEach(o=>button(o,()=>answer(o)));
    else { const input=el("textarea",""); input.value=d.prefill || ""; input.placeholder=d.placeholder || ""; div.append(input); button("提交",()=>answer(input.value)); }
    button("取消",()=>answer(null));
  }
  let lastPlayback;
  function playback(trace) {
    const signature=JSON.stringify(trace);
    if (lastPlayback===signature) return;
    lastPlayback=signature;
    const strip=$("playback"); strip.hidden=!trace;
    const list=strip.querySelector("ol"); list.replaceChildren();
    if (!trace) return;
    strip.querySelector("span").textContent=({working:"执行中",done:"已完成",failed:"失败",stopped:"已停止"})[trace.status];
    for (const step of trace.steps) list.append(el("li",step.title+" · "+step.node));
    list.scrollLeft=list.scrollWidth;
  }
  function render(s) {
    const wasBusy = state.busy;
    if (s.phase === 'closed' && state.phase && state.phase !== 'closed') $('resumable').checked=false;
    if (s.phase === 'closed' && state.phase !== 'closed') $('setup').open=true;
    if (s.phase === 'idle' && (!state.phase || ['closed','starting'].includes(state.phase))) $('setup').open=false;
    $('project-name').textContent = s.folder && s.phase !== 'closed' ? ' · '+s.folder : '';
    state=s;
    guide(!!s.busy);
    playback(s.playback);
    if (s.busy || wasBusy) workspace.inert=!!s.busy;
    resume.hidden = !s.busy || panel.open;
    if (s.busy && !wasBusy) Live.stop();
    $("phase").textContent = ({handoff:"正在核对 Pi 会话",releasing:"正在交给终端",starting:"正在连接 Pi",idle:s.busy?"等候计算退出":"就绪",working:"Pi 正在处理，可追加指令",stopping:"正在停止，等待安全退出",closed:"已连接 · 请选择项目开始会话",closing:"正在结束会话",failed:"连接中断"})[s.phase];
    $("open").disabled = $("folder").disabled = $("resumable").disabled = s.busy || s.phase !== "closed";
    if (s.phase !== "closed") $("resumable").checked=!!s.resumable;
    $("handoff").disabled = s.phase !== "idle" || s.busy || !s.resumable || !!s.dialog;
    $("terminal").hidden = !s.terminal;
    if (s.terminal) {
      $("phase").textContent = "网页已交接，可在终端继续这段对话";
      $("shell").textContent = "在运行工作台的电脑另开 "+s.terminal.shell+"，执行：";
      $("command").value = s.terminal.command;
    }
    $("close").textContent = s.terminal ? "清除网页记录" : "结束会话";
    $("close").disabled = (s.busy && s.phase !== "stopping") || (s.phase === "closed" && !s.terminal);
    if (s.terminal_writing) $("phase").textContent = "原生 Pi 正在更新工作台";
    $("stop").disabled = s.terminal_writing || !s.busy || !["starting","working","idle"].includes(s.phase);
    $("message").disabled = $("send").disabled = s.terminal_writing || !["idle","working"].includes(s.phase);
    $("send").textContent = s.phase === 'working' ? '追加指令' : '发送';
    if (s.phase !== "closed" && s.folder) $("folder").value=s.folder;
    renderHistory(s.messages);
    dialog(s.dialog);
    if (s.progress && JSON.stringify(s.progress)!==progressKey) {
      ++refreshId; progressKey=JSON.stringify(s.progress); showRunProgress(s.progress);
    } else if (s.publication !== undefined && !s.publishing && !s.progress && s.publication !== published) {
      if (published !== undefined && !(wasBusy && !s.busy)) { setTreeFlow(null); refreshCanvas(); }
      published=s.publication; progressKey=null;
    }
    if (wasBusy && !s.busy) {
      progressKey=null; setTreeFlow(null);
      document.querySelector('.figure-stage').removeAttribute('aria-busy');
      refreshCanvas();
    }
  }
  async function poll() {
    clearTimeout(timer);
    const version=revision;
    try { const s=await request("state"); if (version===revision && !sending) render(s); }
    catch (e) { $("error").textContent=e.message; }
    if (key && version===revision && !sending) timer=setTimeout(poll,state.busy?250:1200);
  }
  async function act(cmd, body={}) {
    if (sending) return;
    ++revision; sending=true; clearTimeout(timer);
    try { const s=await request(cmd,body); $("error").textContent=""; render(s); return true; }
    catch(e) { $("error").textContent=e.message; return false; }
    finally { sending=false; if(key) timer=setTimeout(poll,100); }
  }
  $("open").onclick=()=>{
    const folder=$("folder").value.trim();
    const resumable=$("resumable").checked;
    const retention=resumable?"Pi 会在本机保存原生会话记录，可能含工具输出及文件片段，以便终端接续。":"临时会话不落盘，不能转给终端。";
    if (folder && confirm("在此目录启动本机 Pi？它使用已配置的模型服务。\n"+folder+"\n"+retention)) act("open",{folder,resumable});
  };
  $("close").onclick=()=>{
    const notice=state.terminal?"清除网页上的对话和接续命令？不关闭原生终端，也不删除 Pi 会话文件。":"结束网页的 Pi 进程并清除内存对话？已导出的文件不删除，正在运行的数值核仍须退出。";
    if(confirm(notice)) act(state.phase==="stopping"?"end-stalled":"close");
  };
  $("stop").onclick=()=>act("stop");
  $("handoff").onclick=()=>{
    if(confirm("结束网页端 Pi 连接、改用原生终端继续同一会话？工作台和结果保留。")) act("handoff");
  };
  $("copy").onclick=async ()=>{
    try { await navigator.clipboard.writeText($("command").value); $("error").textContent=""; }
    catch { $("command").select(); $("error").textContent="请复制选中的命令。"; }
  };
  const input=$("message");
  input.onkeydown=e=>{
    if(e.key !== "Enter" || e.shiftKey || e.isComposing || e.keyCode===229) return;
    e.preventDefault();
    if(!e.repeat && !$("send").disabled && !sending) $("form").requestSubmit();
  };
  $("form").onsubmit=async e=>{
    e.preventDefault();
    const draft=input.value, message=draft.trim();
    if(message && !$("send").disabled && await act("message",{message}) && input.value===draft) input.value="";
  };
  async function connect() {
    const attempt=key;
    ++revision; clearTimeout(timer);
    try {
      const r=await request("projects");
      if (key!==attempt) return;
      $("projects").replaceChildren();
      for(const p of r.projects) { const o=el("option",""); o.value=p; $("projects").append(o); }
      $("help").hidden=true; $("connected").hidden=false; $("error").textContent="";
      await poll();
    } catch(e) { if (!key || key===attempt) { $("help").hidden=false; $("error").textContent=e.message; } }
  }
  window.addEventListener('storage', e=>{
    if (e.storageArea===localStorage && e.key===storageKey && e.newValue && e.newValue!==key) {
      key=e.newValue; connect();
    }
  });
  if (key) connect();
})();
