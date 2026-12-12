/* Personal method notes are persisted only on explicit edits (not on opening the panel). */
function setupExperienceEditor($, request) {
  const panel = $('experience'), input = $('guide'), save = $('guide-save');
  const reload = $('guide-load'), status = $('guide-status');
  let version = null, original = '', loading = false, busy = false;
  const dirty = () => version !== null && input.value !== original;
  function controls() {
    input.disabled = loading || busy || version === null;
    save.disabled = input.disabled || !dirty();
    reload.disabled = loading;
  }
  async function exchange(write) {
    if (loading) return;
    loading = true; controls();
    try {
      const r = write ? await request('experience/edit', {revision:version, text:input.value})
                      : await request('experience/read');
      version = r.revision; input.value = original = r.text;
      status.textContent = write ? '已保存' : '';
    } catch (e) { status.textContent = String(e.message); }
    finally { loading = false; controls(); }
  }
  input.oninput = () => { status.textContent = '未保存'; controls(); };
  save.onclick = () => exchange(true);
  reload.onclick = () => { if (!dirty() || confirm('放弃未保存的经验编辑，读取最新版本？')) exchange(false); };
  panel.ontoggle = () => { if (panel.open && !dirty()) exchange(false); };
  return running => {
    const finished = busy && !running;
    busy = running; controls();
    if (finished && panel.open && !dirty()) exchange(false);
  };
}
