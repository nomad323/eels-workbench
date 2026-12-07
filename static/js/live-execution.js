/* One live frontier per workbench. Controls never queue behind a paused computation. */
function liveExecution({target, settledWrites, publish, refresh, flow, error}) {
  let generation = 0, running, paused = false, wake;
  async function post(url, body) {
    const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const result = await r.json();
    if (!r.ok) throw Error(result.detail || r.statusText);
    return result;
  }
  function control(job, action) {
    if (!job?.token) return;
    const sequence = ++job.sequence;
    const send = async () => {
      if (running !== job || sequence !== job.sequence) return;
      try { await post(`${job.base}/fit-jobs/${job.token}`, {action, sequence}); }
      catch { if (running === job && sequence === job.sequence) setTimeout(send, 300); }
    };
    send();
  }
  function stop() {
    ++generation;
    if (running && !running.obsolete) { running.obsolete = true; control(running, 'cancel'); }
    wake?.();
  }
  function priority(active) {
    paused = active;
    if (running && !running.obsolete) control(running, active ? 'pause' : 'resume');
    if (!active) wake?.();
  }
  async function execute(job) {
    flow(job.id);
    try {
      job.token = (await post(`${job.base}/fit-jobs`, {})).token;
      if (job.obsolete) return; // Unclaimed reservations expire; no worker started.
      if (paused) control(job, 'pause');
      const result = await post(`${job.base}/execute`, {job:job.token});
      // A reply can cross a pointerdown in transit. Don't unmount its captured SVG.
      if (paused && !job.obsolete) await new Promise(resolve => { wake = resolve; });
      if (!job.obsolete && !result.cancelled) {
        if (result.superseded) await refresh(job); // Re-read current graph; never publish an old draft.
        else { flow(null); publish(result.state); }
      }
    } catch (e) { if (!job.obsolete) error(e); }
    finally { wake = null; running = null; flow(null); }
  }
  async function schedule() {
    stop();
    const id = target(), epoch = generation;
    if (!id) return;
    await settledWrites();
    // The only compute wait is for an obsolete worker to unwind at a safe checkpoint.
    await running?.done;
    if (epoch !== generation || target() !== id) return;
    const job = running = {id, base:`/api/nodes/${encodeURIComponent(id)}`, sequence:0};
    job.done = execute(job);
  }
  return {schedule, stop, priority, drained:() => running?.done};
}
