/* Directory-wide staging and per-role uploads. Cached acquisitions are metadata
 * for a future batch runner, not decoded arrays or automatically created roots.
 */
(function (root) {
  const labels = {eels:'EELS 数据',eels_json:'EELS JSON',haadf:'HAADF 数据',haadf_json:'HAADF JSON'};
  const supported = /\.(npy|json|dm4)$/i;
  let hooks, nodeId = null, signature = '', draft = {}, available = [], groupId = '', queue = {groups:[]}, request = 0, busy = false, selection = null;
  const get = id => document.getElementById(id);
  const combo = () => get('import-combination').value;
  const bases = () => combo() === 'paired' ? ['eels','haadf'] : [combo()];
  const isDM4 = base => /\.dm4$/i.test(draft[base] || '');
  const roles = () => bases().flatMap(r => isDM4(r) ? [r] : [r,r+'_json']);
  const primary = () => combo() === 'haadf' ? 'haadf' : 'eels';
  const groups = () => (queue.groups || []).filter(g => g.selection.combination === combo());
  const indexIds = () => [...(isDM4(primary())?['import-dm4-index']:[]),
    ...(combo()==='paired'&&isDM4('haadf')?['import-haadf-index']:[])];
  function payload(apply=false) {
    return {combination:combo(),group_id:groupId,files:Object.fromEntries(Object.entries(draft).filter(([role])=>roles().includes(role))),
      allow_uncalibrated:true,node_id:nodeId,new_root:false,
      ...(apply?{dm4_dataset:isDM4(primary())?Number(get('import-dm4-index').value):0,
        haadf_dm4_dataset:combo()==='paired'&&isDM4('haadf')?Number(get('import-haadf-index').value):0}:{})};
  }
  function message(value, failed=false) { hooks.status(value,failed); }
  function setRole(role, name) {
    // A JSON matched to the previous data file must not follow a different data file.
    const replaced=!role.endsWith('_json')&&draft[role]&&draft[role]!==name;
    draft[role]=name;
    if(replaced||isDM4(role))delete draft[role+'_json'];
  }
  function renderQueue() {
    const select=get('import-cached-group');select.replaceChildren();
    for(const group of groups())select.add(new Option(group.label,group.group_id));
    select.value=groupId;select.disabled=busy;
    get('import-cached-group-label').hidden=groups().length<2;
  }
  function renderRoles() {
    const box=get('import-file-roles');box.replaceChildren();
    for(const role of roles()) {
      const row=document.createElement('div');row.className='import-file-role';
      const label=document.createElement('label');label.textContent=labels[role];
      const select=document.createElement('select');select.setAttribute('aria-label',labels[role]+' 文件');
      select.add(new Option('—',''));const json=role.endsWith('_json');
      for(const name of available.filter(n=>json?/\.json$/i.test(n):/\.(npy|dm4)$/i.test(n)))select.add(new Option(name,name));
      select.value=draft[role]||'';select.disabled=busy;
      select.onchange=()=>{setRole(role,select.value);renderRoles();resolve();};
      label.appendChild(select);
      const input=document.createElement('input');input.type='file';input.accept=json?'.json':'.npy,.dm4';input.hidden=true;input.disabled=busy;
      input.setAttribute('aria-label','上传'+labels[role]);
      input.onchange=()=>{const file=input.files[0];input.value='';if(file)uploadRole(file,role);};
      const button=document.createElement('button');button.className='btn';button.type='button';button.textContent='上传';button.disabled=busy;
      button.setAttribute('aria-label','上传'+labels[role]+'文件');button.onclick=()=>input.click();
      row.append(label,button,input);box.appendChild(row);
    }
    get('import-combination').disabled=busy;get('import-folder-input').disabled=busy;
    get('import-dm4-options').hidden=!indexIds().length;
    get('import-primary-index-label').hidden=!isDM4(primary());
    get('import-haadf-index-label').hidden=combo()!=='paired'||!isDM4('haadf');
    updateIndexSummary();renderQueue();
  }
  function updateIndexSummary() {
    const parts=[];
    if(isDM4(primary()))parts.push(`主文件 ${get('import-dm4-index').value}`);
    if(combo()==='paired'&&isDM4('haadf'))parts.push(`HAADF ${get('import-haadf-index').value}`);
    get('import-dm4-summary').textContent='DM4 数据集索引：'+parts.join(' / ');
  }
  function validIndices() {return indexIds().every(id=>get(id).value!==''&&get(id).validity.valid);}
  function updateResolution(quiet=false) {
    get('btn-apply-import').disabled=busy||!selection?.complete||!validIndices();
    if(quiet)return;
    if(!validIndices()){message('DM4 索引须为非负整数。',true);return;}
    message(groups().length>1?`已缓存 ${groups().length} 组，待批量处理`:'就绪');
  }
  function chooseGroup(group) {
    groupId=group?.group_id||'';selection=group?.selection||null;
    draft={...(selection?.files||{})};available=[...(selection?.available||[])];
    renderRoles();updateResolution();
  }
  function restoreQueue(value) {queue=value||{groups:[]};if(hooks)renderQueue();}
  async function resolve() {
    if(!hooks||busy)return;
    const serial=++request,target=nodeId;get('btn-apply-import').disabled=true;
    try {
      const result=await hooks.api('/api/imports/resolve',{method:'POST',body:JSON.stringify(payload()),statusText:'正在匹配…'});
      if(serial!==request||target!==nodeId)return;
      selection=result;draft={...result.files};available=result.available;
      const group=groups().find(g=>g.group_id===groupId);if(group)group.selection=result;
      renderRoles();updateResolution();
    }catch(error){if(serial===request)message(error.message,true);}
  }
  async function uploadRole(file,role) {
    if(busy)return;
    const json=role.endsWith('_json');
    if(!(json?/\.json$/i:/\.(npy|dm4)$/i).test(file.name)){message('文件格式不符',true);return;}
    const target=nodeId,serial=++request,body=new FormData();
    body.append('stage','true');body.append('group_id',groupId);body.append('files',file,file.name);
    busy=true;renderRoles();updateResolution(true);
    let success=false;
    try {
      const result=await hooks.api('/api/upload-files',{method:'POST',body,statusText:'正在上传…',onUploadProgress:()=>{}});
      if(target!==nodeId||serial!==request)return;
      available=result.available||result.saved||[];setRole(role,file.name);success=true;
    }catch(error){if(serial===request)message(error.message,true);}
    finally{busy=false;renderRoles();updateResolution(true);}
    if(success)await resolve();
  }
  async function uploadDirectory(files) {
    if(busy)return;
    files=files.filter(file=>supported.test(file.name));if(!files.length){message('目录内没有数据文件');return;}
    const target=nodeId,serial=++request,body=new FormData();body.append('combination',combo());
    for(const file of files)body.append('files',file,file.webkitRelativePath||file.name);
    busy=true;renderRoles();updateResolution(true);
    let success=false;
    try {
      const result=await hooks.api('/api/imports/upload-directory',{method:'POST',body,statusText:'正在上传目录…',onUploadProgress:()=>{}});
      queue=result.queue;
      if(target!==nodeId||serial!==request)return;
      chooseGroup(groups().find(g=>g.selection.complete)||groups()[0]);success=true;
    }catch(error){if(serial===request)message(error.message,true);}
    finally{busy=false;renderRoles();updateResolution(!success);}
  }
  function sync(id,dataset,params={}) {
    const next=JSON.stringify([id,dataset?.group_key,params.dm4_dataset,params.haadf_dm4_dataset]);
    if(next===signature)return;
    signature=next;nodeId=id;++request;groupId='';draft={};selection=null;available=[];
    if(dataset?.combination)get('import-combination').value=dataset.combination;
    get('import-dm4-index').value=params.dm4_dataset??0;get('import-haadf-index').value=params.haadf_dm4_dataset??0;
    const group=groups().find(g=>g.dataset_key===dataset?.group_key);
    if(group||!dataset&&groups().length){chooseGroup(group||groups()[0]);return;}
    if(dataset?.files){draft={...dataset.files};available=Object.values(draft).filter(Boolean);}
    renderRoles();updateResolution();
  }
  function init(callbacks) {
    hooks=callbacks;
    get('import-combination').onchange=async()=>{
      const serial=++request;groupId='';draft={};available=[];selection=null;renderRoles();updateResolution();
      try {
        const result=await hooks.api('/api/imports/queue?combination='+encodeURIComponent(combo()));
        if(serial!==request)return;
        restoreQueue(result);chooseGroup(groups().find(g=>g.selection.complete)||groups()[0]);
      }catch(error){if(serial===request)message(error.message,true);}
    };
    for(const id of ['import-dm4-index','import-haadf-index'])get(id).onchange=()=>{updateIndexSummary();updateResolution();};
    get('import-cached-group').onchange=e=>{++request;chooseGroup(groups().find(g=>g.group_id===e.target.value));};
    get('import-folder-input').onchange=e=>{const files=[...e.target.files];e.target.value='';if(files.length)uploadDirectory(files);};
    get('btn-apply-import').onclick=async()=>{
      if(busy||!selection?.complete)return;
      if(!validIndices()){message('DM4 索引须为非负整数。',true);return;}
      busy=true;const target=nodeId,serial=++request,body=payload(true);renderRoles();updateResolution(true);
      try {
        const result=await hooks.api('/api/imports/apply',{method:'POST',body:JSON.stringify(body),statusText:'正在导入…'});
        if(serial!==request||target!==nodeId)return;
        const group=groups().find(g=>g.group_id===groupId);
        if(group)group.dataset_key=result.state.nodes.find(n=>n.node_id===result.node_id)?.dataset?.group_key;
        hooks.state(result.state,result.node_id);
      }catch(error){message(error.message,true);}
      finally{busy=false;renderRoles();updateResolution(true);}
    };
    renderRoles();
  }
  root.ImportUI={init,sync,restoreQueue};
})(window);
