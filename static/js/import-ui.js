/* Explicit import assembly. File access is limited to user-selected Files/folders.
 * Missing companions are never claimed to have been found on the browser's disk.
 */
(function (root) {
  const labels = {eels:'EELS 数据',eels_json:'EELS JSON',haadf:'HAADF 数据',haadf_json:'HAADF JSON'};
  let hooks, nodeId = null, signature = '', draft = {}, available = [], anchor = '', anchorRole = '', folderFiles = [], request = 0, busy = false;
  const get = id => document.getElementById(id);
  const combo = () => get('import-combination').value;
  const format = () => get('import-format').value;
  const roles = () => (combo() === 'paired' ? ['eels','haadf'] : [combo()]).flatMap(r => format() === 'npy' ? [r,r+'_json'] : [r]);
  function payload() { return {combination:combo(),file_format:format(),anchor,anchor_role:anchorRole,files:Object.fromEntries(Object.entries(draft).filter(([role])=>roles().includes(role))),
    allow_uncalibrated:get('import-uncalibrated').checked,node_id:nodeId,new_root:get('import-new-root').checked,
    dm4_dataset:format()==='dm4'?Number(get('import-dm4-index').value):0,
    haadf_dm4_dataset:format()==='dm4'&&combo()==='paired'?Number(get('import-haadf-index').value):0}; }
  function message(value, failed = false) { get('import-status').textContent = value; get('import-status').classList.toggle('is-error', failed); }
  function renderRoles() {
    const box = get('import-file-roles'); box.replaceChildren();
    for (const role of roles()) {
      const row = document.createElement('div'); row.className='import-file-role';
      const label = document.createElement('label'); label.textContent=labels[role];
      const select = document.createElement('select'); select.setAttribute('aria-label',labels[role]+' 文件');
      select.add(new Option('— 未匹配，请选择或补传 —',''));
      const ext = role.endsWith('_json') ? '.json' : '.'+format();
      for (const name of available.filter(n=>n.toLowerCase().endsWith(ext))) select.add(new Option(name,name));
      select.value=draft[role] || '';
      select.onchange=()=> { draft[role]=select.value; resolve(); };
      label.appendChild(select);
      const input=document.createElement('input');input.type='file';input.accept=ext;input.hidden=true;
      input.setAttribute('aria-label','补传'+labels[role]);
      input.onchange=()=>{if(input.files.length) upload([...input.files],role); input.value='';};
      const button=document.createElement('button');button.className='btn';button.type='button';button.textContent='补传';
      button.setAttribute('aria-label','补传'+labels[role]+'文件');button.onclick=()=>input.click();
      row.append(label,button,input);box.appendChild(row);
    }
    get('file-upload-input').accept=format()==='npy'?'.npy,.json':'.dm4';
    get('import-uncalibrated').closest('label').hidden=format()!=='npy';
    get('import-dm4-options').hidden=format()!=='dm4';
    get('import-haadf-index-label').hidden=combo()!=='paired';
    updateIndexSummary();
  }
  function updateIndexSummary() {
    get('import-dm4-summary').textContent=`DM4 数据集索引：主文件 ${get('import-dm4-index').value}`+
      (combo()==='paired'?` / HAADF ${get('import-haadf-index').value}`:'');
  }
  function validIndices() {
    return ['import-dm4-index',...(combo()==='paired'?['import-haadf-index']:[])].every(id=>get(id).value!==''&&get(id).validity.valid);
  }
  async function resolve() {
    if (!hooks || busy) return;
    const serial=++request, target=nodeId;
    get('btn-apply-import').disabled=true;
    try {
      const result=await hooks.api('/api/imports/resolve',{method:'POST',body:JSON.stringify(payload())});
      if(serial!==request || target!==nodeId) return;
      draft=result.files;available=result.available;renderRoles();
      get('btn-apply-import').disabled=!result.complete;
      message(result.complete?'配对就绪，点击“应用导入”加载到所选起点。'+(result.warnings || []).join('；'):
        '未找到：'+result.missing.map(r=>labels[r]).join('、')+'。请补传，或授权选择数据文件夹后再匹配一次。');
    } catch(error) {if(serial===request)message('配对失败：'+error.message,true);}
  }
  // Match only the anchor's own directory and same acquisition; no broad folder upload.
  function companions(files, first) {
    const names = new Map();for(const f of files){const key=f.name.toLowerCase();if(!names.has(key))names.set(key,[]);names.get(key).push(f);}
    const found=names.get(first.name.toLowerCase()) || [];
    const chosen=found.length===1?found[0]:first;
    const parent=(chosen.webkitRelativePath || '').replace(/[^/]*$/,'');
    const same=files.filter(f=>!parent || (f.webkitRelativePath || '').replace(/[^/]*$/,'')===parent);
    const match=first.name.match(/^(.*?)(EELS\s+Image|EELS|HAADF)(\s+\d+)\.(npy|json|dm4)$/i);
    const wanted=new Set([first.name.toLowerCase(),first.name.replace(/\.(npy|json|dm4)$/i,'.'+format()).toLowerCase()]);
    if(format()==='npy')wanted.add(first.name.replace(/\.(npy|json)$/i,'.json').toLowerCase());
    if(match && combo()==='paired') {
      const others=/^HAADF$/i.test(match[2])?['EELS','EELS Image']:['HAADF'];
      const present=others.filter(kind=>same.some(f=>f.name.toLowerCase()===(match[1]+kind+match[3]+'.'+format()).toLowerCase()));
      if(present.length===1)for(const ext of format()==='npy'?['npy','json']:['dm4'])wanted.add((match[1]+present[0]+match[3]+'.'+ext).toLowerCase());
    }
    return same.filter(f=>wanted.has(f.name.toLowerCase()) && (names.get(f.name.toLowerCase()) || []).filter(x=>!parent || (x.webkitRelativePath || '').startsWith(parent)).length===1);
  }
  async function upload(files, role='') {
    if(busy)return;
    const allowed=format()==='npy'?/\.(npy|json)$/i:/\.dm4$/i;
    if(files.some(f=>!allowed.test(f.name))){message('文件格式与当前选择不符，请先选择 NPY 或 DM4。',true);return;}
    busy=true;get('btn-apply-import').disabled=true;
    const target=nodeId, serial=++request;
    const first=files[0];
    if(!role){draft={};anchor=first.name;anchorRole='';}
    else{draft[role]=first.name;anchor=first.name;anchorRole=role;}
    const selected=new Map(files.map(f=>[f.name.toLowerCase(),f]));
    for(const f of companions(folderFiles,first))if(!selected.has(f.name.toLowerCase()))selected.set(f.name.toLowerCase(),f);
    const body=new FormData();body.append('stage','true');for(const f of selected.values())body.append('files',f,f.name);
    message('正在上传并尝试一次自动配对…');
    try{
      const result=await hooks.api('/api/upload-files',{method:'POST',body});
      if(target!==nodeId || serial!==request)return;
      available=result.available || result.saved || [];hooks.datasets(result.datasets,result.state?.active_dataset?.group_key);
      // Uploading stages trusted files. It does not silently replace another root.
    }catch(error){if(serial===request)message('上传失败：'+error.message,true);return;}
    finally{busy=false;}
    if(target===nodeId && serial===request)await resolve();
  }
  function sync(id, dataset, params={}) {
    const next=JSON.stringify([id,dataset?.group_key,params.dm4_dataset,params.haadf_dm4_dataset]);
    if(next===signature)return;
    signature=next;nodeId=id;++request;anchor='';anchorRole='';draft={};
    if(dataset?.combination)get('import-combination').value=dataset.combination;
    if(dataset?.file_format)get('import-format').value=dataset.file_format;
    get('import-dm4-index').value=params.dm4_dataset ?? 0;
    get('import-haadf-index').value=params.haadf_dm4_dataset ?? 0;
    if(dataset?.files){draft={...dataset.files};for(const v of Object.values(draft))if(v && !available.includes(v))available.push(v);}
    get('btn-apply-import').disabled=true;renderRoles();
    message(dataset?'当前起点已载入；选择起始文件可重新配对/导入。':'选择起始文件，或选择已有数据后新增起点。');
  }
  function init(callbacks) {
    hooks=callbacks;
    for(const id of ['import-combination','import-format'])get(id).onchange=()=>{++request;draft={};anchor='';anchorRole='';renderRoles();get('btn-apply-import').disabled=true;message('选择起始文件；所选组合不会自动借用旧文件。');};
    get('import-uncalibrated').onchange=resolve;
    for(const id of ['import-dm4-index','import-haadf-index'])get(id).onchange=()=>{updateIndexSummary();if(validIndices())resolve();else{get('btn-apply-import').disabled=true;message('DM4 索引须为非负整数。',true);}};
    get('file-upload-input').onchange=e=>{const files=[...e.target.files];e.target.value='';if(files.length)upload(files);};
    get('btn-import-folder').onclick=()=>get('import-folder-input').click();
    get('import-folder-input').onchange=async e=>{
      folderFiles=[...e.target.files];e.target.value='';
      if(!folderFiles.length)return;
      if(!anchor){message('文件夹已授权。请选择一个起始文件，只上传同名/同采集号匹配到的文件。');return;}
      const candidates=folderFiles.filter(f=>f.name===anchor);
      if(candidates.length!==1){message('文件夹中的起始文件不存在或重名，请重新选择起始文件。',true);return;}
      await upload([candidates[0]],anchorRole);
    };
    get('btn-apply-import').onclick=async()=>{
      if(busy)return;
      if(format()==='dm4'&&!validIndices()){message('DM4 索引须为非负整数。',true);return;}
      busy=true;const target=nodeId, body=payload();get('btn-apply-import').disabled=true;
      try{
        const result=await hooks.api('/api/imports/apply',{method:'POST',body:JSON.stringify(body)});
        hooks.datasets(result.datasets,result.state?.active_dataset?.group_key);
        hooks.state(result.state,result.node_id);message('已载入所选数据；不兼容的旧下游保留设置并暂停。');
      }catch(error){message('导入失败（未替换原分支）：'+error.message,true);}
      finally{busy=false;if(nodeId===target)get('btn-apply-import').disabled=false;}
    };
    renderRoles();
  }
  root.ImportUI={init,sync};
})(window);
