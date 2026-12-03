/* Management is independent of loading: even a recipe with missing sources can be renamed. */
function bindRecipeLibrary() {
  const select=document.getElementById('recipe-select'), library=document.getElementById('recipe-library');
  const list=library.querySelector('select');
  const post=(action,body)=>apiFetch('/api/recipes/'+action,{method:'POST',body:JSON.stringify(body)});
  function refresh(){list.replaceChildren(...Array.from(select.options).filter(o=>o.value).map(o=>o.cloneNode(true)));}
  document.getElementById('btn-manage-recipes').onclick=()=>{refresh(); if(select.value)list.value=select.value;library.showModal();};
  library.querySelectorAll('[data-action]').forEach(button=>button.onclick=async()=>{
    const filename=list.value, action=button.dataset.action; if(!filename)return;
    const payload={filename};
    if(action==='rename'){payload.name=prompt('新的自动线名称：',filename.replace(/\.workflow\.json$/,''))?.trim();if(!payload.name)return;}
    else if(!confirm(`删除已保存的「${filename}」？当前树和实验数据不会被删除。`))return;
    try{const r=await post(action,payload);APP_STATE.recipe_filename=r.recipe_filename;populateRecipes(r.recipes);select.value=r.recipe_filename||'';refresh();showToast('自动线库已更新');}
    catch(e){showToast(e.message);}
  });
  select.onchange=async()=>{
    const filename=select.value;if(!filename)return;
    try{await flushExportUpdates();const r=await post('load',{filename});applyState(r.state);showToast('已加载自动线');}
    catch(e){select.value=APP_STATE?.recipe_filename||'';showToast(e.message);}
  };
  document.getElementById('btn-save-recipe').onclick=async()=>{
    const filename=APP_STATE?.recipe_filename;
    let overwrite=null;
    if(filename){
      const d=document.getElementById('recipe-save-choice');d.returnValue='cancel';
      d.querySelector('p').textContent=`保存「${filename}」的改动？`;
      const choice=await new Promise(resolve=>{d.addEventListener('close',()=>resolve(d.returnValue),{once:true});d.showModal();});
      if(choice==='overwrite')overwrite=filename;else if(choice!=='copy')return;
    }
    const name=overwrite || prompt('为这条自动线命名：',filename?filename.replace(/\.workflow\.json$/,'_副本'):'我的EELS自动线')?.trim();if(!name)return;
    try{await flushExportUpdates();const r=await post('save',{name,overwrite,description:'界面保存的自动线配方'});
      APP_STATE.recipe_filename=r.saved;populateRecipes(r.recipes);select.value=r.saved;showToast('已保存自动线：'+r.saved);
    }catch(e){showToast(e.message);}
  };
}
