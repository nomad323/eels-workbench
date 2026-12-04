/* File management is independent of importing a workflow into the tree. */
function bindRecipeLibrary() {
  const library = document.getElementById('recipe-library');
  const openButton = document.getElementById('btn-open-recipe-library');
  const saveButton = document.getElementById('btn-save-recipe');
  const closeButton = library.querySelector('header button');
  const list = document.getElementById('recipe-library-list');
  const empty = document.getElementById('recipe-library-empty');
  const status = document.getElementById('recipe-library-status');
  const error = document.getElementById('recipe-library-error');
  const actions = [...library.querySelectorAll('[data-action]')];
  const preview = document.getElementById('recipe-preview');
  const previewTitle = document.getElementById('recipe-preview-title');
  const previewViewport = document.getElementById('recipe-preview-viewport');
  const previewStatus = document.getElementById('recipe-preview-status');
  const previewError = document.getElementById('recipe-preview-error');
  const fileDialog = document.getElementById('recipe-file-dialog');
  const fileLabel = fileDialog.querySelector('label');
  const fileName = fileLabel.querySelector('input');
  const confirmFile = fileDialog.querySelector('button[type="submit"]');
  let recipes = [];
  let selected = null;
  let busy = false;
  let previewRequest = null;
  let stopPreviewLayout = null;

  const post = (action, body, statusText) => apiFetch('/api/recipes/' + action, {
    method: 'POST', body: JSON.stringify(body), statusText,
  });
  const basename = filename => filename.replace(/\.workflow\.json$/, '');

  function showError(message = '') {
    error.hidden = !message;
    error.textContent = message;
  }

  function syncSelection() {
    for (const row of list.rows) {
      const active = row.dataset.filename === selected;
      row.classList.toggle('is-selected', active);
      row.cells[0].firstElementChild.setAttribute('aria-pressed', String(active));
    }
    for (const button of actions) button.disabled = busy || !selected;
    closeButton.disabled = busy;
    const selection = !selected ? '' : selected === APP_STATE?.recipe_filename ? ' · 已选中当前流程' : ' · 已选中 1 项';
    status.textContent = `${recipes.length} 个流程${selection}`;
  }

  function renderList() {
    list.replaceChildren(...recipes.map(recipe => {
      const row = document.createElement('tr');
      row.dataset.filename = recipe.filename;
      const name = document.createElement('button');
      name.className = 'recipe-file-name';
      name.type = 'button';
      name.textContent = name.title = recipe.name;
      row.insertCell().append(name);
      row.insertCell().textContent = recipe.node_count;
      const file = row.insertCell();
      file.textContent = file.title = recipe.filename;
      return row;
    }));
    if (!recipes.some(recipe => recipe.filename === selected)) selected = null;
    empty.hidden = !!recipes.length;
    syncSelection();
  }

  function setRecipes(items, selection = selected) {
    recipes = items || [];
    selected = selection;
    if (library.open) renderList();
  }

  function ask(dialog) {
    dialog.returnValue = 'cancel';
    return new Promise(resolve => {
      dialog.addEventListener('close', () => resolve(dialog.returnValue), {once: true});
      dialog.showModal();
    });
  }

  fileDialog.querySelector('button[type="button"]').onclick = () => fileDialog.close('cancel');
  fileName.oninput = () => fileName.setCustomValidity(fileName.value.trim() ? '' : '请输入流程名称。');

  async function askForFile({title, message, value, confirm, danger = false}) {
    fileDialog.querySelector('h3').textContent = title;
    fileDialog.querySelector('p').textContent = message;
    fileLabel.hidden = fileName.disabled = value === undefined;
    fileName.value = value ?? '';
    fileName.setCustomValidity('');
    confirmFile.textContent = confirm;
    confirmFile.className = danger ? 'btn btn-danger' : 'btn btn-primary';
    const choice = ask(fileDialog);
    if (!fileName.disabled) {
      fileName.focus();
      fileName.select();
    }
    if (await choice === 'confirm') return fileName.disabled ? true : fileName.value.trim();
    return null;
  }

  openButton.onclick = () => {
    showError();
    selected = APP_STATE?.recipe_filename || null;
    renderList();
    library.showModal();
    const fileView = list.closest('.recipe-library-files');
    fileView.scrollTop = 0;
    list.querySelector('.is-selected')?.scrollIntoView({block: 'nearest'});
  };
  library.addEventListener('cancel', event => { if (busy) event.preventDefault(); });
  list.onclick = event => {
    const row = event.target.closest('tr');
    if (!row || busy) return;
    selected = row.dataset.filename;
    showError();
    syncSelection();
    row.cells[0].firstElementChild.focus({preventScroll: true});
  };
  list.ondblclick = event => { if (event.target.closest('tr')) runAction('load'); };

  function clearPreview() {
    previewRequest?.abort();
    previewRequest = null;
    stopPreviewLayout?.();
    stopPreviewLayout = null;
    previewViewport.replaceChildren();
  }
  preview.addEventListener('close', () => { if (!preview.open) clearPreview(); });

  async function openPreview(recipe) {
    if (preview.open) return;
    clearPreview();
    previewTitle.textContent = '流程图预览 · ' + recipe.name;
    previewTitle.title = recipe.name;
    previewStatus.textContent = '正在读取已保存流程…';
    previewError.hidden = previewViewport.hidden = true;
    const controller = new AbortController();
    previewRequest = controller;
    preview.showModal();
    try {
      const query = new URLSearchParams({filename: recipe.filename});
      const res = await fetch('/api/recipes/preview?' + query, {signal: controller.signal});
      const result = await res.json();
      if (!res.ok) throw new Error(result.detail || res.statusText);
      await document.fonts.ready;
      if (!preview.open || controller.signal.aborted) return;
      previewViewport.hidden = false;
      stopPreviewLayout = renderReadOnlyWorkflow(previewViewport, result.nodes);
      previewStatus.textContent = `${result.nodes.length} 个积木`;
    } catch (err) {
      if (!preview.open || controller.signal.aborted) return;
      previewViewport.hidden = true;
      previewStatus.textContent = '';
      previewError.textContent = '预览失败：' + err.message;
      previewError.hidden = false;
    }
  }

  async function runAction(action) {
    if (!selected || busy) return;
    const filename = selected;
    const recipe = recipes.find(item => item.filename === filename);
    if (action === 'preview') return openPreview(recipe);
    const payload = {filename};
    if (action === 'rename') {
      payload.name = await askForFile({title: '重命名流程', message: `当前文件：${filename}`, value: recipe.name, confirm: '重命名'});
      if (!payload.name) return;
    } else if (action === 'delete') {
      const confirmed = await askForFile({title: '删除流程', message: `确定删除「${recipe.name}」？只移除仓库中的流程文件，不会清空当前积木树或删除实验数据。`, confirm: '确认删除', danger: true});
      if (!confirmed) return;
    }
    const label = {load: '导入', rename: '重命名', delete: '删除'}[action];
    showError();
    busy = true;
    syncSelection();
    status.textContent = `正在${label}流程…`;
    try {
      await flushExportUpdates();
      const result = await post(action, payload, status.textContent);
      if (action === 'load') {
        applyState(result.state);
        library.close();
        showToast('已导入流程：' + recipe.name);
      } else {
        APP_STATE.recipe_filename = result.recipe_filename;
        const renamed = action === 'rename' && result.recipes.find(item => item.name === payload.name &&
          (item.filename === filename || !recipes.some(previous => previous.filename === item.filename)));
        setRecipes(result.recipes, renamed?.filename || null);
      }
    } catch (err) {
      showError(`${label}失败：${err.message}`);
    } finally {
      busy = false;
      syncSelection();
      if (library.open) (list.querySelector('.is-selected button') || closeButton).focus();
    }
  }
  for (const button of actions) button.onclick = () => runAction(button.dataset.action);

  saveButton.onclick = async () => {
    if (!APP_STATE || saveButton.disabled) return;
    const filename = APP_STATE.recipe_filename;
    let overwrite = null;
    if (filename) {
      const dialog = document.getElementById('recipe-save-choice');
      dialog.querySelector('p').textContent = `保存「${filename}」的改动？`;
      const choice = await ask(dialog);
      if (choice === 'overwrite') overwrite = filename;
      else if (choice !== 'copy') return;
    }
    const name = overwrite || await askForFile({title: '保存流程', message: '将当前积木树及设置保存到流程仓库。',
      value: filename ? basename(filename) + '_副本' : '我的 EELS 流程', confirm: '保存'});
    if (!name) return;
    saveButton.disabled = openButton.disabled = true;
    try {
      await flushExportUpdates();
      const result = await post('save', {name, overwrite, description: '界面保存的流程配方'}, '正在保存流程…');
      APP_STATE.recipe_filename = result.saved;
      setRecipes(result.recipes);
      showToast('已保存流程：' + result.saved);
    } catch (err) {
      showToast('保存失败：' + err.message);
    } finally {
      saveButton.disabled = openButton.disabled = false;
      if (document.activeElement === document.body) saveButton.focus();
    }
  };
  return setRecipes;
}
