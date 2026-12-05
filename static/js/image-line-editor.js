/* Channel edges belong to the INPUT grid, even when previewing a cropped result. */
window.ImageLineEditor = function (box, msg, bar, node, guide, commit) {
  const p = node.params_values, clip = node.block_id === 'eels_image_clip';
  const axis = guide.axis, grid = guide.grid, dim = grid.find(g => g.axis === axis);
  const n = dim.size, vertical = grid.length === 2 && grid[0].axis === axis;
  const k = Number(p.n_regions), svg = (tag, attrs) => {
    const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [key,v] of Object.entries(attrs)) el.setAttribute(key,v);
    return el;
  };
  const button = (label, action) => {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'btn'; b.textContent = label;
    b.onclick = action; bar.append(b);
  };
  const send = lines => commit(clip ? {ranges:{...p.ranges,[axis]:lines}} : {cuts:lines});
  const cuts = clip ? [...(p.ranges?.[axis] || [0,n])] : p.cuts?.length ? [...p.cuts] : Array.from({length:k-1},(_,i)=>Math.floor((i+1)*n/k));
  button(clip ? '还原此轴' : '重置边界', () => {
    if (clip) { const ranges = {...p.ranges}; delete ranges[axis]; commit({ranges}); }
    else commit({cuts:[]});
  });
  if (cuts.some((v,i)=>!Number.isInteger(v) || v < (clip?0:1) || v > n-(clip?0:1) || (i && v<=cuts[i-1]))) {
    msg.textContent = `${axis} 轴有 ${n} 个通道，当前边界无效。请重置边界、更改分段数或切换维度。`; return;
  }
  const w=500,h=240, fixed=Object.entries(guide.fixed).map(([a,i])=>`${a}=${i}`).join(', ');
  const coord=(g,i) => Number((g.values?.[i] ?? g.offset+i*g.scale).toPrecision(6));
  const description = grid.map((g,i)=>`${grid.length===1 || i===1?'横':'纵'}轴 ${g.axis}: ${coord(g,0)}…${coord(g,g.size-1)} ${g.unit}`).join('；');
  const canvas=svg('svg',{viewBox:`-10 -8 ${w+20} ${h+16}`,'aria-label':'输入网格手动直线编辑器'});
  const back = svg('g',{}), overlay = svg('g',{}); canvas.append(back,overlay); box.append(canvas);
  if (guide.image) back.append(svg('image',{href:guide.image,width:w,height:h,preserveAspectRatio:'none'}));
  else {
    let [lo,hi] = PlotViewport.extent(guide.profile);
    if (lo===hi) {lo-=1;hi+=1;}
    let move=true,d='';
    guide.profile.forEach((v,i)=>{if (!Number.isFinite(v)) {move=true;return;}
      d+=`${move?'M':'L'}${(i+.5)*w/n},${h*(hi-v)/(hi-lo)}l0,0 `;move=false;});
    back.append(svg('rect',{width:w,height:h,fill:'#fafafa',stroke:'#555'}),svg('path',{d,fill:'none',stroke:'#475569','stroke-linecap':'round'}));
  }
  let active=null, initial;
  function draw() {
    const spans = clip ? [cuts] : [0,...cuts].map((a,i)=>[a,[...cuts,n][i]]);
    msg.textContent=`输入 ${guide.title}${fixed?' ('+fixed+')':''}；${description}；${axis} 通道 ${spans.map(([a,b])=>`[${a}, ${b})`).join('、')}`;
    overlay.replaceChildren();
    cuts.forEach((v,i)=>{
      const pos = v/n*(vertical?h:w), d = vertical ? `M0,${pos}H${w}` : `M${pos},0V${h}`;
      overlay.append(svg('path',{d,stroke:'#21d4dd','stroke-width':2,'vector-effect':'non-scaling-stroke'}));
      const hit=svg('path',{d,stroke:'transparent','stroke-width':14,'data-line':i,tabindex:0,role:'slider',
        'aria-label':`${axis} 边界 ${i+1}`,'aria-valuenow':v,'vector-effect':'non-scaling-stroke'});
      hit.style.cursor=vertical?'ns-resize':'ew-resize';overlay.append(hit);
    });
  }
  function set(i,v) {
    const lo=i?cuts[i-1]+1:clip?0:1, hi=i+1<cuts.length?cuts[i+1]-1:clip?n:n-1;
    cuts[i]=Math.max(lo,Math.min(hi,v)); draw();
  }
  canvas.onpointerdown=e=>{
    if(e.button || active!==null || e.target.dataset.line===undefined)return;
    active=Number(e.target.dataset.line);initial=cuts[active];canvas.setPointerCapture(e.pointerId);e.preventDefault();
  };
  function move(e) {
    const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform(canvas.getScreenCTM().inverse());
    set(active,Math.round(n*(vertical?pt.y/h:pt.x/w)));
  }
  canvas.onpointermove=e=>{if(active!==null)move(e);};
  canvas.onpointerup=e=>{if(active===null)return;move(e);const changed=cuts[active]!==initial;active=null;if(changed)send(cuts);};
  canvas.onpointercancel=()=>{if(active!==null){cuts[active]=initial;active=null;draw();}};
  canvas.onkeydown=e=>{
    if(e.target.dataset.line===undefined || !['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return;
    e.preventDefault();const i=Number(e.target.dataset.line);set(i,cuts[i]+(['ArrowRight','ArrowDown'].includes(e.key)?1:-1));send(cuts);
  };
  draw();
};
