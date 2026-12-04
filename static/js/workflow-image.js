/* Standalone SVG/PNG of the rendered workflow, including offscreen branches. */
const WorkflowImage = (() => {
  const ns = 'http://www.w3.org/2000/svg';
  function svgElement(tag, attrs = {}, text) {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function snapshot(tree) {
    const cards = tree?.querySelectorAll('.workflow-node-card');
    if (!cards?.length) throw new Error('当前积木树为空。');
    const base = tree.getBoundingClientRect();
    const box = rect => ({x: rect.left - base.left, y: rect.top - base.top, width: rect.width, height: rect.height});
    const svg = svgElement('svg');
    svg.append(svgElement('title', {}, 'STEM-EELS 流程图'));
    const background = svgElement('rect', {fill: getComputedStyle(tree.parentElement).backgroundColor});
    svg.append(background);
    let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
    function include({x, y, width, height}) {
      left = Math.min(left, x); top = Math.min(top, y);
      right = Math.max(right, x + width); bottom = Math.max(bottom, y + height);
    }
    for (const edge of tree.querySelectorAll('.edge-line, .connection-port')) {
      const style = getComputedStyle(edge);
      const geometry = edge.localName === 'path' ? ['d'] : ['cx', 'cy', 'r'];
      svg.append(svgElement(edge.localName, {
        ...Object.fromEntries(geometry.map(key => [key, edge.getAttribute(key)])),
        fill: style.fill, stroke: style.stroke, 'stroke-width': style.strokeWidth,
        'stroke-dasharray': style.strokeDasharray === 'none' ? 'none' : style.strokeDasharray.replace(/px/g, ''),
        opacity: style.opacity,
      }));
      include(edge.getBBox());
    }

    function drawLabel(group, label) {
      const style = getComputedStyle(label);
      const text = label.firstChild; // Workflow labels are plain text.
      if (!text?.length) return;
      const range = document.createRange();
      range.selectNodeContents(label);
      const drawLine = (value, rect) => {
        const {x, y, width, height} = box(rect);
        group.append(svgElement('text', {
          x: x + width / 2, y: y + height / 2, 'text-anchor': 'middle', 'dominant-baseline': 'central',
          fill: style.color, 'font-family': style.fontFamily, 'font-size': style.fontSize, 'font-weight': style.fontWeight,
        }, value.trim()));
      };
      if (range.getClientRects().length <= 1) {
        drawLine(text.data, range.getBoundingClientRect());
        return;
      }
      // Reuse the browser's line breaks for long titles instead of overflowing a card.
      let start = 0, end = 0, lineY;
      const threshold = parseFloat(style.fontSize) / 2;
      for (const char of text.data) {
        range.setStart(text, end);
        range.setEnd(text, end + char.length);
        const y = range.getBoundingClientRect().top;
        if (lineY === undefined) lineY = y;
        else if (y - lineY > threshold) {
          range.setStart(text, start);
          range.setEnd(text, end);
          drawLine(text.data.slice(start, end), range.getBoundingClientRect());
          start = end;
          lineY = y;
        }
        end += char.length;
      }
      range.setStart(text, start);
      range.setEnd(text, end);
      drawLine(text.data.slice(start, end), range.getBoundingClientRect());
    }

    for (const card of cards) {
      const rect = box(card.getBoundingClientRect()), {x, y, height} = rect;
      include(rect);
      const style = getComputedStyle(card);
      const group = svgElement('g', {opacity: style.opacity});
      group.append(svgElement('rect', {
        ...rect, rx: parseFloat(style.borderRadius), fill: style.backgroundColor,
        stroke: style.borderTopColor, 'stroke-dasharray': style.borderTopStyle === 'dashed' ? '4 3' : 'none',
      }));
      group.append(svgElement('line', {
        x1: x + 1.5, x2: x + 1.5, y1: y + 6, y2: y + height - 6,
        stroke: style.borderLeftColor, 'stroke-width': style.borderLeftWidth, 'stroke-linecap': 'round',
      }));
      for (const label of card.querySelectorAll('strong, .workflow-node-detail, .input-port')) {
        if (label.classList.contains('input-port')) {
          const chip = getComputedStyle(label);
          group.append(svgElement('rect', {...box(label.getBoundingClientRect()), rx: 4,
            fill: chip.backgroundColor, stroke: chip.borderTopColor}));
        }
        drawLabel(group, label);
      }
      svg.append(group);
    }
    const padding = 20;
    const width = Math.ceil(right - left) + 2 * padding, height = Math.ceil(bottom - top) + 2 * padding;
    svg.setAttribute('viewBox', `${left - padding} ${top - padding} ${width} ${height}`);
    for (const [key, value] of Object.entries({x: left - padding, y: top - padding, width, height})) {
      background.setAttribute(key, value);
    }
    return {svg, width, height};
  }

  async function create(tree, format) {
    const {svg, width, height} = snapshot(tree);
    // Cap raster size to avoid excessive canvas allocations. SVG stays full size.
    const scale = format === 'svg' ? 1 : Math.min(2, 8192 / Math.max(width, height), Math.sqrt(16_000_000 / (width * height)));
    const w = Math.max(1, Math.floor(width * scale)), h = Math.max(1, Math.floor(height * scale));
    svg.setAttribute('width', w);
    svg.setAttribute('height', h);
    const vector = new Blob([new XMLSerializer().serializeToString(svg)], {type: 'image/svg+xml'});
    if (format === 'svg') return vector;
    const url = URL.createObjectURL(vector);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      const canvas = document.createElement('canvas');
      canvas.width = w; canvas.height = h;
      const context = canvas.getContext('2d');
      if (!context) throw new Error('浏览器无法生成 PNG，请改用 SVG。');
      context.drawImage(image, 0, 0, w, h);
      return await new Promise((resolve, reject) => canvas.toBlob(blob => {
        if (blob) resolve(blob);
        else reject(new Error('浏览器无法生成 PNG，请改用 SVG。'));
      }, 'image/png'));
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  return {create};
})();
