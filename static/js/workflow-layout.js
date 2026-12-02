/* Pure presentation geometry: never changes workflow dependencies or scientific data. */
(function (root) {
  const gap = 14;
  const overlaps = (a, b, padding = 0) => a.x < b.x + b.width + padding && a.x + a.width + padding > b.x &&
    a.y < b.y + b.height + padding && a.y + a.height + padding > b.y;

  function placeNear(target, size, occupied) {
    // The nearest free position lies at the target or an expanded obstacle edge.
    // Include the right/bottom exterior, so crowded graphs always have a solution.
    const xs = new Set([Math.max(0, target.x)]), ys = new Set([Math.max(0, target.y)]);
    for (const box of occupied) {
      xs.add(Math.max(0, box.x - size.width - gap)); xs.add(box.x + box.width + gap);
      ys.add(Math.max(0, box.y - size.height - gap)); ys.add(box.y + box.height + gap);
    }
    const candidates = [];
    for (const x of xs) for (const y of ys) candidates.push({ x, y, ...size });
    const distance = box => (box.x - target.x) ** 2 + (box.y - target.y) ** 2;
    candidates.sort((a, b) => distance(a) - distance(b) || a.y - b.y || a.x - b.x);
    return candidates.find(box => occupied.every(other => !overlaps(box, other, gap)));
  }

  function ports(box) {
    const { x, y, width: w, height: h } = box;
    return [
      { x: x + w, y: y + h / 2, dx: 1, dy: 0, side: 'right' },
      { x, y: y + h / 2, dx: -1, dy: 0, side: 'left' },
      { x: x + w / 2, y, dx: 0, dy: -1, side: 'top' },
      { x: x + w / 2, y: y + h, dx: 0, dy: 1, side: 'bottom' },
    ];
  }

  function nearestPorts(from, to) {
    const choices = [];
    for (const a of ports(from)) for (const b of ports(to)) {
      const dx = b.x - a.x, dy = b.y - a.y;
      // A connector must leave both cards outward, not run through their interior.
      if (dx * a.dx + dy * a.dy >= 0 && -dx * b.dx - dy * b.dy >= 0)
        choices.push({ a, b, distance: dx * dx + dy * dy });
    }
    choices.sort((a, b) => a.distance - b.distance);
    return choices[0];
  }

  function connector(from, to, floating) {
    const { a, b } = floating ? nearestPorts(from, to) : { a: ports(from)[0], b: ports(to)[1] };
    const bend = Math.min(65, Math.hypot(b.x - a.x, b.y - a.y) / 3);
    return { a, b, d: `M ${a.x} ${a.y} C ${a.x + a.dx * bend} ${a.y + a.dy * bend}, ${b.x + b.dx * bend} ${b.y + b.dy * bend}, ${b.x} ${b.y}` };
  }

  function endpoints(producers, sizes) {
    const right = Math.max(0, ...producers.map(box => box.x + box.width)) + 100;
    const bottom = Math.max(0, ...producers.map(box => box.y + box.height));
    const top = Math.min(0, ...producers.map(box => box.y));
    const total = sizes.reduce((sum, box) => sum + box.height, 0) + Math.max(0, sizes.length - 1) * 28;
    let y = Math.max(0, (top + bottom - total) / 2);
    return sizes.map(({ width, height }) => { const box = { x: right, y, width, height }; y += height + 28; return box; });
  }

  const api = { overlaps, placeNear, ports, nearestPorts, connector, endpoints };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.WorkflowLayout = api;
})(globalThis);
