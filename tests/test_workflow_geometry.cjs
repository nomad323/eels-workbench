// Pure UI geometry tests: no scientific data or workflow mutation.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { overlaps, placeNear, nearestPorts, connector, endpoints } = require('../static/js/workflow-layout.js');

test('free midpoint is retained exactly', () => {
  const obstacles = [{ x: 150, y: 0, width: 170, height: 60 }, { x: 150, y: 300, width: 170, height: 60 }];
  assert.deepEqual(placeNear({ x: 150, y: 150 }, { width: 170, height: 60 }, obstacles),
    { x: 150, y: 150, width: 170, height: 60 });
});

test('crowded placements are deterministic, positive and nonoverlapping including downstream footprints', () => {
  const occupied = Array.from({ length: 40 }, (_, i) => ({ x: (i % 8) * 198, y: Math.floor(i / 8) * 78, width: 170, height: 60 }));
  for (let i = 0; i < 12; i++) {
    const target = { x: 400 + i * 25, y: 100 + i * 10 }, size = { width: i % 2 ? 368 : 170, height: 64 };
    const placed = placeNear(target, size, occupied);
    assert.deepEqual(placed, placeNear(target, size, occupied));
    assert.ok(placed.x >= 0 && placed.y >= 0);
    assert.ok(occupied.every(r => !overlaps(placed, r, 14)));
    occupied.push(placed);
  }
});

test('endpoints share a column to the right of every producer and never overlap each other', () => {
  const producers = [{x:0,y:150,width:170,height:60}, {x:600,y:0,width:170,height:60}, {x:1100,y:400,width:170,height:90}];
  const sizes = [{width:170,height:60}, {width:170,height:90}, {width:170,height:70}];
  const placed = endpoints(producers, sizes);
  assert.deepEqual(placed, endpoints(producers, sizes));
  for (let i=0; i<placed.length; i++) {
    assert.equal(placed[i].x, 1370);
    assert.ok(producers.every(box => placed[i].x > box.x + box.width));
    assert.ok(placed[i].y >= 0);
    assert.ok(placed.slice(0,i).every(box => !overlaps(box, placed[i], 14)));
    if (i) assert.ok(placed[i].y > placed[i-1].y);
  }
});

test('connectors use nearest outward-facing ports on all four sides', () => {
  const from = { x: 200, y: 200, width: 170, height: 60 };
  for (const [x, y, source, destination] of [
    [450, 200, 'right', 'left'], [0, 200, 'left', 'right'],
    [200, 0, 'top', 'bottom'], [200, 400, 'bottom', 'top'],
  ]) {
    const to = { x, y, width: 170, height: 60 };
    const { a, b } = nearestPorts(from, to);
    assert.equal(a.side, source); assert.equal(b.side, destination);
    assert.match(connector(from, to, true).d, /^M .* C /);
  }
});
