"""Session execution frontier. Only graph/slot metadata survives consuming a result."""
from __future__ import annotations

from time import monotonic_ns


class ForwardExecution:
    def _upload_barrier(self, node, item):
        if node.parent_id or item is None:
            return 0
        return max(node.upload_after, 0 if node.has_executed else self.source_barriers.get(item.eels_path, 0))

    def _sealed(self):
        """All nodes on input paths to active checkpoints (including each checkpoint)."""
        sealed = set()
        stack = [n.node_id for n in self.nodes.values() if n.pinned]
        while stack:
            nid = stack.pop()
            if nid not in sealed:
                sealed.add(nid)
                stack.extend(self._dependencies(self.nodes[nid]))
        return sealed

    def _require_editable(self, ids):
        if self._sealed().intersection(ids):
            raise ValueError('此路径受存档点保护；请先解除存档')

    def set_checkpoint(self, nid, enabled):
        with self._transaction():
            n = self.nodes[nid]
            if n.block_id == 'export_sink':
                raise ValueError('终点不能作为存档点')
            if enabled and not n.checkpoint:
                if nid not in self.cached_packets or nid in self.dirty_nodes or self.cached_packets[nid].meta.get('unavailable'):
                    raise ValueError('请先执行此块，只有有效输出可以存档')
                n.pinned = True
            elif not enabled:
                n.pinned = False
            n.checkpoint = enabled
            # The transaction applies edge consumption after the pin changes.

    def _drop_output(self, nid):
        self.cached_packets.pop(nid, None)
        self.cached_results.pop(nid, None)
        self._claim_checks.pop(nid, None)

    def _outgoing(self):
        outgoing = {nid: [] for nid in self.nodes}
        for child in self.nodes.values():
            for dep in self._dependencies(child):
                outgoing[dep].append(child)
        return outgoing

    def _release_output(self, nid):
        self._drop_output(nid)
        self.nodes[nid].released = True
        if self.export_node == nid:
            self.export_node = None

    def _can_release_leaf(self, nid, children, sealed):
        return (self.manual_execution and nid not in sealed and nid in self.cached_results
                and self.nodes[nid].block_id != 'export_sink'
                and all(child.block_id == 'export_sink' for child in children))

    def release_leaf(self, nid):
        with self._lock:
            if not self._can_release_leaf(nid, self._outgoing()[nid], self._sealed()):
                raise ValueError('只能释放未封存、仍有结果且没有处理后继的末端块')
            self._release_output(nid)
            self._graph_revision += 1

    def _release_consumed(self, *, delivered=None):
        sealed = self._sealed()
        outgoing = {nid: [] for nid in self.nodes}
        for nid, n in self.nodes.items():
            deps = self._dependencies(n)
            n.consumed.intersection_update(deps)
            if nid in sealed:
                n.consumed.update(deps)
            for dep in deps:
                outgoing[dep].append(n)
        if delivered is not None and self.nodes[delivered].block_id != 'export_sink':
            # A Play leaf has no preview lifetime. After capture, its virtual
            # collectors need only receipts, never the field itself.
            collectors = outgoing[delivered]
            if all(child.block_id == 'export_sink' for child in collectors):
                for child in collectors:
                    child.consumed.add(delivered)
                if not self.nodes[delivered].pinned:
                    self._release_output(delivered)
        for nid, children in outgoing.items():
            n = self.nodes[nid]
            # An unsealed import is a reusable source, not an intermediate. A leaf
            # with no readers has no consumption event in a manual session.
            if n.pinned or (nid not in sealed and (not n.parent_id or nid == self.export_node)):
                continue
            if children and all(nid in child.consumed for child in children):
                if nid in self.cached_results:
                    self._release_output(nid)
                if n.released and not n.parent_id and nid in sealed and not n.upload_after:
                    n.upload_after = monotonic_ns()
                    item = self._dataset_for(n, self.active_dataset)
                    self.source_barriers[item.eels_path] = n.upload_after

    def _progress(self, current):
        # Replace, never mutate. HTTP readers need not take the long-running compute lock.
        self.progress = {'current': current, 'nodes': [dict(node_id=i, block_id=n.block_id,
            parent_id=n.parent_id, input_ids=self._dependencies(n), title=self._title(n), checkpoint=n.checkpoint,
            released=n.released, consumed=sorted(n.consumed)) for i,n in self.nodes.items()]}

        if getattr(self, 'progress_listener', None):
            self.progress_listener(self.progress)

    def _forward_run(self, target=None, visit=None, priority=()):
        """No run-wide rollback snapshot: it would keep every old mmap alive. Commit one step at a time."""
        with self._lock:
            if not self.nodes or self.active_dataset is None:
                raise ValueError('请先应用导入数据')
            whole = target is None
            sealed = self._sealed()
            if not whole:
                if self.nodes[target].pinned:
                    # Explicitly start a new step at this stored output. Do NOT open any upstream edge.
                    self.export_node = target
                    self._release_consumed()
                    self._graph_revision += 1
                    return {'recomputed_nodes': [], 'skipped': {}, 'resumed_checkpoint': target}
                self._require_editable([target])
                reason = self._button_blockers(self._topological_order())[target]
                if reason:
                    raise ValueError(reason)
            scope = set(self.nodes) - sealed if whole else {target}
            # Each input path stops independently at its nearest clean resident packet.
            if not whole and self.nodes[target].block_id != 'export_sink':
                frontier = [target]
                while frontier:
                    for dep in self._dependencies(self.nodes[frontier.pop()]):
                        if dep not in sealed and dep not in scope and (dep not in self.cached_packets or dep in self.dirty_nodes):
                            scope.add(dep)
                            frontier.append(dep)
            if whole and visit:
                # A checkpoint is a new source; export it, never regenerate its ancestors.
                for nid in self._topological_order():
                    if self.nodes[nid].pinned:
                        self.export_node = nid
                        self._progress(nid)
                        try:
                            visit(nid)
                        finally:
                            self.progress = None
            pure_replay = not whole and self.nodes[target].released and target not in self.dirty_nodes
            for nid in scope:
                if whole or self.nodes[nid].block_id != 'export_sink':
                    self.nodes[nid].consumed.clear()
                self.nodes[nid].released = False
                self._drop_output(nid)
                self.dirty_nodes.add(nid)
            if not whole:
                # Replay reconstructs a missing result, not a new version of it.
                # Reopen the target's output edges without invalidating resident
                # descendants on the other side. Changed inputs still invalidate
                # descendants, but keep a manual leaf's last preview (never a clean input).
                outgoing = self._outgoing()
                for nid in self._descendants_of(target) - sealed:
                    child = self.nodes[nid]
                    if pure_replay and child.block_id != 'export_sink':
                        # A still-valid reader already consumed this version. Its own
                        # downstream may advance directly without going through it again.
                        if nid not in self.cached_packets or nid in self.dirty_nodes:
                            child.consumed.discard(target)
                        continue
                    self.dirty_nodes.add(nid)
                    child.consumed.difference_update(scope)
                    if nid in self.cached_results and not self._can_release_leaf(nid, outgoing[nid], sealed):
                        self._release_output(nid)
            self.export_node = None
            self._release_consumed()  # retire the previous preview only after reopening needed inputs
            done, skipped = [], {}
            self._graph_revision += 1
            try:
                last, urgent = None, set()
                while scope:
                    order = self._branch_order(priority)
                    ready = [nid for nid in order if nid in scope and not scope.intersection(self._dependencies(self.nodes[nid]))]
                    # A newly satisfied multi-input block runs before unrelated ready work.
                    urgent.update(i for i in ready if len(deps := self._dependencies(self.nodes[i])) > 1 and last in deps)
                    nid = next((i for i in ready if i in urgent), ready[0])
                    urgent.discard(nid)
                    node = self.nodes[nid]
                    scope.remove(nid)
                    self.export_node = None
                    node.released = False
                    self._progress(nid)
                    deps = self._dependencies(node)
                    reason = self._execution_blocker(node)
                    if node.block_id == 'export_sink' and whole and any(i in node.consumed or (i in self.cached_packets and i not in skipped) for i in deps):
                        reason = ''
                    before = len(self.node_order)
                    if not reason:
                        try:
                            self._publish_node(node)
                        except (ValueError, FloatingPointError) as exc:
                            reason = str(exc)
                    if reason:
                        self._discard_result(nid)
                        node.execution_error = skipped[nid] = reason
                        last = None
                        continue
                    done.append(nid)
                    last = nid
                    if visit:
                        visit(nid)  # encode data NOW, before consuming inputs or starting another step
                    node.consumed.update(i for i in deps if i not in skipped and i in self.cached_packets)
                    if node.checkpoint and not self.cached_packets[nid].meta.get('unavailable'):
                        node.pinned = True
                    self._release_consumed(delivered=nid if whole else None)
                    if whole:
                        scope.update(self.node_order[before:])
                return {'recomputed_nodes': done, 'skipped': skipped}
            finally:
                self.progress = None

    def _branch_order(self, priority):
        # Stable visual DFS for scripts (UI supplies actual canvas y order, including floating joins).
        children = {i: [] for i in self.nodes}
        roots = []
        for i in self.node_order:
            (children[self.nodes[i].parent_id] if self.nodes[i].parent_id else roots).append(i)
        ordered = []
        def walk(i):
            ordered.append(i)
            for child in children[i]:
                walk(child)
        for i in roots:
            walk(i)
        ranks = {nid: k for k,nid in enumerate(priority) if isinstance(nid, str)}
        # Dynamic area ports inherit their partition's row until the next measured layout.
        return sorted(ordered, key=lambda i: ranks.get(i, ranks.get(self.nodes[i].parent_id, len(ranks))))
