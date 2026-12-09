"""Write selected numeric payloads directly to their final ZIP member at the producing step."""
import io
import json
import zipfile

from . import linked_output
from .block_spec import BLOCK_REGISTRY
from .engine import GraphNode
from .plotting import RenderedFigure
from .figure_data_export import DATA_FORMATS, figure_context, write_figure_data
from .exporter import build_accumulated_pptx, build_interactive_html_report
from .workflow_export import _safe_name, _terminal_selection, _format_runs


def deliver(engine, datasets, destination, priority):
    with engine._lock:
        terminals = [n for n in engine.nodes.values() if n.block_id == 'export_sink']
        if engine.active_dataset is None:
            raise ValueError('请先应用导入')
        implicit_selection = None
        if not terminals:
            # A one-run destination for checked outputs on an open-ended canvas.
            # Never insert a collector into the user's graph or exported recipe.
            terminals = [GraphNode('play', 'export_sink', params=BLOCK_REGISTRY['export_sink'].default_params())]
            implicit_selection = _terminal_selection(engine, terminals[0])

        def selection_for(graph, terminal):
            # Open-ended Play exports what was checked at its start, not a new
            # block's first-preview default which only appears during this run.
            return implicit_selection if implicit_selection is not None else _terminal_selection(graph, terminal)

        active = engine.active_dataset
        batch = any(n.params['scope'] == 'batch' for n in terminals)
        if batch and not any(not n.parent_id and not n.params.get('dataset_key') for n in engine.nodes.values()):
            raise ValueError('所有起点均为固定来源，无法批量重放')
        items = {active.group_key: active}
        if batch:
            for item in datasets:
                if item.modality == active.modality:
                    items.setdefault(item.group_key, item)
        buf = io.BytesIO() if destination is None else destination
        reports = {t.node_id: [] for t in terminals}
        folders = {t.node_id: f"{_safe_name(t.params['report_name'])}_{_safe_name(t.node_id)}" for t in terminals}
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as archive:
            for item in items.values():
                graph = engine
                if item is not active:
                    graph = type(engine)(engine.workspace_dir, manual_execution=True)
                    graph.datasets = dict(engine.datasets)
                    graph.source_barriers = dict(engine.source_barriers)
                    graph.active_dataset = item
                    graph.load_recipe_dict(engine.export_recipe_dict())
                ends = [t for t in terminals if item is active or t.params['scope'] == 'batch']
                roots = {i: graph._dataset_for(n,item).to_summary() for i,n in graph.nodes.items()
                         if not n.parent_id and not graph._execution_blocker(n)}
                # Checkpoint ancestors have no live packet but still belong in provenance.
                for i in graph._sealed():
                    n = graph.nodes[i]
                    if not n.parent_id:
                        roots[i] = graph._dataset_for(n,item).to_summary()
                runs = {t.node_id: dict(sample_id=item.group_key, modality=item.modality, slides_map={}, warnings=[],
                                        root_datasets=roots) for t in ends}
                present = {t.node_id: set() for t in ends}
                warnings = []

                def capture(nid):
                    n, result = graph.nodes[nid], graph.cached_results[nid]
                    pkt = result.packet
                    if not n.parent_id and nid == next(iter(roots), None):
                        for r in runs.values():
                            r['sample_id'] = pkt.sample_id
                    if result.status_reason:
                        warnings.append(f'[{graph._title(n)} · {nid}] {result.status_reason}')
                    linked = linked_output.slots(n.block_id, pkt)
                    static = {f.slot_id: f for f in result.figures}
                    for t in ends:
                        run = runs[t.node_id]
                        selection = selection_for(graph, t)
                        for slot in (*static, *linked):
                            key = f'{nid}::{slot}'
                            if key not in selection:
                                continue
                            formats = selection[key]
                            fig = static.get(slot) or linked_output.make_export(n.block_id,pkt,n.params,slot,formats,raw=result.raw_input)
                            page = n.checked_figures.get(slot, 1)
                            stem = f"{folders[t.node_id]}/{_safe_name(run['sample_id'])}/p{page}_{_safe_name(nid)}_{_safe_name(slot)}"
                            if 'png' in formats:
                                archive.writestr(stem+'.png', fig.png_bytes, compress_type=zipfile.ZIP_STORED)
                            if 'svg' in formats:
                                archive.writestr(stem+'.svg', fig.svg_bytes)
                            if DATA_FORMATS & formats:
                                write_figure_data(archive, stem, fig, formats, figure_context(graph,nid,result,dataset=item,root_datasets=roots))
                            # Never retain fig.data_arrays or packets for PPT/report assembly.
                            if formats & {'pptx','html'}:
                                picture = RenderedFigure(slot, fig.title, png_bytes=fig.png_bytes, interactive_trace=fig.interactive_trace)
                                run['slides_map'].setdefault(page, []).append(dict(figure=picture, export_formats=formats, metrics=result.metrics))
                            present[t.node_id].add(key)
                try:
                    if graph is not engine:
                        graph.progress_listener = lambda event: setattr(engine, 'progress', event)
                    update = graph.execute_all(visit=capture, priority=priority)
                finally:
                    engine.progress = None
                warnings += [f'[{i}] {v}' for i,v in update['skipped'].items()]
                for t in ends:
                    run = runs[t.node_id]
                    run['slides_map'] = dict(sorted(run['slides_map'].items()))
                    run['warnings'] = warnings.copy()
                    missing = selection_for(graph,t).keys() - present[t.node_id]
                    if missing:
                        run['warnings'].append('已封存、缺失或暂停的图件: ' + ', '.join(sorted(missing)))
                    run['present'] = sorted(present[t.node_id])
                    reports[t.node_id].append(run)
            manifest = []
            for t in terminals:
                name, folder = t.params['report_name'], folders[t.node_id]
                selection, runs = selection_for(engine,t), reports[t.node_id]
                if not any(r['present'] for r in runs):
                    raise ValueError(f'终点 {name} 没有可用图件；请在图旁勾选图片、数据或 PPT，或检查存档与失效引用')
                formats = set().union(*selection.values())
                if 'pptx' in formats:
                    archive.writestr(folder+'/slides.pptx', build_accumulated_pptx(_format_runs(runs,'pptx'),name), compress_type=zipfile.ZIP_STORED)
                if 'html' in formats:
                    archive.writestr(folder+'/report.html', build_interactive_html_report(_format_runs(runs,'html'),engine.export_recipe_dict(name=name)))
                manifest.append(dict(node_id=t.node_id if implicit_selection is None else None,
                    folder=folder,formats=sorted(formats),figure_keys=sorted(selection),
                    figure_formats={k:sorted(v) for k,v in selection.items()},samples=[{k:v for k,v in r.items() if k != 'slides_map'} for r in runs],
                    warnings=['范围为同模态批量，但只找到当前样品；批量只包含本次会话已应用导入的同模态数据，目录队列中未应用的编号不会自动纳入']
                             if t.params['scope'] == 'batch' and len(runs) == 1 else []))
            archive.writestr('outputs.json', json.dumps(manifest,ensure_ascii=False,indent=2))
            archive.writestr('pipeline.workflow.json',json.dumps(engine.export_recipe_dict(),ensure_ascii=False,indent=2))
        return buf.getvalue() if destination is None else None
