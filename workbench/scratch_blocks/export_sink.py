"""Declarative export terminal; computing/rendering never writes files or starts exports."""
from ..block_spec import BlockDefinition, ParamSpec


def compute(pkt, params, ctx):
    if not isinstance(params.get("formats"), list) or not params["formats"]:
        raise ValueError("请至少选择一种导出格式")
    if set(params["formats"]) - {"pptx", "png", "svg", "html", "mat", "txt", "npy"}:
        raise ValueError("不支持的导出格式")
    if params.get("selection_mode") not in ("legacy", "per_figure"):
        raise ValueError("不支持的图件选择模式")
    if params.get("scope") not in ("current", "batch"):
        raise ValueError("不支持的导出范围")
    return pkt.copy_with()


def render(pkt, params, ctx):
    return [], {"执行": "Play 时导出", "格式": "图旁勾选 / 全局设置" if params["selection_mode"] == "per_figure" else ", ".join(params["formats"]),
                "接收块数": len(ctx.get("input_ids", []))}, "ok", ""


BLOCK_SPEC = BlockDefinition(show_local_eels=False,
    block_id="export_sink", title="终点", category="output",
    summary="通过“＋终点”添加的右侧统一出口，自动收集所有非终点块的图件，不合并或改变科学数组。保留图件勾选/页码、文件名、格式和批量范围；仅 Play 时导出。可用多个终点保留独立交付配置。",
    produces_desc="PPTX / PNG / SVG / HTML / MAT / TXT / NPY（数值附 JSON）；仅 Play 时执行",
    params=[
        ParamSpec("report_name", "文件名", kind="text", tier="light", default="EELS"),
        ParamSpec("selection_mode", "图件选择模式", kind="hidden", tier="light", default="per_figure"),
        ParamSpec("formats", "旧配方格式", kind="hidden", tier="heavy", default=["pptx"], options=[
            {"value": v, "label": v.upper() + (" + JSON" if v in ("mat", "txt", "npy") else "")}
            for v in ("pptx", "png", "svg", "html", "mat", "txt", "npy")]),
        ParamSpec("scope", "范围", kind="select", default="current", options=[
            {"value": "current", "label": "当前样品"}, {"value": "batch", "label": "同模态批量"}]),
        ParamSpec("figure_keys", "图件（空选=全树已勾选）", kind="hidden", tier="light", default=[]),
    ],
    compute_fn=compute, render_fn=render,
)
