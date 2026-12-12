"""Deterministic, local source templates. Prompt text is data, never Python syntax."""
from hashlib import sha256


def generate_scratch_block_template(prompt: str, packet_summary=None) -> str:
    """The optional summary is accepted for caller compatibility; it is not transmitted."""
    slug = "tmp_" + sha256(prompt.encode("utf-8")).hexdigest()[:20]
    # The prompt is free text: emit it as Python literals so quotes, newlines or backslashes stay data.
    doc, summary, fig_title = repr("临时块：" + prompt), repr(prompt), repr(prompt[:28])
    p_low = prompt.lower()
    if any(k in p_low for k in ("比值", "白线", "l3", "l2", "ratio", "价态")):
        return f'''{doc}
import numpy as np
from workbench.block_spec import BlockDefinition, ParamSpec
from workbench.plotting import make_image_figure, make_spectra_figure
from workbench.kernels.smith_spectra import window_ratio

def compute(pkt, params, ctx):
    e_vals = pkt.axis_values("E")
    span = float(e_vals[-1] - e_vals[0])
    w1_c = float(e_vals[0] + float(params["win1_pct"]) / 100.0 * span)
    w2_c = float(e_vals[0] + float(params["win2_pct"]) / 100.0 * span)
    hw = float(params["half_width"])
    m1 = (e_vals >= w1_c - hw) & (e_vals <= w1_c + hw)
    m2 = (e_vals >= w2_c - hw) & (e_vals <= w2_c + hw)
    ratio = window_ratio(pkt.data, pkt.axes.index("E"), m1, m2)
    meta = dict(pkt.meta, ratio_windows=[(w1_c - hw, w1_c + hw), (w2_c - hw, w2_c + hw)], ratio_val=ratio)
    return pkt.copy_with(meta=meta, provenance=pkt.provenance + ["{slug}_ratio"])

def render(pkt, params, ctx):
    e_vals = pkt.axis_values("E")
    wins = pkt.meta.get("ratio_windows", [])
    ratio = pkt.meta.get("ratio_val")
    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    mean_s = np.nanmean(pkt.data, axis=sp) if sp else pkt.data
    figs = [
        make_spectra_figure(
            e_vals, {{"代表谱": mean_s}},
            slot_id="{slug}_windows",
            title="双能量窗比值提取位置指示",
            export_name="EELS_选窗",
            e_label=pkt.axis_label("E"),
            shaded_windows=[(wins[0][0], wins[0][1], "#2563EB"), (wins[1][0], wins[1][1], "#DC2626")] if len(wins)==2 else None,
        )
    ]
    if ratio.ndim == 2:
        y, x = [a for a in pkt.axes if a != "E"]
        figs.append(make_image_figure(ratio, slot_id="{slug}_map", title="双峰积分强度比值分布 (I1/I2)",
                                      x_vals=pkt.axis_values(x), y_vals=pkt.axis_values(y),
                                      x_label=pkt.axis_label(x), y_label=pkt.axis_label(y),
                                      export_name="比值图", cmap=str(params["cmap"])))
    if not np.isfinite(ratio).any():
        return figs, {{}}, "needs_review", "两个选窗没有共同有效谱或分母为零"
    med_r = float(np.nanmedian(ratio))
    return figs, {{"中位强度比 I1/I2": round(med_r, 4)}}, "ok", ""

BLOCK_SPEC = BlockDefinition(
    block_id="{slug}",
    title="双特征能窗比值 (临时块)",
    category="spectral",
    summary={summary},
    requires_all_axes=["E"],
    produces_desc="计算两特征能量窗积分比值并保留原数据包",
    params=[
        ParamSpec("win1_pct", "窗口 1 中心 (%)", kind="slider", tier="heavy", default=55.0, min_val=5.0, max_val=95.0, step=1.0),
        ParamSpec("win2_pct", "窗口 2 中心 (%)", kind="slider", tier="heavy", default=68.0, min_val=5.0, max_val=95.0, step=1.0),
        ParamSpec("half_width", "积分半宽", kind="slider", tier="heavy", default=3.0, min_val=0.5, max_val=25.0, step=0.5),
        ParamSpec("cmap", "比值图色卡 (实时)", kind="select", tier="light", default="viridis", options=[{{"value":"viridis","label":"Viridis"}},{{"value":"RdBu_r","label":"RdBu_r"}}]),
    ],
    compute_fn=compute,
    render_fn=render,
)
'''

    # Default example: Gaussian spectral smoothing or derivative
    return f'''{doc}
import numpy as np
from workbench.kernels.smith_spectra import filter_spectra
from workbench.block_spec import BlockDefinition, ParamSpec
from workbench.plotting import make_spectra_figure

def compute(pkt, params, ctx):
    sigma = float(params["sigma_ch"])
    deriv_order = int(params["deriv_order"])
    axis = pkt.axes.index("E")
    smoothed = filter_spectra(pkt.data, axis, sigma, deriv_order)
    background = None if pkt.background is None else filter_spectra(pkt.background, axis, sigma, deriv_order)
    new_series = {{
        f"{{k}} (σ={{sigma:g}})": filter_spectra(v, 0, sigma, deriv_order)
        for k, v in pkt.series.items()
    }}
    return pkt.copy_with(data=smoothed, background=background, series=new_series, provenance=pkt.provenance + ["{slug}_filter"])

def render(pkt, params, ctx):
    e_vals = pkt.axis_values("E")
    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    curves = pkt.series if pkt.series else {{"滤波/导数处理谱": np.nanmean(pkt.data, axis=sp) if sp else pkt.data}}
    fig = make_spectra_figure(
        e_vals, curves,
        slot_id="{slug}_spec",
        title={fig_title},
        export_name="EELS",
        e_label=pkt.axis_label("E"),
        normalize=bool(params["normalize"]),
    )
    return [fig], {{"高斯核 σ (ch)": float(params["sigma_ch"]), "导数阶数": int(params["deriv_order"])}}, "ok", ""

BLOCK_SPEC = BlockDefinition(
    block_id="{slug}",
    title="定制谱滤波与导数精细结构 (临时块)",
    category="spectral",
    summary={summary},
    requires_all_axes=["E"],
    produces_desc="沿能量轴执行可控高斯平滑或一阶/二阶导数增强 ELNES 精细结构",
    params=[
        ParamSpec("sigma_ch", "高斯平滑宽度 σ (通道)", kind="slider", tier="heavy", default=2.0, min_val=0.5, max_val=15.0, step=0.5),
        ParamSpec("deriv_order", "微分阶数 (0=平滑, 1=一阶, 2=二阶)", kind="slider", tier="heavy", default=0, min_val=0, max_val=2, step=1),
        ParamSpec("normalize", "归一化显示 (实时)", kind="checkbox", tier="light", default=False),
    ],
    compute_fn=compute,
    render_fn=render,
)
'''
