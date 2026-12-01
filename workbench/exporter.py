"""Three-in-one Exporter: Deterministic 1-9 Grid Accumulated PPTX + Interactive HTML + Vector SVG/PDF."""
from __future__ import annotations

import html
import io
import json
from typing import Any
import zipfile

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


# Rigid, deterministic row-column split rules for 1..9 figures per slide:
# 1 -> [1], 2 -> [2], 3 -> [3], 4 -> [2, 2], 5 -> [2, 3], 6 -> [3, 3], 7 -> [3, 4], 8 -> [4, 4], 9 -> [3, 3, 3]
GRID_ROW_SPLITS: dict[int, list[int]] = {
    1: [1],
    2: [2],
    3: [3],
    4: [2, 2],
    5: [2, 3],
    6: [3, 3],
    7: [3, 4],
    8: [4, 4],
    9: [3, 3, 3],
}


def compute_grid_boxes(
    count: int,
    *,
    slide_w: float = 13.333,
    slide_h: float = 7.5,
    top_margin: float = 1.05,
    bottom_margin: float = 0.35,
    side_margin: float = 0.45,
    gap: float = 0.22,
) -> list[tuple[float, float, float, float]]:
    """Return deterministic `(left, top, width, height)` in inches for `1 <= count <= 9` panels."""
    n = max(1, min(9, int(count)))
    row_counts = GRID_ROW_SPLITS[n]
    n_rows = len(row_counts)
    avail_w = slide_w - 2 * side_margin
    avail_h = slide_h - top_margin - bottom_margin
    row_h = (avail_h - (n_rows - 1) * gap) / n_rows

    max_cols = max(row_counts)
    col_w = (avail_w - (max_cols - 1) * gap) / max_cols
    # For single figure, cap width cleanly so aspect ratio stays balanced and centered
    if n == 1:
        col_w = min(avail_w * 0.72, 9.2)

    boxes: list[tuple[float, float, float, float]] = []
    for r_idx, c_count in enumerate(row_counts):
        total_row_w = c_count * col_w + (c_count - 1) * gap
        start_x = side_margin + (avail_w - total_row_w) / 2.0
        top_y = top_margin + r_idx * (row_h + gap)
        for c_idx in range(c_count):
            left_x = start_x + c_idx * (col_w + gap)
            boxes.append((left_x, top_y, col_w, row_h))
    return boxes


def build_accumulated_pptx(batch_runs: list[dict[str, Any]], workflow_name: str = "STEM-EELS 自动线") -> bytes:
    """Build a 16:9 widescreen PowerPoint deck accumulating slides identically across 1 or N datasets."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    for run_item in batch_runs:
        sample_id = run_item["sample_id"]
        modality = run_item["modality"]
        warnings = run_item.get("warnings", [])
        slides_map: dict[int, list[dict[str, Any]]] = run_item["slides_map"]

        if not slides_map:
            continue

        total_pages_for_sample = len(slides_map)
        for page_idx, (page_no, entries) in enumerate(slides_map.items(), start=1):
            # Chunk into <=9 per physical slide if >9 checked onto same page
            for chunk_start in range(0, len(entries), 9):
                chunk = entries[chunk_start : chunk_start + 9]
                slide = prs.slides.add_slide(blank_layout)

                # Header bar
                title_box = slide.shapes.add_textbox(Inches(0.45), Inches(0.22), Inches(9.5), Inches(0.45))
                tf = title_box.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.text = f"{sample_id} ({modality})  —  Page {page_no} ({page_idx}/{total_pages_for_sample})"
                p.font.size = Pt(18)
                p.font.bold = True
                p.font.color.rgb = RGBColor(24, 24, 27)

                sub_box = slide.shapes.add_textbox(Inches(0.45), Inches(0.62), Inches(12.4), Inches(0.32))
                stf = sub_box.text_frame
                sp = stf.paragraphs[0]
                warn_badge = f"  |  ⚠ 需复核: {'; '.join(warnings[:2])}" if warnings else "  |  ✓ 全节点质控通过"
                sp.text = f"流水线: {workflow_name}  |  本页图数: {len(chunk)} 张 ({'+'.join(map(str, GRID_ROW_SPLITS[len(chunk)]))} 固定网格){warn_badge}"
                sp.font.size = Pt(10.5)
                sp.font.color.rgb = RGBColor(180, 83, 9) if warnings else RGBColor(82, 82, 91)

                boxes = compute_grid_boxes(len(chunk))
                for item_entry, (bx, by, bw, bh) in zip(chunk, boxes):
                    fig = item_entry["figure"]
                    img_stream = io.BytesIO(fig.png_bytes)
                    # Fit image inside cell box while preserving aspect ratio (no stretching!)
                    pic = slide.shapes.add_picture(img_stream, Inches(bx), Inches(by), width=Inches(bw))
                    if pic.height > Inches(bh - 0.24):
                        scale = float(Inches(bh - 0.24)) / float(pic.height)
                        pic.height = int(pic.height * scale)
                        pic.width = int(pic.width * scale)
                    # Center inside allocated grid box
                    pic.left = int(Inches(bx) + (Inches(bw) - pic.width) / 2)
                    pic.top = int(Inches(by) + (Inches(bh - 0.22) - pic.height) / 2)

                    cap = slide.shapes.add_textbox(Inches(bx), Inches(by + bh - 0.23), Inches(bw), Inches(0.22))
                    ctf = cap.text_frame
                    cp = ctf.paragraphs[0]
                    cp.alignment = PP_ALIGN.CENTER
                    cp.text = f"[{item_entry['block_title']}] {fig.title}"
                    cp.font.size = Pt(8.5)
                    cp.font.color.rgb = RGBColor(63, 63, 70)

    out_buf = io.BytesIO()
    prs.save(out_buf)
    return out_buf.getvalue()


def build_interactive_html_report(batch_runs: list[dict[str, Any]], recipe_dict: dict[str, Any]) -> str:
    """Build a self-contained single-file HTML report with interactive spectrum hover readout & provenance."""
    sections_html = []
    interactive_payload: dict[str, Any] = {}

    for r_idx, run_item in enumerate(batch_runs):
        sample_id = html.escape(run_item["sample_id"])
        modality = html.escape(run_item["modality"])
        warnings = run_item.get("warnings", [])
        warn_html = (
            f'<div class="warn-banner">⚠ 复核提示：{"；".join(html.escape(w) for w in warnings)}</div>'
            if warnings
            else '<div class="ok-banner">✓ 所有积木契约与置信度检查通过</div>'
        )

        cards_html = []
        for page_no, entries in run_item["slides_map"].items():
            for e_idx, entry in enumerate(entries):
                fig = entry["figure"]
                dom_id = f"fig_{r_idx}_{page_no}_{e_idx}"
                if fig.interactive_trace and fig.interactive_trace.get("kind") == "spectrum_1d":
                    interactive_payload[dom_id] = fig.interactive_trace
                    visual_html = f'<canvas id="{dom_id}" class="interactive-spec" width="640" height="380"></canvas>'
                else:
                    visual_html = f'<img src="{fig.png_data_url}" alt="{html.escape(fig.title)}" />'

                metrics_pills = "".join(
                    f'<span class="metric-chip"><b>{html.escape(str(k))}:</b> {html.escape(str(v))}</span>'
                    for k, v in (entry.get("metrics") or {}).items()
                )
                cards_html.append(
                    f"""
                    <article class="fig-card">
                      <header class="fig-card-head">
                        <span class="page-pill">PPT Page {page_no}</span>
                        <h3>{html.escape(fig.title)}</h3>
                      </header>
                      <div class="fig-body">{visual_html}</div>
                      <footer class="fig-meta">{metrics_pills}</footer>
                    </article>
                    """
                )

        sections_html.append(
            f"""
            <section class="sample-section">
              <div class="sample-header">
                <h2>数据集：{sample_id} <small>({modality})</small></h2>
                {warn_html}
              </div>
              <div class="fig-grid">{''.join(cards_html)}</div>
            </section>
            """
        )

    payload_json = json.dumps(interactive_payload, ensure_ascii=False)
    recipe_json = html.escape(json.dumps(recipe_dict, indent=2, ensure_ascii=False))
    wf_title = html.escape(recipe_dict.get("name", "STEM-EELS 工作流报告"))

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>{wf_title} - 交互式实验数据报告</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #F7F6F2; color: #18181B; margin: 0; padding: 32px; }}
    .container {{ max-width: 1360px; margin: 0 auto; }}
    header.top {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid #E4E4E7; padding-bottom: 16px; margin-bottom: 28px; }}
    h1 {{ font-size: 22px; margin: 0; }}
    .sample-section {{ background: #FFFFFF; border: 1px solid #E4E4E7; border-radius: 12px; padding: 24px; margin-bottom: 28px; box-shadow: 0 2px 8px rgba(0,0,0,0.03); }}
    .sample-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }}
    .ok-banner {{ background: #F0FDF4; color: #166534; padding: 6px 12px; border-radius: 6px; font-size: 13px; }}
    .warn-banner {{ background: #FFFBEB; color: #92400E; padding: 6px 12px; border-radius: 6px; font-size: 13px; }}
    .fig-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 20px; }}
    .fig-card {{ border: 1px solid #E4E4E7; border-radius: 10px; padding: 14px; background: #FAFAFA; }}
    .fig-card-head {{ display: flex; align-items: center; gap: 8px; margin-bottom: 10px; }}
    .fig-card-head h3 {{ font-size: 14px; margin: 0; }}
    .page-pill {{ background: #1E40AF; color: #FFF; font-size: 11px; padding: 2px 8px; border-radius: 4px; font-weight: 600; }}
    .fig-body img, .fig-body canvas {{ width: 100%; height: auto; background: #FFF; border-radius: 6px; border: 1px solid #F4F4F5; display: block; }}
    .fig-meta {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
    .metric-chip {{ font-size: 12px; background: #FFF; border: 1px solid #E4E4E7; padding: 2px 8px; border-radius: 4px; color: #3F3F46; }}
    details {{ margin-top: 24px; background: #FFF; padding: 16px; border-radius: 10px; border: 1px solid #E4E4E7; }}
    pre {{ background: #18181B; color: #F4F4F5; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="container">
    <header class="top">
      <h1>{wf_title}</h1>
      <span>共包含 {len(batch_runs)} 组同步采集实验结果 · 鼠标悬停谱图可实时读取精确能量坐标</span>
    </header>
    {''.join(sections_html)}
    <details>
      <summary style="cursor:pointer;font-weight:600;">查看完整可复现自动线 JSON 契约 (Workflow Recipe Provenance)</summary>
      <pre>{recipe_json}</pre>
    </details>
  </div>
  <script>
    const TRACES = {payload_json};
    const COLORS = ["#1D4ED8", "#C2410C", "#0F766E", "#B45309", "#4338CA"];
    Object.entries(TRACES).forEach(([id, trace]) => {{
      const canvas = document.getElementById(id);
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const xs = trace.x || [];
      const entries = Object.entries(trace.curves || {{}});
      if (!xs.length || !entries.length) return;
      let yMin = Infinity, yMax = -Infinity;
      entries.forEach(([_, arr]) => arr.forEach(v => {{
        if (v !== null && Number.isFinite(v)) {{ yMin = Math.min(yMin, v); yMax = Math.max(yMax, v); }}
      }}));
      if (!Number.isFinite(yMin) || yMax <= yMin) {{ yMin = 0; yMax = 1; }}
      const pad = {{ l: 58, r: 20, t: 24, b: 38 }};
      function draw(hoverIdx = null) {{
        const W = canvas.width, H = canvas.height;
        ctx.clearRect(0, 0, W, H);
        ctx.fillStyle = "#FFFFFF"; ctx.fillRect(0, 0, W, H);
        const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
        const xOf = x => pad.l + ((x - xs[0]) / Math.max(xs[xs.length - 1] - xs[0], 1e-9)) * pw;
        const yOf = y => pad.t + ph - ((y - yMin) / Math.max(yMax - yMin, 1e-9)) * ph;
        ctx.strokeStyle = "#E4E4E7"; ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g++) {{
          const gy = pad.t + (ph * g) / 4;
          ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(W - pad.r, gy); ctx.stroke();
        }}
        entries.forEach(([label, arr], ci) => {{
          ctx.strokeStyle = COLORS[ci % COLORS.length]; ctx.lineWidth = 1.8;
          ctx.beginPath();
          let started = false;
          arr.forEach((v, i) => {{
            if (v === null) {{ started = false; return; }}
            const px = xOf(xs[i]), py = yOf(v);
            if (!started) {{ ctx.moveTo(px, py); started = true; }} else ctx.lineTo(px, py);
          }});
          ctx.stroke();
        }});
        ctx.fillStyle = "#52525B"; ctx.font = "11px sans-serif";
        ctx.fillText(trace.x_label || "Energy", W / 2 - 30, H - 8);
        if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < xs.length) {{
          const hx = xOf(xs[hoverIdx]);
          ctx.strokeStyle = "#71717A"; ctx.setLineDash([4, 4]);
          ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, H - pad.b); ctx.stroke();
          ctx.setLineDash([]);
          let ty = pad.t + 14;
          ctx.fillStyle = "rgba(24,24,27,0.88)";
          ctx.fillRect(Math.min(hx + 8, W - 210), pad.t + 2, 198, 20 + entries.length * 16);
          ctx.fillStyle = "#FFF"; ctx.font = "bold 11px monospace";
          ctx.fillText(`E = ${{xs[hoverIdx].toFixed(2)}}`, Math.min(hx + 14, W - 204), ty);
          entries.forEach(([label, arr], ci) => {{
            ty += 15;
            const val = arr[hoverIdx];
            ctx.fillStyle = "#E4E4E7";
            ctx.fillText(`${{label.slice(0,12)}}: ${{val !== null ? val.toFixed(3) : 'NaN'}}`, Math.min(hx + 14, W - 204), ty);
          }});
        }}
      }}
      draw();
      canvas.addEventListener("mousemove", e => {{
        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const mx = (e.clientX - rect.left) * scaleX;
        const frac = (mx - pad.l) / Math.max(canvas.width - pad.l - pad.r, 1);
        const idx = Math.round(Math.max(0, Math.min(1, frac)) * (xs.length - 1));
        draw(idx);
      }});
      canvas.addEventListener("mouseleave", () => draw(null));
    }});
  </script>
</body>
</html>"""


def build_delivery_zip(batch_runs: list[dict[str, Any]], recipe_dict: dict[str, Any]) -> bytes:
    """Package PPTX + Interactive HTML + lossless SVG vectors + recipe.workflow.json into a single ZIP."""
    wf_name = recipe_dict.get("name", "STEM-EELS 自动线")
    pptx_bytes = build_accumulated_pptx(batch_runs, workflow_name=wf_name)
    html_str = build_interactive_html_report(batch_runs, recipe_dict=recipe_dict)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Batch_Summary_Slides.pptx", pptx_bytes)
        zf.writestr("Interactive_Overview.html", html_str.encode("utf-8"))
        zf.writestr("pipeline.workflow.json", json.dumps(recipe_dict, indent=2, ensure_ascii=False).encode("utf-8"))
        for run_item in batch_runs:
            sid = run_item["sample_id"]
            for page_no, entries in run_item["slides_map"].items():
                for entry in entries:
                    fig = entry["figure"]
                    if fig.svg_bytes:
                        zf.writestr(f"vectors/{sid}/p{page_no}_{entry['node_id']}_{fig.slot_id}.svg", fig.svg_bytes)
    return buf.getvalue()
