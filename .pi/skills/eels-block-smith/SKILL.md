---
name: eels-block-smith
description: Author, verify, and promote modular STEM-EELS Scratch blocks or compose declarative workflow trees without touching raw NumPy scripts.
---
# EELS Scratch Block Smith & Workflow Composer Skill

## 1. 标准数据包契约 (`DataPacket`)
每个积木接收上游 `pkt: DataPacket`，可通过以下标准接口访问数据与物理坐标（无需猜维度序号）：
- `pkt.axes`: 语义轴列表，例如 `["y", "x", "E"]`、`["z", "q", "E"]` 或 `["E"]`
- `pkt.data`: 主科学数组 (`float64`，缺测/越界支持域严格用 `np.nan` 表示)
- `pkt.axis_values("E")`: 获取指定轴的一维物理坐标数组（自动应用 `offset` 与 `scale`）
- `pkt.axis_label("E")`: 带单位的标准坐标轴标签
- `pkt.haadf`: 同谱配对 HAADF 二维数组（可能为 `None`）
- `pkt.masks`: 空间分区布尔掩膜字典
- `pkt.series`: 多条命名一维谱字典 `dict[str, np.ndarray]`
- `pkt.advisor_hints`: 上游 AI 直觉参谋注入的推荐参数字典

## 2. 编写新积木的标准模具
```python
import numpy as np
from workbench.block_spec import BlockDefinition, ParamSpec
from workbench.plotting import make_spectra_figure, make_image_figure

def compute(pkt, params, ctx):
    # 只使用 params 中的参数，禁止硬编码魔法常数！
    win_pct = float(params["win_pct"])
    # ... 纯函数计算，使用 pkt.copy_with(...) 返回新数据包
    return pkt.copy_with(provenance=pkt.provenance + ["my_custom_step"])

def render(pkt, params, ctx):
    fig = make_spectra_figure(pkt.axis_values("E"), {"结果谱": pkt.data}, slot_id="main_plot", title="标题")
    return [fig], {"关键指标": 1.0}, "ok", ""

BLOCK_SPEC = BlockDefinition(
    block_id="tmp_example",
    title="示例积木",
    category="spectral",  # ingest | geometry | integrate | partition | spectral | advisor
    summary="一句话说明积木用途",
    requires_all_axes=["E"],
    params=[
        ParamSpec("win_pct", "计算参数", kind="slider", tier="heavy", default=50.0, min_val=0.0, max_val=100.0, step=1.0),
    ],
    compute_fn=compute,
    render_fn=render,
)
```

## 3. 当前已注册正式积木清单
- `ingest_synchronized` (同步采集配对导入, 分类 `ingest`): 三类同步采集正则配对与标尺解析
- `haadf_row_align` (HAADF 对齐, 分类 `geometry`): 逐行扫描漂移互相关校正并同步变换 EELS
- `zlp_energy_align` (零损失峰定位与能量校准, 分类 `geometry`): 七点对数二次寻峰与非循环能量插值
- `eels_spatial_integrate` (EELS 积分, 分类 `integrate`): 指定空间/动量维积分降维与 E²/Bose 显示权重
- `energy_window_map` (能量窗积分衬度图, 分类 `integrate`): 部分通道覆盖积分实时滑块成图
- `auto_partition` (自动分区并提取区域谱, 分类 `partition`): HAADF 分位数或谱聚类自动分区
- `cross_branch_compare` (跨分支叠谱与差谱对比, 分类 `partition`): 引用任意分支节点归一化叠谱或求差谱
- `powerlaw_background` (幂律 Power-Law 扣背景与成图, 分类 `spectral`): 前置幂律背景拟合与净信号成图
- `pearson_background` (Pearson VII 弹性峰包络扣除, 分类 `spectral`): 有界阻尼软 L1 弹性尾扣除与双极残差图
- `fourier_kk_transform` (Fourier-Log 去卷积 / 有限带 KK, 分类 `spectral`): 单散射去卷积与有限带 KK 主值算子
- `ai_window_advisor` (AI 直觉背景窗参谋, 分类 `advisor`): 只出推荐背景窗与置信度，低置信度亮黄灯复核
