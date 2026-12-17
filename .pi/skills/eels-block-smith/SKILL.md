---
name: eels-block-smith
description: Process explicit STEM-EELS files with backend recipes and user experience, offline or from Pi chat without a canvas. Compose workflows or author, verify, and promote missing Scratch blocks.
---
# EELS Scratch Block Smith & Workflow Composer Skill

先查 [新增积木前的人机协作约定](../../../docs/block_authoring.md)，按职责选规则和合成反例，再决定复用配方还是新增算子。浏览器生成的是离线模具；非内置源码须经人审阅并放入 `.pi/reviewed_blocks/`，不能以 AI 写入该目录代替人工批准。干跑不提供 Python 隔离。

做数据处理先用工作台根（本 Skill 目录上溯三级）下的 `scripts/pi-workflow.py experience` 查简短经验；新教的通用做法用 `remember 版本 场景 经验` 最简合并，不记一次性或禁止保存的内容。默认 `blocks [块ID]` 查参数，`process 任务.json` 用后端处理指定文件，不检查画布。原生 Pi 可完全离线；网页只播放实际进度。见 [后端任务格式](../../../docs/backend_jobs.md) 和 [会话规则](../../../docs/pi_chat_rules.md)。

## 推荐流程：正能翼

对已校零、未扣底的振动 EELS 正能损，未指定其他算法时**优先**用 `zlp_fit` 的 `power` / `mixture`、手动两段分离正窗、关闭修正。有 q 且允许按核心选段时先 `q_core_band`，保留 q 并开启 `wing_review`；使用 `recipes/positive-wing.workflow.json` 的副本。不要替用户确认校零、改动指定 q 或套用别的样品窗口。先核对原谱、锚窗、负带、触边和失败，再比较单幂、扣底顺序、分段与换窗；不以目标峰选段，不将候选直接指认为声子。详见 [推荐流程与对照](../../../docs/positive_wing.md)。

## 1. 标准数据包契约 (`DataPacket`)
每个积木接收上游 `pkt: DataPacket`，可通过以下标准接口访问数据与物理坐标（无需猜维度序号）：
- `pkt.axes`: 语义轴列表，例如 `["y", "x", "E"]`、`["z", "q", "E"]` 或 `["E"]`
- `pkt.data`: 主科学数组（显式科学算子沿用 `float64`；原始 NPY/实数 DM4 导入可为只读原 dtype 映射，大数值结果也可由临时磁盘支持；普通积木仍接收 float64，分块提升须单独验证），缺测/越界支持域严格用 `np.nan` 表示
- `pkt.axis_values("E")`: 获取指定轴的一维物理坐标数组（自动应用 `offset` 与 `scale`）
- `pkt.axis_label("E")`: 带单位的标准坐标轴标签
- `pkt.haadf`: 同谱配对 HAADF（可能为 `None`、扫描线、二维图或逐帧图）。用命名伴随网格判断是否应同步操作；二维扫描 HAADF 没有 q 轴，沿 q 积分不应丢图或重复累加。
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
    fig = make_spectra_figure(pkt.axis_values("E"), {"结果谱": pkt.data}, slot_id="main_plot", title="标题", export_name="EELS")
    return [fig], {"关键指标": 1.0}, "ok", ""

BLOCK_SPEC = BlockDefinition(
    block_id="tmp_example",
    title="示例积木",
    category="spectral",  # ingest | geometry | integrate | partition | spectral | zlp | physics | advisor | output
    summary="一句话说明积木用途",
    requires_all_axes=["E"],
    params=[
        ParamSpec("win_pct", "计算参数", kind="slider", tier="heavy", default=50.0, min_val=0.0, max_val=100.0, step=1.0),
    ],
    compute_fn=compute,
    render_fn=render,
)
```

**新块的显示契约：**默认用 `workbench/spectrum_preview.py:preview_mode` 按**输出包**决定局部谱布局，浏览器和联动导出共用此判据。2D 同网格 HAADF 用十字，1D 用强度–位置曲线和竖线；无匹配图用命名索引。普通结果有 q 显示局部 q–E，否则为强度–E；拟合单独查看原谱、背景和有符号残差。不要为了主预览隐式积分、展平位置或用区外缺测冒充零。领域诊断按需在 render 中加图，专有视图可在 BlockDefinition 声明 `show_local_eels=False`；联动查看/导出不得依赖已释放的上游。具体示例见 README「按输出维度显示 EELS」。

**新块的导出命名契约：**单图数据 ZIP 用「块名-短图名」，空白换成下划线。给绘图 helper 传稳定的 `export_name`：常规信号用 `EELS` / `HAADF`，诊断用 `能量漂移` 等具体名称。不要在短图名重复块名、样品号、当前位置或说明文字；同一块内不同输出要能区分。可复用的主科学数组可在 `fig.data_description["signal"]` 声明真实轴与标尺（见 `docs/figure_data_export.md`），不要把诊断图冒充主谱。

## 3. 当前已注册正式积木清单

界面分组与底层 category 不同：`geometry/integrate/partition` 合并为“图像处理”，依此顺序平铺；`zlp/spectral` 合并为“背底扣除”的“零峰/远端”上下段。没有“全部”入口；导入/终点分别从工具栏新增。保留下列底层键/ID 以兼容旧配方，不据此恢复旧分类标签。

共享零峰方法的源码、已批准六族提取、使用与限制见 `docs/zlp_methods.md`。新建用 `zlp_fit`，由上游 DataPacket 输入；新拟合默认零点左右各30通道内的两个初始区间，可在主图区拖动/数字输入，自动用所选范围的有限均谱多尺度避峰，需复核。参数区不放小谱图；拖动只临时计算当前谱预览，Pearson BG 使用与正式计算相同的上游均谱形状＋局部缩放；松开提交后即计算当前块；切块保留参数，后续按所选块需要补算。旧配方主窗保持；按用户要求移除替代拟合窗、第二次拟合及窗口敏感性对照，旧相关字段忽略、不改写原配方文件；不套用来源项目的实验窗口。绑定/真空/新选窗详见 `docs/reference_zlp.md`。阈值/数值尺度/求解器设置为显式 ParamSpec（`advanced=True` 默认折叠）；新增方法不得冒名或静默借用其他项目后端。
- `ingest_synchronized` (同步采集配对导入, 分类 `ingest`): EELS/HAADF/配对，主入口只上传目录，按父目录/前缀/采集模式/编号自动配对，多个编号存入会话待批量队列，暂不执行批处理、不预加载数组。单文件仅从各角色上传；缺 JSON 默认 ch/px，DM4 用内置标尺并可混合格式。多个候选静默留空待手选，不提示唯一匹配；默认替换当前起点，新起点只从“＋起点”添加。详见 `docs/directory_imports.md`，原数组不覆盖。无历史数据选择项，启动不扫描持久数据目录；上传只作服务会话临时文件，不写导入清单，正常退出清理。可通过“＋ 起点”增加独立文件输入，额外起点用 `dataset_key` 固定当前会话来源，适用于跨文件分支对比。
- `ingest_zlp_reference` (零峰绑定, 分类 `ingest`): 只作能量校准参考，支持积分/空间对齐；在测量谱 ZLP Align 中引用。未积分参考通过同步 HAADF 平移匹配；禁止用于背景拟合。定义：`workbench/scratch_blocks/ingest_zlp_reference.py`
- `haadf_row_align` (HAADF 对齐, 分类 `geometry`): 命名空间轴选择，兼容旧索引值；同步变换 EELS/背景/掩膜；全局中位轮廓/相邻行互相关，自动裁去结果的全 NaN 行列；联动 HAADF 与实时 EELS 就地导出（数据为全场），另显示 shift trace，网格不匹配时拒绝伪同步
- `zlp_energy_align` (ZLP Align, 分类 `geometry`): EELS 零峰校准；可选七点对数二次寻峰、`Pseudo-Voigt 泊松最大似然 + 4D 解耦`、逐谱 Pseudo-Voigt 拟合及局部互相关备用方法；可用 `ref_node_id` 绑定只供校能的低损参考，转移 JSON 物理零点，不转移强度/背景
- `frame_stack` (叠谱, 分类 `geometry`): 沿命名 t 帧轴逐帧做高通 NCC 刚性空间平移配准（`spatial_align_axes` 可选双向 `both`、单向 `x` / `y` 或不平移 `none`；单向模式先沿锁定轴投影均值以适配纵向超晶格等单方向无特征样品；各轴位移最多搜索相应输入轴像素数的一半，`x_drift_direction` / `y_drift_direction` 可独立或联合约束随帧单调漂移）；空间匹配确定谱对后，默认采用 `voigt_mle`（亮场弹性 q 聚合 + 过曝平顶掩膜 Pseudo-Voigt 泊松最大似然定心 + 4D 同帧跨 q 解耦传递）校准帧间 ZLP 能移，保留 `cross_correlation`（局部 ZLP 带互相关）为备用方法；背景同移，不重设 E 零点，未匹配位置保留 NaN；无零峰时可关闭 `align_zlp`。随后同步叠加 EELS/HAADF/背景，sum 默认、mean 可选；只移除 t，保留 E/q 与标尺。定义：`workbench/scratch_blocks/frame_stack.py`，参数/限制见 `docs/frame_stack.md`。
- 空间处理结果自动同步裁去 x/y/z 的全 NaN 行/列（包括内部），保留原坐标及 E/q/t；旧 `spatial_crop` 仅兼容配方，不能新增，详见 `docs/spatial_blocks.md`。
- `eels_spatial_integrate`（「先对齐 EELS，再积分」）、`spatial_pooling`、`auto_partition` 的 `register_members` 控制聚合前 q/E 配准（新积分块默认开启；Pooling、分区仍关闭，旧积分配方缺少此字段时按关闭载入；开启默认 `voigt_mle` 分布最大似然 + 4D 解耦，`cross_correlation` 为备用）。积分选 t 直接走叠谱的帧间配准；选空间轴则按组配准，默认算法支持纯 EELS。适用的消 q 积分可做非等色 Smile 校正，开关下方显示上次执行的实际配准。见 `docs/frame_stack.md`。
- `spatial_pooling` (Pooling · 像素合并, 分类 `geometry`): x/y/z 整数因子（默认 1），sum/mean；同步 HAADF/背景/掩膜，标尺为合并单元中心和步长。NaN 严格传播、掩膜全覆盖；非整除边缘 trim+警告或 error。定义：`workbench/scratch_blocks/spatial_pooling.py`。不沿用旧网格诊断/附带积分谱，详见 `docs/spatial_blocks.md`。
- `eels_spatial_integrate` (积分, 分类 `integrate`): `axes` 命名轴列表多选（含 E），未选轴保留；兼容旧 `axes_mode`，E²/Bose 仅显示权重
- `spectrum_stitch` (拼谱, `integrate`): 主谱 + `ref_node_id`；手动拖第二谱的能移/正倍率及接缝，自动在共同实测区间最小化均谱密度差。无重叠仅对照、暂停下游；成功时按通道份额拼接到较粗等距轴。见 `docs/stitch_thickness_normalize.md`。
- `spectrum_normalize` (归一化, `integrate`): 原谱积分/峰高/拟合背景积分，指定 eV 窗或全谱；背景同步缩放，非法分母整谱 NaN。
- `logratio_thickness` (测厚, `physics`): 完整已校零低损谱、显式零峰半宽与可选总窗；有限带表观 t/λ 或给定 λ 的条件 nm，只移除 E 轴。
- `eels_image_clip` / `eels_image_partition`（图像处理）：在输入命名轴上手动拖线；前者可逐轴保留半开区间，后者沿一轴切为连续的独立 area；不自动寻边，不聚合。入口：`workbench/scratch_blocks/eels_image_clip.py`、`workbench/scratch_blocks/eels_image_partition.py`。
- `energy_window_map` (能量窗积分衬度图, 分类 `integrate`): 部分通道覆盖积分实时滑块成图
- `auto_partition` (分区, 分类 `partition`): 只用共同有效像素；衬度/位置/谱形判据，默认四邻接，可关闭联通或限制为单方向直线。手动可拖线、加线或画闭合区域；不可行几何须提示暂停。2–5 个独立 area，旧配方仍可载入。
- `partition_area` (area 1…n, 分类 `partition`): 引擎管理的区域输出端口，保留命名轴、区外 NaN，自动裁去全 NaN 行列；不可手工随意挂接；减少分区数后允许确认删除多余 area 及依赖，固定输出端口连线不可插入处理步骤。定义：`workbench/scratch_blocks/partition_area.py`
- `cross_branch_compare` (分支对比, 分类 `partition`): 主输入 + `ref_node_ids` 多头输入；兼容旧 `ref_node_id`，按所有输入拓扑重算，禁止循环引用；UI 独立浮动、按输入中心避让布局和最近边缘端口虚线连接，不改配方依赖
- `export_sink` (终点, 分类 `output`，旧 ID 保留): 从“＋终点”创建右侧统一出口，直接依赖各分支末端（祖先通过处理边间接依赖），不再重复连接全部祖先；只收集图件，不合并科学数组。删除处理分支不会删除终点配置；保留失效图件引用以披露。`formats`、`scope`、`figure_keys`、`report_name` 及 Play 导出语义不变。定义：`workbench/scratch_blocks/export_sink.py`
- `powerlaw_background` (幂律背景扣除, 分类 `spectral` / 背底扣除): 绝对能量多窗前置幂律背景拟合；显示名 C·E^(−r)，不集成能窗成图
- `zlp_fit`（零峰拟合，分类 `zlp`）：`fit_model=pearson/toolbox-pearson/exppoly2/exppoly3/exppoly4/power/exp2/vacuum`。Power 默认 `power_mode=single`，可选 `mixture` 做正能侧非负逆幂组合（须有分开的正能锚窗，不拟合峰核、不自动聚合 q）。手动保护 `protect_windows`，可选 `refine` 多点修正和 `quiet_windows` 可信零净谱锚点。区间单位 meV；不视作物理确认。以下八个零峰 ID 仅供兼容旧配方。
- `pearson_background` (Pearson VII 弹性峰包络扣除, 分类 `zlp` / 背底扣除·零峰): 有界阻尼软 L1 弹性尾扣除与双极残差图
- `zlp_toolbox_pearson` (Toolbox Pearson, 分类 `zlp`): 独立逐谱 FWHM 模型、sqrt(abs(E)) 权重、过拟合惩罚；不是 pooled Pearson。定义：`workbench/scratch_blocks/zlp_toolbox_pearson.py`
- `zlp_exppoly2` / `zlp_exppoly3` / `zlp_exppoly4` (ExpPoly 2/3/4, 分类 `zlp`): 正侧带 log 多项式拟合，不制造小正数。定义：对应 `workbench/scratch_blocks/zlp_exppoly*.py`
- `zlp_power` (ZLP Power, 分类 `zlp`): E>0 零峰尾幂律，与 core-loss 前置幂律分开。定义：`workbench/scratch_blocks/zlp_power.py`
- `zlp_exp2` (双指数 Exp2, 分类 `zlp`): 双非负振幅指数分量，有界 SciPy 拟合。定义：`workbench/scratch_blocks/zlp_exp2.py`
- `zlp_vacuum` (真空零峰, 分类 `zlp`): 导入或引用实测真空模板，直接缩放/平移或真 Voigt FFT 卷积 WLS，固定额外底默认0；保留 NaN/负残差与 padding/未知尾部警告。定义：`workbench/scratch_blocks/zlp_vacuum.py`
- `fourier_kk_transform` (Fourier-Log 去卷积 / 有限带 KK, 分类 `physics` / 物理量计算): 单散射去卷积与有限带 KK 主值算子
- `q_core_band`（零峰核心选段 · q，分类 `integrate`）：已校零 q、E 计数；按共同覆盖和核心强度取连续段，可等分并保留 q 或严格平均。`workbench/scratch_blocks/q_core_band.py`。
- `q_balance_scan` (Q_scan · q 窗详细平衡诊断，分类 `physics`): 仅接收显式聚合后的双侧 q–E 谱。拟合窗 meV，不默认使用项目窗口；全 q 基线及等宽滑窗 T0/b/R²/RMSE、可选噪声 SNR 与零点扰动。不修改科学数组、不自动选窗，逐窗表随基线图导出。定义：`workbench/scratch_blocks/q_balance_scan.py`；见 `docs/q_balance_scan.md`。
- `ai_window_advisor` (AI 直觉背景窗参谋, 分类 `advisor`): 只出推荐背景窗与置信度，低置信度亮黄灯复核
