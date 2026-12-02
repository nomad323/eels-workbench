# 零峰绑定、真空零峰与积分谱选窗

## Owner decisions and scope

用户澄清：**零峰绑定只用于能量 align，不用于拟合/缩放零峰背景，强度不需要跨采集归一化**。真空模式则是直接缩放/平移实测模板，或将模板与真 Voigt 卷积后拟合。默认拟合区先取标尺零点左右各 30 个通道；选段后界面不显示中括号数组。

以上已在工作台实现。来源项目、shared 算法库、实验数据和原有配方未修改；没有执行来源项目分析或复制其窗口、ROI、q 筛选、样品结论。合成检查不是实验验证。

## 1. 零峰绑定：只传递能量坐标

### 使用

1. **＋ 起点 → 零峰绑定**，选择参考低损/零峰数据。它和普通导入一样可先积分或做 HAADF 空间对齐。
2. 在测量谱分支添加 **ZLP Align**，从“零峰绑定参考”选择参考起点或其积分/空间对齐结果。
3. 新建 Align 的自动模式若发现标尺不含 0，会先暂停等待参考，不把电离边/其它峰自动当零峰。也可明确选择“本谱寻峰”或“仅使用绑定参考”。旧配方已有寻峰参数保留本谱模式。
4. 全积分参考给出全局零点；未积分参考先以同采集配对 HAADF 匹配到测量网格，再传递局部零点。附加引用参与依赖失效、循环检查、删除、配方及连线插入；可在参考虚线上插入积分步骤。

### JSON and equation

已只读核对用户指定的：
- `/home/agent/research/projects/temp/raw/20261126/Sequence Synchronized HAADF 24.json`
- `/home/agent/research/projects/temp/raw/20261126/Sequence Synchronized EELS 24.json`

它们使用 **`spatial_calibrations`**，不是当前演示数据使用的 `dimensional_calibrations`。读取器现在兼容这两种字段及原 `calibrations`；保留 eV、nm、offset、scale 和序列轴。指定 EELS JSON 的 E 标尺 offset 为 −11.259432968766 eV、scale 为 0.11259432968766 eV/channel；这是标尺元数据，不是本次实测到的峰位置。没有为此读取原始科学 NPY/DM4。

参考实际零峰中心由七点 log-quadratic 寻峰得到。单位换算后：

`E0_reference(i) = offset_reference + center_channel(i) * scale_reference`

`E_target_corrected(j,i) = offset_target + j * scale_target - E0_reference(mapped_position)`

不重复扣 JSON offset，不要求两者色散相同。输出使用共同 affine 能轴：将参考零点的中位数移入输出 offset，局部偏差通过非循环能量插值校正。背景数组（若同形）沿 E 同步校正；不进行空间移动/强度缩放/背景拟合。局部失效处为 NaN，并保留 `zlp_binding_valid`、参考零点场及配准参数。

### Spatial coverage and limits

- 支持完整积分为 1D 参考，或一维/二维空间参考及可选 t 帧；每帧匹配，明确积分过的参考帧可广播。
- 未积分时双方均需同步 HAADF；当前支持同空间尺寸、同单位/像素尺度上的**平移**配准，空间 offset 差先计入，再用 NCC 搜索残余位移。搜索范围/最低相关性是显式参数；触边提示复核。
- 不默认为同像素同位置；尺寸/尺度不等、未映射的额外维度会拒绝。q 分辨参考应先明确积分 q，或使用全积分参考；不擅自混用动量通道。
- 参考若已经做过能量归零，会拒绝再次作为绑定输入，提示选择其校能前分支，以免丢失原 JSON 绝对零点。UI 不列出已归零参考。
- 空间对齐现支持 `t,y,x,E`：以 HAADF 其余轴有效均值估计一套 y/x 行变换，所有帧/能道与匹配背景/掩膜同步应用；不是沿 t 当空间轴，也不声称独立校正了每帧漂移。
- 跨采集稳定性未被验证；测量谱本身没有实测零峰。参考角色不能接背景拟合、参谋或物理量计算。

## 2. 真空零峰：模板拟合和 Voigt 卷积

**＋ → 背底扣除 → 零峰 → 真空零峰**，内部“导入真空零峰”可选择已导入的 NPY+JSON 文件或上传；本轮没有新增 DM4 解码，须先用已有批准流程转换。也可选独立真空分支（优先于文件），用于先裁切/积分/q 选择。沿用同步采集命名规则，不从配方任意路径读文件。上传若同名内容不同会拒绝覆盖；多文件批次若此前已有成功导入，会在错误信息中披露。

函数简介：

- 直接：`B(E)=A*R(E−δ)+b0`
- 卷积：`B(E)=A*[R*Voigt(σ,γ)](E−δ)+b0`

`b0` 是明确固定额外常数（默认 0），不是拟合自由常数，也不是已测暗电流。A 为正计数尺度，不强加物理透射 A≤1。模板默认在自身逐谱寻峰、非循环对齐后按所选数据的共同有限支持取均值并归一峰高；不移动样品能轴。没有自动验证样品/真空 q、照明或 PSF 等价，必要时先在独立分支选区。

### Reviewed source and numerical adaptation

只读参考 `temp/scripts/sico_c16_physics.py::fit_vacuum` 的固定底原则，以及 `temp/scripts/sico_upper118_total_kk.py::ReferenceFFT` 的解析 Fourier transfer / WLS：

`H(f)=exp(−2*pi^2*σ^2*f^2 − 2*pi*γ*abs(f) − 2j*pi*f*δ)`

本工作台用 SciPy 有界 least_squares（不是源项目自定义 LM）进行 WLS。直接模板权重按 `sqrt(max(abs(y),noise_floor))`；FFT 模式按 `sqrt(max(y,noise_floor))`，与各自审阅源的约定区分。源项目的 ROI/能窗/厚度/KK/组成/接受门槛不采用；源项目中相关模型的实验拒收不被隐去或转换成本工作台的物理接受。

- 直接模板严格插值：所需贡献有缺口/越界即 NaN，不跨 NaN 缺口连线。
- Voigt 采用实测连续模板的显式端点延伸 padded FFT；允许零展宽极限。**这是带周期边界的模型，不宣称无循环边界影响或模板外实测为零。** padding 比例/未知尾贡献警告保留，默认 .5 是数值设置，可调整。
- 输出限于拟合移位后的实测模板包络与原谱有限支持，既不把 padding 当新增测量，也不凭 Voigt 生成未测真空尾部。拟合窗还要求所有允许位移下的共同包络支持。
- 有界移位/展宽、固定底、噪声下限、幅度上界、迭代次数和判界比例均为高级参数；负残差不裁掉，拟合失败不以 0 背景替代。
- 原维度逐谱和附带命名谱分别拟合，参数/掩码/失败/触边/主替代差异留在 DataPacket `meta['toolbox_zlp']`；不新增数组文件自动落盘。

## 3. Default / manual / automatic windows

所有零峰模型（原 Pearson、六族和真空）提供：

- **默认**：标尺 0 左右各 30 个通道，按当前 ΔE 换算为 meV，不是固定 ±30 meV。不含 0 时暂停并要求手动范围；不移零点。ZLP Power 仅取正能量侧，继续要求 E>0。
- **手动**：在有效支持积分均谱上点击起点、终点，可连续选多段，点击“使用所选区间”才重算；主/替代用途可切换。左侧每段是独立数字起点/终点，能增删并按 Enter/失焦提交；错误/不完整区间不提交。精确边界可直接输入，不受鼠标像素精度限制。
- **自动**：在积分均谱的连续有限段上用 Savitzky–Golay 0/1/2 阶差分、宽尺度趋势、噪声/峰显著性及一阶导数局部包络共同生成避峰候选，保留零峰芯；显示一/二阶导数和候选排除区。平滑宽度、噪声倍数、排除边距/峰芯宽度均显式可调。

自动结果**不保证无峰**；积分谱有通道不代表每条局部谱都有支持，局部拟合仍检查/记录失败。选择只影响拟合支持，不平滑或标准化科学数组。六族仍只在最外拟合窗内预测；默认窄窗不是自动外推授权。

替代窗现在可选；未指定时不显示伪独立敏感性，也不声称零差值代表稳健。旧 JSON 区间/API 二维列表继续兼容，界面显示数值段而不是中括号。API 也接受 `-30..-10, 10..30`。旧 Pearson 百分比配方保留 legacy 模式，UI 明示，不偷偷换窗；其命名非末轴 E、附带谱和可选替代窗也已适配。

## 4. Files and checks

- 解析：`workbench/kernels/npy_io.py`；绑定：`workbench/reference_align.py`、`scratch_blocks/ingest_zlp_reference.py`、原 `ZLP Align`。
- 真空：`workbench/kernels/vacuum_background.py`、`workbench/vacuum_zlp.py`、`scratch_blocks/zlp_vacuum.py`。
- 选窗：`workbench/fit_windows.py`、`static/js/fit-windows.js`；引擎/页面负责数据源、引用 DAG 和编辑控件。
- `tests/test_reference_zlp.py`：JSON/序列、global/local/逐帧绑定、幅度独立、HAADF 位移、NaN/标尺/引用/配方、FFT 原式/零展宽/DC、直接与 Voigt 合成恢复、固定底/失败/负残差、默认/友好区间/导数避峰、命名轴/附带谱。
- `tests/test_http_workflow.py`：临时合成文件实际 HTTP 绑定、真空导入/引用、三选窗方式/两真空模型、PPT/PNG/SVG/HTML、配方/警告及同名输入防覆盖。
- `tests/test_layout.cjs`：多段数字编辑、旧 JSON 显示、手动图选主替代窗、重选/提交、自动/默认切换、真空上传。

测试、预览和编译检查不替代实验数据分析、真实 PSF 接受或能量校准验收。原全套 TestClient 缺 `httpx2` 的限制不变；没有安装依赖。
