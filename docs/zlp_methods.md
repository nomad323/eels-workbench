# 零峰扣除方法：已迁入清单、来源与边界

## 授权和实现状态

**当前界面分组：**零峰方法统一位于“背底扣除”的“零峰”段，core-loss 幂律位于“远端”段；原几何/积分/分区合并为图像处理。内部 category/积木 ID 保留；现行终点与抽屉布局见 `docs/workflow_endpoints.md`。

用户要求将 shared 接口中的零峰扣除方法搬入工作台，独立为“零峰扣除”大类，并将 KK 归为“其它物理量”。盘点发现六个额外背景族的实际算法仍在 AlGaN 项目；用户随后明确允许审阅并提取这些纯数组算法。

已从 `/home/agent/research/projects/AlGaN/scripts/eels_toolbox_background.py` 的 `PARAMETERS` / `profile` 提取六种背景方法。没有复制或调用 `fit_cube` 文件流程，没有项目运行时导入，没有修改 AlGaN/shared、实验数据、依赖环境或历史输出。没有借用 AlGaN 的拟合窗口、q 选择、样品标定或科学结论。

| 工作台积木 ID | 名称 / 分类 | 本轮状态 |
| --- | --- | --- |
| `pearson_background` | Pearson VII / 零峰扣除 | 保留对称/非对称 pooled-profile 函数族/ID；支持选窗、命名 E 轴/附带谱；替代窗已移除 |
| `zlp_toolbox_pearson` | Toolbox Pearson / 零峰扣除 | 新迁入；FWHM 参数式、√\|E\| 权重、过拟合残差惩罚，区别于上述原有块 |
| `zlp_exppoly2` | ExpPoly 2 / 零峰扣除 | 新迁入；二阶指数多项式 |
| `zlp_exppoly3` | ExpPoly 3 / 零峰扣除 | 新迁入；三阶指数多项式 |
| `zlp_exppoly4` | ExpPoly 4 / 零峰扣除 | 新迁入；四阶指数多项式 |
| `zlp_power` | ZLP Power / 零峰扣除 | 新迁入；E>0 的零峰尾幂律，不冒充 core-loss 前置背景 |
| `zlp_exp2` | 双指数 Exp2 / 零峰扣除 | 新迁入；两个非负振幅指数分量的有界拟合 |
| `zlp_vacuum` | 真空零峰 / 零峰扣除 | 实测模板，或模板 * 真 Voigt 卷积 WLS；固定额外底与支持/边界警告 |
| `fourier_kk_transform` | Fourier-Log / 有限带 KK / 物理量计算 | 现有组合块整体归类；未拆 ID 或修改模式/算法 |

`zlp_energy_align` 仍属于几何/校能，不是扣除；`powerlaw_background` 属于“背底扣除”（保留 `spectral` 分类键兼容，旧显示名“降噪与谱学”撤下）；`none` 是全局接口的禁用背景选项，不算另一种扣除算法。全局 `pearson` 的 q 汇总/局部拟合、中心先验和实验流程并未整体移植，不能把现有工作台 Pearson 包装称为其等价实现。

## 函数简介和后续请求

八个零峰拟合块的简介均以 `B(E)=…` 开头：原 Pearson VII 含估计常数底和左右 FWHM，Toolbox Pearson 无常数底；ExpPoly / ZLP Power / Exp2 明确数值尺度；真空模板的额外底为固定值（默认0），不拟合自由常数。

用户已澄清并完成：**绑定零峰只作能量 align，不作背景拟合/强度归一化**；真空采用直接模板或模板 * Voigt；新窗默认零点左右各30通道，可手动或自动从积分谱选择。详见 `docs/reference_zlp.md`，不采用来源项目的实验窗口/ROI/科学结论。

## 如何使用

1. 选择合适的上游数据区域/轴，必要时先校能，再从 **＋ → 背底扣除 → 零峰** 加入所需块。新块处理完整上游数据包，不自动筛选最亮 q 或沿用来源项目的 q-valid/q-range 策略。大谱像的逐谱非线性拟合可能较慢；应先明确处理范围。
2. 新建块默认取标尺零点左右各30通道，按 ΔE 换算为 meV；不含0则等待手动窗。切换手动/自动可在积分谱选多段；自动候选显示平滑后的0/1/2阶差分诊断，仍需复核。局部谱缺测不被积分谱的支持掩盖。
3. 界面用可增删的起点/终点数字框，不显示中括号；Enter/失焦提交，图选用“使用所选区间”提交。旧 JSON/配方二维数组继续读取；API 也可用 `-30..-10, 10..30`。按用户要求移除替代窗及其敏感性对照；旧配方相关字段忽略，原配方文件不改写。
4. E 标尺须明确为 **eV 或 meV**。eV 在拟合内部转换为 meV；输出轴/坐标保留原单位与数值。不把 ch/px 当 meV，不猜或重置零点。
5. 在联动图中按命名轴选点（有 q 时可选 q），原谱＋拟合与有符号残差并排，放大后上下排列。选点不改变逐谱拟合范围；没有支持时不画伪零图，也不改选亮点。图下即时导出图片取当前点，导出数据取当前网格全部位置。
6. 不再另设单位置预览索引、静态拟合诊断开关或残差图色阶；旧配方的这些参数忽略。侧栏 **高级拟合设置** 默认折叠，包含求解器次数、判界比例、数值尺度、支持门槛和适用模型的初值/上下界。删除入口仍固定在顶部。
7. 图件仍通过导出篮 / Play 输出 PPT、PNG、SVG、HTML，失败/触边/覆盖不足等警告随报告输出；不改原有格式化与固定网格规则。显式 Agent 编排关键词 `Toolbox Pearson`、`ExpPoly 2/3/4`、`ZLP Power`、`双指数/Exp2` 创建使用用户选定默认窗的块；仍须核对校能/窗口，不借用来源实验设置。

## 数学约定与源代码对照

以下六族在给定相同窗口、默认数值设置时与冻结源函数对拍；新交互选窗政策来自用户要求，不宣称是 Toolbox 通用默认：

- 所有方法独立处理每条谱，不共享各位置的峰形。能量轴通过命名 `E` 查找，支持 1D–4D 和非末轴 E；递减轴保持原方向。
- 拟合窗边界使用源代码的 **严格开区间** `lo < E < hi`；预测支持限于最外拟合窗边缘之间（含边缘）及原始有限通道，不做窗外外推或 NaN→0。
- 每窗默认至少 2 个有效通道，总有效通道默认不少于参数数 + 3；这些可调门槛声明为高级参数。
- 按各谱最大值归一化求解，再恢复计数单位。ExpPoly 对正侧带计数取 log，非正计数被排除而不是替换为小正数；其背景仍可预测到外窗之间原始有限的负计数通道，保留负残差。
- ExpPoly 使用 NumPy 多项式拟合；Power、双指数、Toolbox Pearson 保持 SciPy `least_squares` 及源默认界、初值/初值裁切、最大 1000 次函数评估。非线性不收敛不伪造背景。
- 原来的 `E/100` 以 `energy_scale_mev=100` 显式声明；指数率和多项式系数相对这个尺度记录，Power 振幅指该能量尺度处的振幅。Pearson FWHM/center 参数始终为 meV，归一化振幅界在高级设置中标明。
- Pearson 过拟合惩罚默认 4；触边为距任一界小于参数区间的 0.01 倍。二者均可显式调整，不暗中放宽。
- 窗未完全落入测量能区时保留覆盖不足警告；每条谱不足通道或失败时保持 NaN 与失败原因。原源函数返回 `None` 的失败在适配层转换为结构化失败记录，成功数值不因转换而改变。
- NumPy/SciPy 数值警告也保留；非有限差值标 NaN，不以截断负值或补零隐藏。

相较项目文件工作流，本适配仅改变接口与诊断封装：接收 DataPacket 而非 HDF5；不采用项目 q 筛选；逐位置/逐附带谱独立拟合；增加显式单位转换与配置检查。**没有 MATLAB 数值等价或声子/物理接受声明。**

## 科学数据、伴随数组与诊断

- `packet.data`：原维度 float64 有符号主拟合残差；`packet.background`：同形状主背景。
- `packet.series`：每条附带谱分别扣除，保留名称；后续分支对比不会误读旧的未扣除区域谱。
- 未做空间变换，因此 HAADF 和已有 masks 保留原网格、原值，不宣称发生额外对齐。
- `packet.meta['toolbox_zlp']`：来源/版本/方法/全部设置、显式主窗、窗口覆盖、原始数据引用（只读约定）、`main` 与逐谱 `series` 诊断。
- `main.primary`：背景、背景有效掩码、参数、成功/触边标志、r²/MSE、实际拟合通道数、每窗通道数、拟合掩码、失败原因和数值警告。能量维数组遵循原 `arrays_axes`；参数/成功标志遵循非 E 的 `fit_axes`。
- 仅拟合主窗；不再生成 `main.alternate` / `main.window_delta` 或替代窗指标、警告、图件。
- 没有可用主残差时本块/下游暂停；部分成功仍可检查/导出，但失败支持、触边和继承警告不会丢弃。`physical_acceptance=False` 始终明确。
- 上述科学数组/诊断保存在引擎 DataPacket 中；本轮没有另增科学数组文件导出器，也不会因添加/调参自动落盘。

## 代码与核验

- 纯数组核：`workbench/kernels/toolbox_background.py`。
- DataPacket 包装/参数/展示：`workbench/zlp_toolbox.py`。
- 六个单文件 `BLOCK_SPEC`：`workbench/scratch_blocks/zlp_*.py`；旧积木文件/配方 ID 保留。
- 冻结的纯数值源参考：`tests/fixtures/toolbox_background_legacy.py`，只供对拍，不是第二套生产实现；删除了项目 I/O imports/fit_cube。未虚构源 Git revision。
- `tests/test_toolbox_zlp.py`：六族默认数值/参数/支持/得分源对拍；解析合成谱；NaN/负值/失败/判界；1D–4D/命名轴/eV–meV/反向坐标；系列谱；待配置暂停/恢复、回退/配方与 light 展示；旧替代窗字段不触发额外拟合/诊断。
- `tests/test_http_workflow.py`：临时合成数据下的真实 HTTP 添加、显式配置、警告、实际 PPT/PNG/SVG/HTML 和配方导出。API 演示窗口不构成实验推荐。
- `tests/test_layout.cjs`：新类别、窗口文本/JSON、折叠高级设置、固定操作入口、动态图就地导出、并排与放大布局。

```bash
.venv/bin/python -m unittest tests.test_toolbox_zlp tests.test_block_categories tests.test_http_workflow -v
PLAYWRIGHT_MODULE=/home/agent/.npm/_npx/e41f203b7505f1fb/node_modules/playwright \
  node --test tests/test_layout.cjs tests/test_workflow_geometry.cjs
```

核验使用合成数组和临时工作流，不读取或重跑 AlGaN raw。不把合成恢复/源对拍当作实验数据验证。原全套 TestClient 缺 `httpx2` 的限制保留，不为此安装依赖。

补充来源：`shared/eels/docs/toolbox.md`、`shared/eels/eels_processing/{defaults,capabilities}.py`、`shared/eels_core/{README.md,docs/provenance.md}`。共享接口能力清单不等于共享算法库；本次明确批准的六族提取不构成其他项目/方法的自动采用授权。
