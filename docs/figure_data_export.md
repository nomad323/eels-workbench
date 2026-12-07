# 单图数值导出：MAT / TXT / NPY + JSON

## 使用

1. 选中节点，在目标图件旁找到一对独立入口：**导出图片**、**导出数据**。PPT 勾选及页码也在该图旁，不在参数栏/折叠框中。
2. 点击按钮立即下载，不要求添加终点或勾选，也不会改变流程勾选。默认图片 PNG、数据 NPY；按钮不写格式或“+ JSON”。图片直接下载；单图数据 ZIP 用「块名-短图名」，空格换成下划线，例如 `ZLP_Align-EELS.zip`，内含同名主数组和 `.json`。Play 的多图包命名和目录不变。
3. 格式只在积木树工具栏的 **导出设置** 中选择：图片 PNG/SVG，数据 NPY/MAT/TXT；即时下载与终点流程共用，随自动线保存。
4. 图片、数据、PPT 的 checkbox 分别控制 **末尾自动导出**，不触发即时下载。PPT 页码不会替图片/数据作选择。

新终点由 Play 按这三个独立勾选收集输出，文件名与 current/batch 范围保留；不勾选数据就不输出其数据文件/JSON，不勾选图片也不会因勾选数据而生成图片。增加终点或调整参数本身不写导出文件。旧配方的显式终点格式/图件选择仍可载入，使用新式勾选或修改全局设置后切换为独立选择契约；不改写原配方文件。

下载前等待已有参数写入；若结果仍待更新，普通块须按 ▶，拟合块须等实时更新完成。拟合结果留在会话中，仍然有效时可随时回去导出。失败时提示错误，不下载旧结果冒充成功。导出的是**节点图件**：只改变 HAADF 拖点位置的临时局部查看器不会改变节点导出图件；图旁控制对应其上方的节点图件，须与辅助的临时局部查看器区别。

## 导出对象与科学边界

- 图像：`data` 为图件输入二维矩阵，行对应 `y`、列对应 `x`，原点在上方；`x` / `y` 为输入坐标，没有坐标时为从 0 开始的像素索引。`overlay_mask`（如有）保存同网格区域标签。asinh/symlog、色图和百分位色标不改变导出的 `data`。
- HAADF 图片和 PPT 的轴以当前图左下角像素中心为 `(0,0)`，向右和向上增加；只改变显示坐标。数据文件的 `x` / `y` 仍按原标尺及原列/行顺序保存。
- 谱图：`x` 与 `curve_1…N` 为完整图件输入，保留显示范围以外的输入值；`display_x` 与 `display_curve_1…N` 为实际绘制范围/单位、加权、归一化和堆叠偏移后的值，保持计算精度，不使用舍入的浏览器交互轨迹。曲线原名与变量名映射见 JSON `description.curves`。
- 对比图：分别保存 `before` / `after`，以及可选的 `shifts`（px）和 `shift_index`。
- 保留 NaN、Inf、负残差和原数组形状，不填零、不取绝对值、不裁负。NPY 还保留原 dtype。
- **联动 EELS**：实时图旁「导出图片」是当前光标的谱或 q–E 图；「导出数据」的 `data` 是当前节点所有位置的 EELS，而非截图、单点谱或均谱。`description.axes` 给出维序，`axis_<轴名>` 给出坐标。裁剪/叠谱后只含输出网格，含内部缺口时用剩余点的真实坐标；area 外未裁的缺测保留 NaN。联动 HAADF 导出当前帧、不带十字标志。Play 图片/PPT 采用各轴中心，不依赖浏览器是否打开该节点。
- **拟合块**：原谱＋拟合的 `data` 和 `background` 分别是当前输出网格上的全场输入谱和正式背景；残差的 `data` 是同网格的全场有符号残差。保留 q/t/E、缺测和科学支持域，不导出显示外推或显示权重。图像则跟随当前命名轴位置（包括 q）。例如节点输出为 `(y,x,q,E)` 时，这三类联动 EELS 数值导出的 `data` 均保留 `y/x/q/E`，不受 HAADF 拖点、残差 E–q 预览裁剪或色阶影响；HAADF 图像矩阵应在 HAADF 图旁单独导出，不会嵌入 EELS ZIP。旧的 Toolbox / 真空单位置静态图件已移除，旧选择不会自动改指全场；在新图下重新勾选即可。
- **普通静态图件不是整个数据包导出**。图件输入可能已经是局部切片、均值投影、积分、区域对比或显示外推；“未加显示权重”不等于“原始实验数组”，图件支持也不自动等于正式拟合有效域。需结合图名、参数、来源与警告复核，不构成物理或声子判定。

## 文件约定

### MAT

使用 SciPy MATLAB v5 数值变量，变量名与 JSON `arrays` 键相同；一维数组存为列向量，多维数组保持原维序。MAT v5 单变量过大时请改用 NPY。联动 EELS 的 TXT 以前导维 C 顺序展开，末维为列，按 JSON 的 `shape` 还原。

```python
from scipy.io import loadmat
values = loadmat('node_slot.mat')
# 图像：values['data']；谱：values['x']、values['curve_1'] 等
```

此功能不写 MATLAB v7.3/HDF5；超出 v5 单变量限制时会报错，应改用 NPY。未进行多 GiB MAT 导出或外部 MATLAB 软件验收。

### TXT

一个 UTF-8 文件按变量顺序保存多个**具名数值块**。注释以 `#` 开头，块内为制表符分隔数字；向量单列、矩阵保持原行列。浮点使用 17 位有效数字，整数按十进制整数写出，不经过浮点转换。它不是把不同长度的数组强行拼成同一张表。

JSON 中每个变量记录 `txt_data_start_line`（从 0 开始）、`txt_rows`、`txt_columns`、原 `shape` / `dtype`。例如读取某一块：

```python
import io, json
import numpy as np
from pathlib import Path
info = json.loads(Path('node_slot.json').read_text(encoding='utf-8'))['arrays']['data']
lines = Path('node_slot.txt').read_text(encoding='utf-8').splitlines()
start, rows = info['txt_data_start_line'], info['txt_rows']
a = np.loadtxt(io.StringIO('\n'.join(lines[start:start + rows])), dtype=info['dtype'])
a = a.reshape(info['shape'])
```

### NPY

每个数组为独立真实 `.npy` 文件，使用 `allow_pickle=False`。图像主数组 `data`、谱图首条输入曲线 `curve_1`、对比图 `after` 分别优先用同名 `node_slot.npy`；其他数组使用 `node_slot__变量名.npy`。多曲线不会合并或丢弃，坐标不会因 NPY 不支持元数据而遗漏；不是更名为 NPY 的 NPZ。

JSON 的 `npy_primary_array` 指明主数组，`arrays[变量名].npy_file` 指明每个文件。数组按原 shape / dtype 读取：

```python
import numpy as np
a = np.load('node_slot.npy', allow_pickle=False)
```

### 用 NPY + JSON 复用 EELS / HAADF

解压后只需上传主 `.npy` 和同名 `.json`，无需上传 `__axis_*.npy` 等辅助文件。上传目录后，非采集规范命名可从手动组分别选 EELS 和 HAADF；也可直接使用导入块中各角色的上传按钮。改名不影响联动：EELS 和 HAADF 不必有相同的前缀或编号，JSON 改为不同文件名时手动指定即可。不要把 `__变量名.npy` 当作主数组。

联动 EELS（含拟合图的主谱、残差）、HAADF 与一维积分谱可复用。新版 JSON 的 `description.signal` 记录主数组的 `axes` 及同序 `calibrations`（`scale`、`offset`、`unit` 和有缺口时的 `indices`），随主数组还原，不猜测维序或物理标尺。例如 `(t,y,x,q,E)` 叠谱输出 `(y,x,q,E)`，回导后仍是 `(y,x,q,E)`，不会把 `q` 或空间轴猜成 `t`。旧版可识别的导出 JSON 若只有轴名没有标尺数值，仍能配对，导入会提示以通道/像素标尺使用；需物理标尺时用新版重新导出。只复用主数组，不会重建流程、合入 `background`、掩膜或把当前帧的 HAADF 变成逐帧堆栈，也不替代物理配准检查。

### JSON

Schema 为 `eels-figure-data-v1`，包含：图件 ID/名称、变量 shape/dtype/文件映射、曲线原名、坐标标签与可确认的单位、显示变换、节点参数、工作流、逐起点来源、样品、provenance、状态和警告。未声明的单位为 `null`，不猜测。JSON 中非有限元数据转为 `null`，但数值文件内的 NaN/Inf 原样保留。不会把可能含大数组的 `packet.meta` 塞入 JSON。

## 实现与检查

- `workbench/plotting.py`：绘图时保留独立、完整精度的数值；不引用整个父 cube，不将数组放入 UI state。仅导出图片时不额外保留数值数组。
- `workbench/figure_data_export.py`：三种格式、严格 JSON、来源与单图 ZIP。
- `GET /api/nodes/{node_id}/figures/{slot_id}/export?format=mat|txt|npy`：读取当前已提交图件，不要求 PPT 勾选。未知节点/图件返回 404，无效格式或无数值数据返回 400。
- 同一路径的 `format=png|svg` 直接返回当前已提交图件图片；即时下载不改变任何勾选。`PATCH /api/export/settings` 更新全局格式，`check-figure` 的 target=ppt/image/data 分别更新独立勾选；旧 API 不带 target 时保留旧行为。
- 数据 HTTP 与 Play 都先在会话临时目录构建完整 ZIP，失败/下载结束清理临时文件，API 返回 `Cache-Control: no-store`；不写项目结果、不改实验源文件。正常下载/失败清理已有测试；强杀进程仍不承诺清理。
- 自定义块用 `export_name` 指定短图名（如 `EELS` / `HAADF` / `能量漂移`），不重复块名、样品和位置。三个标准绘图 helper 自动支持数值导出；如需复用主信号，只有实际对应命名轴的主数组才在 `data_description` 声明 `signal`。自行创建、没有 `data_arrays` 的 `RenderedFigure` 不从图片反推数据，单图的数据按钮禁用（图片按钮不受影响），终点数值导出明确报错。

初版在 `tests.test_figure_data_export`、`tests.test_workflow_blocks`、`tests.test_http_workflow`、`tests.test_result_previews`、`tests.test_state_efficiency` 中执行 51 项，50 通过、1 项多 GiB HTTP 测试跳过；所选 9 项 Playwright 回归通过。初版一个新增 UI 测试因夹具未提供滑块失败，补齐夹具后复跑通过。

逐图控件改版复跑上述 5 个 Python 模块：54 项中 53 通过、1 项默认关闭的多 GiB HTTP 测试跳过。完整 `tests/test_layout.cjs` 当前 78 项通过，包含逐图布局/六种屏幕尺寸、图片/数据/PPT 独立勾选、两类即时下载、全局格式切换、失败回退、导航保持和先提交拟合窗；新增后端检查验证实际 PNG/SVG、数据文件、PPT 筛选、配方往返与快照。首次整文件 UI 检查为 77/78：既有异步拟合测试在请求进入队列后过早断言 HTTP 已到达，单独复跑通过；改为等待第三个实际路由到达、保留原请求数/草稿断言后，整文件复跑 78/78。JS 语法与 `git diff --check` 通过。

均为合成数据的软件检查；检查时工作区另有并行的空间处理/查看器修改，保留且未在本任务中改写。不构成实验验证，未宣称全项目测试或真实浏览器人工验收，未重启运行中的服务。
