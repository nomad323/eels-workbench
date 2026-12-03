# 单图数值导出：MAT / TXT / NPY + JSON

## 使用

1. 选中节点，展开参数栏的 **PPT / 导出 · 页码**。
2. 找到目标图件，点击 **.mat + JSON**、**.txt + JSON** 或 **.npy + JSON**。
3. 浏览器下载 ZIP，内含该图对应数值和同名 `.json` 说明。无需添加终点，也无需勾选加入 PPT。

终点的格式选项也支持 **MAT / TXT / NPY + JSON**，可多选或与 PNG/PPTX 等混用。仍由 Play 执行，沿用终点独立图件选择、页码和 current/batch 范围；同一图选择多个数值格式时只附一份 JSON。增加终点或调整参数本身不写导出文件。

下载前等待已有参数写入，并提交待应用的拟合窗口和显示参数。失败时提示错误，不下载旧结果冒充成功。导出的是**节点图件**：只改变 HAADF 拖点位置的临时局部查看器不会改变节点导出图件；可在“节点导出图件预览”核对。

## 导出对象与科学边界

- 图像：`data` 为图件输入二维矩阵，行对应 `y`、列对应 `x`，原点在上方；`x` / `y` 为输入坐标，没有坐标时为从 0 开始的像素索引。`overlay_mask`（如有）保存同网格区域标签。asinh/symlog、色图和百分位色标不改变导出的 `data`。
- 谱图：`x` 与 `curve_1…N` 为完整图件输入，保留显示范围以外的输入值；`display_x` 与 `display_curve_1…N` 为实际绘制范围/单位、加权、归一化和堆叠偏移后的值，保持计算精度，不使用舍入的浏览器交互轨迹。曲线原名与变量名映射见 JSON `description.curves`。
- 对比图：分别保存 `before` / `after`，以及可选的 `shifts`（px）和 `shift_index`。
- 保留 NaN、Inf、负残差和原数组形状，不填零、不取绝对值、不裁负。NPY 还保留原 dtype。
- **不是整个上游三/四维数据包导出**。图件输入可能已经是局部切片、均值投影、积分、区域对比或显示外推；“未加显示权重”不等于“原始实验数组”，图件支持也不自动等于正式拟合有效域。需结合图名、参数、来源与警告复核，不构成物理或声子判定。

## 文件约定

### MAT

使用 SciPy MATLAB v5 数值变量，变量名与 JSON `arrays` 键相同；一维数组存为列向量，二维数组保持原行列顺序。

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

### JSON

Schema 为 `eels-figure-data-v1`，包含：图件 ID/名称、变量 shape/dtype/文件映射、曲线原名、坐标标签与可确认的单位、显示变换、节点参数、工作流、逐起点来源、样品、provenance、状态和警告。未声明的单位为 `null`，不猜测。JSON 中非有限元数据转为 `null`，但数值文件内的 NaN/Inf 原样保留。不会把可能含大数组的 `packet.meta` 塞入 JSON。

## 实现与检查

- `workbench/plotting.py`：绘图时保留独立、完整精度的数值；不引用整个父 cube，不将数组放入 UI state。仅导出图片时不额外保留数值数组。
- `workbench/figure_data_export.py`：三种格式、严格 JSON、来源与单图 ZIP。
- `GET /api/nodes/{node_id}/figures/{slot_id}/export?format=mat|txt|npy`：读取当前已提交图件，不要求 PPT 勾选。未知节点/图件返回 404，无效格式或无数值数据返回 400。
- HTTP 与 Play 都先在会话临时目录构建完整 ZIP，失败/下载结束清理临时文件，API 返回 `Cache-Control: no-store`；不写项目结果、不改实验源文件。正常下载/失败清理已有测试；强杀进程仍不承诺清理。
- 自定义块使用三个标准绘图 helper 即自动支持数值导出；自行创建、没有 `data_arrays` 的 `RenderedFigure` 不从图片反推数据，单图按钮禁用，终点数值导出明确报错。

本次执行了 `tests.test_figure_data_export`、`tests.test_workflow_blocks`、`tests.test_http_workflow`、`tests.test_result_previews`、`tests.test_state_efficiency`：51 项中 50 通过，1 项默认关闭的多 GiB HTTP 测试跳过。所选 9 项 Playwright 回归通过，包含三格式单图下载、参数/拟合窗先提交、失败恢复、PPT/终点兼容及相关布局。另通过 JS 语法和 `git diff --check`。先前一个新增 UI 测试因夹具未提供滑块失败，补齐夹具后复跑通过。均为合成数据的软件检查，不是实验验证，也未宣称全套测试或真实浏览器人工验收。
