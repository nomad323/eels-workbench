# Crop / Pooling 空间算子

用户要求：图像处理中增加裁剪和合并像素两个独立块。实现位于
`workbench/scratch_blocks/spatial_crop.py`、`workbench/scratch_blocks/spatial_pooling.py`，
通过 `workbench/blocks/__init__.py` 注册为 `geometry`，界面归入“图像处理”。

## 参数和科学口径

- 只处理命名空间轴 `x/y/z`，不猜维度、不裁切或积分 `E/q/t`。没有空间轴时不可追加。
- Crop：每轴 `*_start` / `*_stop` 为整数像素索引，范围左闭右开，终点 0 表示到末端；默认保留全域。
- Pooling：每轴 `*_factor` 为正整数，默认 1 保持该轴；可选 `pool_mode=sum`（默认，累加计数）或 `mean`。非重叠分组，未指定的轴保留。
- Pooling 非整除边界：`edge_policy=trim` 默认裁去末端余量并发出明确警告；`error` 拒绝执行。不填充假像素，不输出不均匀边缘采样。
- 缺测策略为严格传播：一个合并单元内任一像素在该通道非有限，输出该通道为 NaN。掩膜使用 `all`，仅完全覆盖才标为有效。不会将 NaN 当 0，也不会静默按不同有效像素数平均。
- HAADF 和背景使用与主数组一致的求和/平均方式；空间掩膜同步裁剪/合并。支持无 E、含 E、t 帧序列及 q 轴数据；HAADF 可为非 E/q 网格、非 E 网格或明确的空间平面。网格不匹配时拒绝，不能伪同步。
- Crop 标尺：`offset' = offset + start * scale`。
- Pooling 标尺：`offset' = offset + (factor-1)/2 * scale`，`scale' = factor * scale`，适用于负步长。
- 不修改上游数组或坐标。附带的旧积分谱、旧分区缓存和逐像素诊断不直接沿用到新网格；原结果仍在上游，需要时在新网格重新计算。保留来源、能量归零标志、HAADF 源标尺、既有警告及处理 provenance。
- 结果图只作一维轮廓/二维均值投影预览，不改变科学数组维度；显示不构成物理认可。

参数栏只显示输入中实际存在的空间轴，边界依据输入尺寸而不是裁剪后的输出。只有 z 扫描轴而无 x 时界面显示 x 别名，配方仍记录 z。

## 关联交互

- HAADF 位置图、局部谱/拟合窗：双击图或聚焦 SVG 后按 Enter 放大；继续使用同一个交互 SVG，拖点/拖窗和方向键仍生效。Esc 或“关闭放大”返回；同节点刷新保留放大与窗口草稿。
- 参数栏顶部固定工作状态。上传百分比来自 XHR upload progress；发送完成后的服务端暂存/校验以及匹配、导入、计算阶段显示不定进度，不冒称准确计算百分比。
- 双击树中的积木（键盘 F1）查看说明；不再在参数栏顶部占一段简介。
- 导入已改为单一“上传目录”主入口，直接上传目录内 JSON/NPY/DM4，按编号自动配对并缓存所有组等待以后批处理；不再选首文件，不显示唯一匹配提示。单文件从各角色补充；JSON 缺省允许 ch/px，新起点从“＋起点”添加。队列不自动执行，详见 `docs/directory_imports.md`。

大体积数据不先整卷提升或创建全卷布尔/显示副本；大结果使用已预留空间的磁盘映射。临时目录选择、内存/磁盘口径及同尺寸 HTTP 回归见 [`large_files.md`](large_files.md)。

## 检查入口

- `tests/test_spatial_blocks.py`：合成数据验证数组、同步附属数据、坐标、缺测、边缘、非法参数、命名轴顺序、配方重放和下游重算。
- `tests/test_layout.cjs`：交互放大/草稿保留、说明弹窗、固定顶部状态，以及目录多编号缓存、刷新恢复和单项上传。前端文件内容是 UI 夹具，不作解码证据。
- `tests/test_import_data.py`：129 同名组合的真实合成 NPY/DM4 解码及三种起始文件入口。

空间算子实现时的实际检查（后续目录导入检查见 `docs/directory_imports.md`）：

```bash
PLAYWRIGHT_MODULE=/home/agent/.npm/_npx/e41f203b7505f1fb/node_modules/playwright node --test tests/test_layout.cjs tests/test_workflow_geometry.cjs
.venv/bin/python -m unittest tests.test_spatial_blocks tests.test_block_categories tests.test_import_data tests.test_workflow_blocks tests.test_http_workflow tests.test_spectrum_preview tests.test_state_efficiency -v
```

前端 76 项、上述 Python 83 项通过；另检查三个受影响 JS 文件语法和 `git diff --check`。这是选定受影响检查，不是全套测试。上述均为合成回归，不代表已验证用户的实际 129 文件或测得 WSL 上传吞吐。没有重启现有工作台或处理实验数据。
