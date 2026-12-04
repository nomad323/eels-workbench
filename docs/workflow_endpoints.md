# 纵向起点、右侧终点和精简抽屉

## Owner request and implemented presentation

- 多个独立起点及各自分支上下排列，起点卡片共享左列；处理链仍向右展开，树画布内滚动，不造成页面横向溢出。
- 工具栏 **＋终点** 直接创建右侧统一出口；仅无处理后继的分支末端块向其连入；比较块的主/附加输入也计入后继关系。多个终点同列上下排列，兼容原本独立的多份交付配置。
- 终点放在所有常规块、浮动比较块及其下游的右侧。收集线是较淡的只读连线，不是数值处理/数组拼接；需要新增步骤时使用源块的 + 或处理链连线。
- 普通块抽屉不再提供导出篮/输出分类，不显示“全部类别/全部选项”。默认进入一个具体可用分类。
- **图像处理**：原 geometry → integrate → partition 顺序平铺，不再分成三个分类。
- **背底扣除**：零峰 → 远端，同页纵向分段；不再提供独立零峰一级分类或全部混排。
- 物理量计算、AI 直觉参谋保留；起点选择器只列导入类型。工坊归档分类同时使用合并后的显示名。

## Terminal contract and backward compatibility

`export_sink` 是兼容旧配方的内部积木 ID，文件名也保留；界面名称为“终点”，入口为 `POST /api/endpoints` / `WorkbenchEngine.add_endpoint()`。旧通过 `/api/nodes` 添加及旧配方载入仍支持，不重写任何原配方。

终点的 DAG 直接输入动态收敛到各分支末端，祖先通过处理边间接依赖，排除其它终点，不能被处理块反向引用。连线精简不改变科学依赖；导出选择契约如下：

- 新终点 `selection_mode=per_figure`：各图的图片、数据、PPT 独立勾选，只导出勾选的类型；PPT 页码仅用于 PPT。全局 `export_settings` 默认图片 PNG、数据 NPY，在积木树工具栏的「导出设置」中统一选择；数据附 JSON。「导出流程图」只按当前图片格式单独下载树状图，不加入 Play。终点参数栏不再放格式/图件勾选，逐图控制也不在参数框或折叠区。
- `checked_figures` 继续保存 PPT 页码；`checked_exports` 保存逐图 image/data 勾选。新终点共享这组全树选择，文件名、current/batch 及固定 PPT 网格规则保留。`outputs.json.figure_formats` 披露实际逐图格式，避免数据勾选顺带生成图片/PPT。
- 旧配方明确的 `formats` / `figure_keys` 以 `selection_mode=legacy` 保留交付行为和失效引用，不改写原文件。显式使用新式逐图勾选或修改全局设置后，现有终点转用 `per_figure` 契约，不再用隐藏的旧图件列表限制新勾选；原字段仍保留在配方以供追溯。
- 树工具栏的全局 Play 按依赖顺序执行并发布当前样品的全树结果（含新 area 端口）。无终点时只更新画布；有终点时直接用本次结果导出，批量中的其它样品仍分别重放。终点的侧栏 ▶ 不会为了收集图件拉起整树，也不会导出。每张图旁另有“导出图片”“导出数据”即时按钮，无需终点/PPT 勾选，也不改变勾选。格式不写在按钮上，详见 [`figure_data_export.md`](figure_data_export.md)。
- 暂停/待配置处理节点不暂停整个全局终点。Play 仍披露选中图件缺失/暂停，完全没有可用图件仍拒绝。
- 删除一个生产者及其依赖处理链时，终点保留。旧逻辑 parent 若随分支删除，只在内存中重新锚定到存活主起点；终点 ID、设置、勾选与失效引用保留。删除主起点不偷偷取消剩余来源的固定绑定；若已无可随批量重放的主起点，批量导出明确拒绝，避免重复输出同一数据，当前样品范围仍可用。
- 树工具栏提供“删除选中”和“清空”。主起点也可经范围确认删除；最后一个来源被删时一并删除孤立终点。清空只删除内存图/缓存，不删数据或配方，不重建示例树。
- 新增分支、独立起点和动态 area 端口会更新末端输入；动态端口创建后先重新拓扑排序，再计算终点。终点不会造成数值数据合并，承载的数据包只是内部兼容接口，禁止其作为处理上游。

## Grouping contract

底层 category 键及算子不改，只在 catalog/state 增加 `category_group` / `category_section` 并更新显示标签：

| 底层键 | 界面组 | 内部展示 |
| --- | --- | --- |
| geometry / integrate / partition | 图像处理 | 对齐、积分、分区/对比依序平铺 |
| zlp | 背底扣除 | 零峰段 |
| spectral | 背底扣除 | 远端段 |
| physics | 物理量计算 | 原样 |
| advisor | AI 直觉参谋 | 原样 |
| ingest / output | 起点 / 终点 | 工具栏入口 |

原零峰引用角色的防呆仍按底层类别执行，不因合并展示而允许其参与背景拟合或物理量计算。科学核、NaN/有效支持、归一化、拟合窗口和数据标尺不修改。

## Paths and checks

- `static/js/app.js` / `static/styles/index.css`：纵向起点、终点组件、收集线、分类抽屉。
- `static/js/workflow-layout.js`：纯几何右侧终点列，包含所有浮动比较的占位；不改科学依赖。
- `workbench/engine.py`：全局终点 DAG、删除保护/重新锚定、动态端口顺序、状态/输入统计。
- `workbench/block_spec.py` / `scratch_blocks/export_sink.py`：显示分组及兼容终点定义。
- `workbench/server.py` / `workflow_export.py`：独立新增终点接口及保留的导出流。
- `tests/test_layout.cjs` / `test_workflow_geometry.cjs`：根节点上下、跨尺寸右侧出口、只读收集线、抽屉顺序/滚动/无全部入口、创建不导出、删除保留终点。
- `tests/test_workflow_blocks.py`：动态全输入、参数轻更新、旧配置/失效引用、区域暂停/恢复、删除后重放及实际图片导出。
- `tests/test_http_workflow.py`：真实新增终点 API、catalog 分组、PPT/PNG/SVG/HTML、配方/警告。

上述为 UI/API/临时合成数据的软件检查，不构成实验或物理验证。不安装依赖，不提交，不改原数据或来源项目。
