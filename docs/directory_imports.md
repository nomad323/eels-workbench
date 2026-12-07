# 极简目录导入与待批量缓存

## 当前交互

- 组合仍为 EELS / HAADF / EELS+HAADF。主入口只有“上传目录”，不再选择首文件，也不再有额外授权、手动首文件入口、两个勾选项或底部说明。
- 上传所选目录中所有 JSON/NPY/DM4 文件；忽略其他扩展名，保留目录内相对路径。不访问未选择的目录。
- 带编号的规范命名仍按相对父目录、文件名前缀、Acquire/Sequence 和采集编号分组。另按 `EELS` / `HAADF` + `.npy`、`.json` 或 `.dm4` 尾缀识别角色，忽略大小写；简写文件按同一相对父目录及角色前的样品前缀分组（去除末尾空格、`-`、`_`、`.`），不跨组混配。NPY 优先配同名 JSON；同组同角色数据和 JSON 各只有一个时，简写还可配对分隔符不同的标尺。DM4 使用内置标尺。
- 多个编号全部缓存于当前服务会话；仅显示一个紧凑的“当前编号”选择器和“已缓存 N 组，待批量处理”。选择编号只切换参数栏草稿，不解码数组、不创建树、不导出。
- NPY 缺少 JSON 默认允许按 ch/px 导入；DM4 始终使用内置标尺。科学数据包和缓存元数据仍保留无物理能量标尺的警告，要求物理能量的节点仍会拒绝通道标尺。
- 重名格式候选不静默偏好 NPY 或 DM4：缓存为 `needs_files`，对应角色下拉留空，不显示“未找到唯一匹配”等提示。
- 不符合任一自动规则，或分属不同简写前缀而不能自动配成对的数据，可通过同一目录的手动角色组选择。也可通过 EELS 数据 / EELS JSON / HAADF 数据 / HAADF JSON 各项独立上传，明确赋予所点角色；数据项只接受 NPY/DM4，JSON 项只接受 JSON。给数据选择角色后，在当前候选范围内自动带入同名 JSON，不要求采集命名；如果 JSON 也改了名，可在该角色手动选定。HAADF 与 EELS 的文件名彼此独立，是否能联动仍由数据网格决定。
- 点击“应用导入”只处理当前所选编号，默认替换当前导入起点；仅在空树时创建第一个起点。新增独立分支由“＋起点”完成，不再提供新起点勾选框。

## 后端契约

实现：`workbench/import_queue.py`、`workbench/server.py`、`static/js/import-ui.js`。

- `POST /api/imports/upload-directory`：multipart `files`（文件名为浏览器提供的相对路径）、`combination`。分块暂存，不读取 NPY/DM4 数组；返回目录队列。
- `GET /api/imports/queue?combination=paired`：当前会话的缓存组摘要。已缓存的目录索引复用，只有上传改变缓存或首次切换组合时重新匹配；不重复扫描不变的目录。
- 队列组有稳定的 `group_id`、编号、相对目录、文件选择、候选文件、完整性和警告。`status=waiting_batch` 只表示文件角色完整，不表示解码/科学有效性已通过；不完整组为 `needs_files`。
- 每组 `batch_status=pending`，队列声明 `execution_supported=false`。**未实现批处理执行器、批处理按钮或自动执行**。
- 缓存输入不注册进引擎的数据源列表，因此不会被现有 Play 的批量导出路径意外执行。只有明确“应用导入”才读取该组、注册来源并计算当前起点。
- `POST /api/imports/resolve`、`POST /api/imports/apply` 增加 `group_id`；单项上传沿用 `POST /api/upload-files`，可携带同一 `group_id` 补充当前组。
- HTTP 请求默认 `allow_uncalibrated=true`、`new_root=false`；兼容旧字段和严格调用者显式传 `allow_uncalibrated=false`。
- 路径只能来自本次上传的相对路径；拒绝绝对路径、盘符、反斜杠、`..`、空路径段和符号链接。已有同名不同内容拒绝覆盖；相同内容可重传。
- 文件存于服务会话临时目录，队列仅保留元数据，不预加载全部数组；刷新页面可从 bootstrap 恢复，正常关闭服务后与临时副本一同清理。不是长期历史数据库，也不写实验源目录、导入清单或自动线。
- 同名目录路径发生内容冲突时仍拒绝覆盖，用户需改用可区分的目录名称；不推断浏览器没有提供的 Windows 绝对路径。

## 回归入口

- `tests/test_import_queue.py`：多编号、简写尾缀、前缀/目录隔离、格式和标尺歧义、补充 JSON、相对路径验证、只读索引缓存、缺 JSON 默认/严格行为、生命周期与不执行批处理。
- `tests/test_http_workflow.py`：真实 multipart 目录上传、队列刷新、分组应用、单项补充、默认替换起点、路径攻击拒绝。
- `tests/test_layout.cjs`：极简控件、单项上传、多个编号全部上传缓存、刷新恢复、无唯一匹配提示、默认标志、＋起点和 DM4 索引。

本次实际检查：

```bash
PLAYWRIGHT_MODULE=/home/agent/.npm/_npx/e41f203b7505f1fb/node_modules/playwright node --test tests/test_layout.cjs tests/test_workflow_geometry.cjs
.venv/bin/python -m unittest tests.test_import_queue tests.test_import_data tests.test_http_workflow tests.test_multi_ingest tests.test_state_efficiency -v
```

前端 74 项、Python 48 项通过；受影响 JavaScript 语法检查及 `git diff --check` 通过。属于受影响检查，不是全套测试。测试数据均为合成数据；尚未运行用户实际目录或真正批处理，也没有重启现有工作台。
