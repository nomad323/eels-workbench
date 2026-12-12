# STEM-EELS Scratch Workbench — Rules for Pi Coding Agent

1. **禁止散装验证与重复造轮子**：处理 STEM-EELS / 4D-EELS 数据时，严禁在项目外编写一次性探索脚本或让三维浮点数组直接打印进终端上下文。
2. **后端处理、画布只播放**：处理明确的输入文件时按 `docs/backend_jobs.md` 使用 `scripts/pi-workflow.py experience`、`blocks` 和 `process`。不把检查网页、画布树或导入队列作为前置步骤；只有用户要求编辑现有树才操作共享流程。

   **先查现有积木库**：优先读取 `.pi/skills/eels-block-smith/SKILL.md` 中列出的已注册积木。如果现有积木组合即可满足用户需求，请仅输出或修改 `recipes/*.workflow.json`（声明式积木树）。
3. **造块严守单文件契约**：只有在确实缺少对应算子时，才在 `workbench/scratch_blocks/` 下按 `BLOCK_SPEC = BlockDefinition(...)` 模具编写新积木：
   - 严禁在积木内直接 `open()` 外部裸文件路径；所有输入必须来自上游 `DataPacket`；
   - 所有可调阈值、窗口、核宽度必须声明为 `ParamSpec`（区分 `tier="heavy"` 重算参数与 `tier="light"` 实时视图参数），严禁把经验常数写死在函数体内；
   - 空间变换必须同步变换 `pkt.haadf` 与 `pkt.masks`。
4. **AI 直觉参谋原则**：直觉判断节点只允许输出结构化推荐参数（写入 `pkt.advisor_hints`）与置信度 `confidence`，严禁直接修改 `pkt.data` 科学数组。
