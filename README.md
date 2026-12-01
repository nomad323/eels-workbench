# STEM-EELS 积木工作台 (Scratch Tree & Pi Agent Workbench)

面向 **STEM-EELS / 4D-EELS + 同谱 HAADF** 的可扩展类 Scratch 分叉积木工作台。用统一的**命名语义轴数据包 (`DataPacket`)** 和**声明式积木树 (`workflow.json`)** 连接人类直觉交互、纯 NumPy 科学算子与受限 **Pi Coding Agent (`pi.dev`)**。

## 1. 本地一键启动（Windows / WSL / macOS / Linux）

```bash
pip install -r requirements.txt
python run.py --port 8765
```

浏览器打开 `http://127.0.0.1:8765` 即可使用。

## 2. 支持的三类统一原始数据命名规则

将实验文件放入 `sample_data/`（或在界面右上角直接点击 **上传数据**），系统自动按正则捆绑同名 `.json` 标尺与同尾号 `<ID>` 的同步 `HAADF`：
- `(Acquire|Sequence) Synchronized EELS <ID>.(npy|json|dm4)`
- `(Acquire|Sequence) Synchronized EELS Image <ID>.(npy|json|dm4)`
- `(Acquire|Sequence) Synchronized HAADF <ID>.(npy|json|dm4)`

若缺失 `.json`，系统自动优雅退化为通道/像素 (`ch` / `px`) 模式，不阻断下游积木。

## 3. 与本地 Pi Coding Agent (`pi.dev`) 联动

项目根目录已内置 `.pi/AGENTS.md` 与 `.pi/skills/eels-block-smith/SKILL.md`：
1. 在本目录打开终端运行 `pi`，Pi 会自动加载积木模具契约；
2. 在网页任意节点点击 **✨ 临时块工坊**，系统只向 Agent 发送 ~300 字节的 `Claim-Check` 摘要（绝不把原始三维大数组塞进上下文），在沙盒内完成契约干跑自检后，可一键**转正归档**并自动把新积木追加进 `.pi/skills/eels-block-smith/SKILL.md`；
3. 在画布顶部输入目标，可让 Agent 仅用已注册积木拼装整条 `workflow.json`，杜绝重复造轮子与无效验证。

## 4. 固定网格分页与批量大 PPT 累加规则

在任意积木产出的图件左上角勾选 `☑` 并指定 `PPT P1 / P2 ...`：
- 单页 1~9 张图自动套用死板可靠的固定网格：`1` 居中、`2` 并列、`3` 并列、`4` (2×2)、`5` (2+3)、`6` (3+3)、`7` (3+4)、`8` (4+4)、`9` (3×3)；
- 点击右下角 **批量运行同模态数据 → 累加生成大 PPTX**，自动遍历文件夹内所有同模态数据集，按完全一致的分页模板累加生成汇总 `.pptx`（同时支持导出可悬停读数的单文件交互式 `.html` 与无损矢量 `.svg` 包）。
