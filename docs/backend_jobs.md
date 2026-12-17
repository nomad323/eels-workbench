# 后端任务：输入 → 配方 → 结果

Pi 默认调用后端，不看画布。工作台目录下用装有 `requirements.txt` 的 Python（例如 `.venv/bin/python`）运行：

```bash
python scripts/pi-workflow.py experience
python scripts/pi-workflow.py blocks eels_spatial_integrate
python scripts/pi-workflow.py process /项目/任务.json
```

`process` 每次创建独立引擎。原生 Pi 不需要浏览器、HTTP 服务或配对码；网页 RPC 的同一命令则委托当前后端运行，相同引擎函数发布只读的节点开始、完成/失败/停止状态。手动编辑树里的节点、参数、已发布结果不会被读入或替换。普通 shell 命令不伪装成积木播放。

振动 EELS 的正能损优先参考[正能翼工作流](positive_wing.md)：`recipes/positive-wing.workflow.json` 是待确认校零和窗口的配方，不是可直接处理任意数据的任务。目标 `band` 用于核对 q 选段，`wing` 用于扣底与顺序对照。

任务示例（假设输入确有 `x,E` 轴）：

```json
{
  "inputs": {"src": {"eels":"line.npy", "eels_json":"line.json"}},
  "recipe": {"nodes":[
    {"node_id":"src", "block_id":"ingest_synchronized"},
    {"node_id":"sum", "parent_id":"src", "block_id":"eels_spatial_integrate",
     "params":{"axes":["x"], "register_members":false, "agg_mode":"sum_valid"}}
  ]},
  "target":"sum",
  "exports":[{"slot":"integrated_eels_1d", "format":"png", "file":"line-sum.png"}]
}
```

- `recipe` 也可以是已有 `*.workflow.json` 路径。任务输入、配方和输出路径均相对于**任务文件**，不是浏览器或启动目录。
- 为每个起点 ID 明确绑定 `eels`、`haadf` 或两者及可选的 `eels_json`、`haadf_json`；一个起点的文件放在同一目录。只读指定文件，不扫描其他样品，不上传、复制原数据。只有明确接受无物理标尺时才加 `"allow_uncalibrated":true`。
- 执行 `target` 及其依赖，不运行无关分支。参数写在 `params`，先用 `blocks 块ID` 查名称、选项、单位和高级项。返回实际执行节点、目标指标、状态、警告和可用图槽；`exports` 可省略。要导出指定目标的图或数据，用 PNG/SVG 的对应扩展名，或 `npy`/`mat`/`txt` 的 `.zip`；输出目录要已存在，不能覆盖已有文件。
- 需要再次试窗时改任务配方参数，用新输出名重算。只在用户**明确要求操作现有共享树**时才用 `context`、`params`、`load` 等实时接口。工作台项目页面的缩放、选中项和播放状态不作为任何处理参数。
