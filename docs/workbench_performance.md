# 工作台性能审查：拟合、计算、预览及导出

后续对大 4D 输入的断联定位、Pooling、分块提升与预留临时盘等修改和实测见 [`large_files.md`](large_files.md)。下文保留前一轮基准及其当时的边界。

## 范围与约束

从可见入口检查目录导入、节点执行和缓存、各科学核、局部查看器、图件及 Play 导出。以本轮开始时的**实际工作树**为基线，包含此前已存在的只读 NPY 映射、ZLP Align 分块、相同替代窗去重等历史改动（替代窗功能现已按用户要求移除），不把它们计入本轮收益。未改 `DataPacket`、积木/配方 ID、选窗语义、导出布局或数据来源。未重新运行实验数据或操作现有服务。

| 路径 | 本轮处理 | 保留的口径 |
| --- | --- | --- |
| ExpPoly 2/3/4 | 同一能轴/窗口的完整正值支持谱共用一次多右端项 `polyfit`；设置、各窗及预测域只准备一次 | 每谱独立系数/幅度和误差。局部缺测、病态设计和异常数值范围回退逐谱；保留秩警告、失败原因和两套窗口诊断 |
| Toolbox Pearson、ZLP Power、Exp2、真空 WLS | 预备共享能轴/能窗/模板支持；普通配置在迭代中仅计算实际拟合通道，求解结束后才生成全轴背景 | 仍调用有界 SciPy 求解；未改变目标函数、初值、有限差分、最大评估数或模型支持域。真空 Voigt 仍用实际 padded FFT，不截断成局部卷积或假定额外实测支持 |
| Pooled Pearson、core-loss Power-law | 只在选窗内统计局部缩放；幂律拟合与外推用小块，绝对窗不再先算一遍无用的旧百分比回归 | 均谱形状加局部缩放（预拟合与正式同口径）、旧百分比配方、绝对窗口正值支持、负残差、边后负值比例不变；浮点归约不承诺与旧版逐位相同 |
| 傅里叶/KK、积分、对齐、分区 | Fourier-Log 按整谱小块 FFT；KK 分块构造同一主值核；按有效域归约、能窗按选中通道分块并缓存指引均谱；沿轴 warp 不再展平额外维；整数配准用重叠片，亚像素用分离坐标；分区去掉重复体积复制 | 保持 float64、全谱支持规则、配准目标/搜索、空间伴随数组和分区 SVD 算法。能窗成图按命名 E 轴取数 |
| 目录与局部查看器 | 目录扫描复用文件名集合；局部查看器复用同帧同色阶 HAADF PNG，前端保留相同图的 SVG 元素，只移动标记；RGBA 直接用 uint8 编码 | 不缓存原始数组副本；更换图像、帧索引或色阶必重新生成。API 返回字段不变，仍传完整预览图 |
| Play/导出 | 完整重放配方，但只编码实际选中的图和所需格式；清单/状态照常生成，已完成样品不随 ZIP 保持整套科学数组；不重新压缩 PNG 和 PPTX | 普通交互仍有 PNG/SVG；HTML 图像保留 PNG，交互谱线保留原轨迹；PPT 页码、图件、来源、失败/复核信息和 ZIP 内容组织不变 |

## 改动路径

- 科学核：`workbench/kernels/{toolbox_background,vacuum_background,fitting_kk,row_resampling,spatial}.py`。
- 积木与选窗：`workbench/{fit_windows,zlp_toolbox,vacuum_zlp}.py`，`workbench/blocks/{spectral,integrate,geometry,partition}_blocks.py`。
- 导入、预览与导出：`workbench/{import_queue,engine,spectrum_preview,plotting,workflow_export,server}.py`，`static/js/spectrum-view.js`。
- 回归与基准：`tests/test_performance_kernels.py`、`tests/test_toolbox_zlp.py`、`tests/test_result_previews.py`、`tests/test_layout.cjs`、`tests/benchmark_workbench.py`。

## 合成基准

用 `tests/benchmark_workbench.py`，Python 3.14.4、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2，`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`；前后各三次独立进程，取中位数。RSS 包含解释器、库、输入及输出，不是算子独占内存；不同案例不能相加。基线是本轮编辑前的代码副本，不等同于 Git HEAD。

| 案例 | 时间前 → 后 (s) | 峰值 RSS 前 → 后 (MiB) |
| --- | ---: | ---: |
| ExpPoly 4，6,144 × 261 | 1.914 → 0.121 | 218 → 206 |
| Toolbox Pearson，384 × 2,048 | 5.408 → 3.787 | 176 → 170 |
| Exp2，384 × 2,048 | 8.227 → 5.968 | 176 → 170 |
| ZLP Power，384 × 2,048 | 0.790 → 0.597 | 177 → 171 |
| 真空直接模板，256 × 2,048 | 1.032 → 0.771 | 176 → 171 |
| 真空 Voigt，同形状 | 2.598 → 2.179 | 176 → 172 |
| Core-loss Power-law，64 × 96 × 1,024 | 0.742 → 0.224 | 441 → 281 |
| Fourier-Log，同形状 | 2.309 → 0.864 | 1,336 → 239 |
| 有效支持降维，同形状 | 0.036 → 0.017 | 237 → 189 |
| 能窗积分，同形状 | 0.047 → 0.016 | 207 → 184 |
| 空间逐行 warp，同形状 | 0.074 → 0.059 | 234 → 233 |
| 二维配准，192 × 256 | 1.405 → 0.770 | 157 → 153 |
| KK 主值核准备，2,048 通道 | 0.138 → 0.081 | 212 → 181 |
| 同一 384 × 512 HAADF 帧内移动 40 次（服务端函数） | 2.782 → 0.084 | 169 → 156 |
| 5 个输出节点中选择 1 张 PNG，Play 全配方重放与打包 | 1.030 → 0.214 | 186 → 174 |

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m tests.benchmark_workbench fit-exppoly4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m tests.benchmark_workbench fourier
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m tests.benchmark_workbench export
```

这是合成数据的热点测量。拟合加速取决于缺测分布、窗宽和求解收敛；预览测量不含浏览器或 HTTP 传输；导出测量不是满选全部格式的多样品 PPT 成绩。用同一合成光栅与旧路径对拍，linear/asinh/log 的 PNG data URL 相同。回归用例覆盖逐谱标量对拍、病态回退、非连续轴、NaN/Inf、秩/失败诊断、有限 KK 公式、按格式出图以及真实 HTTP 中 Pearson 预拟合/提交曲线逐值一致。最终运行 **160 项受影响 Python 检查**（含真实本机 HTTP 和实际 PPT/PNG/SVG/HTML 导出）及 **15 项相关 Chromium 前端检查**，均通过；另通过 JavaScript 语法检查和 `git diff --check`。不是全套测试或实验数据验收。

## 仍有成本；没有宣称已达全局最优

- 非线性拟合仍主要耗在 SciPy 有界优化和雅可比的有限差分。没有为提速改成另一种求解器或把相邻谱强行共用参数；需要含难收敛和触边谱的数据才能对新的收敛/诊断策略作验收。
- 交互刷新仍包含 Matplotlib 绘图与完整图件状态，局部预览也仍发送 PNG；大树的端到端传输、浏览器解码和增量协议未测。批量 Play 仍持有要求交付的图件/PPT/ZIP，而非流式输出。
- 大输入仍有节点入口 float64 提升、有效 area 各自的稠密数组，以及谱分区的完整 SVD。未用降精度、缩小科研范围、随机低秩近似或跳过分支来换取速度。依赖的数据尺寸、内存压力与现场响应需在明确授权后用实际数据测量。
