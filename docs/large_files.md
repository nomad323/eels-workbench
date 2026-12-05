# 大体积 4D-EELS：Pooling 断联、临时盘与验证

## 当前工作台：单向释放

交互服务和 Play 按输入边逐步消费结果，不再以全树事务快照保留旧映射。锁定存档后，若上传起点已释放，服务可回收自己创建的独占单文件暂存；目录待批队列、共享来源、外部原件不删，仍有映射引用时实际空间回收可能延后。预检为大映射、上传落盘副本和数值导出预留 256 MiB 余量；数据导出以未压缩量估算，MAT 计入额外暂存。预检不是配额：multipart 解析、其他进程、并发写入与系统临时空间仍需另行预算。下文的旧链路实测不是新版峰值承诺。

## 怎么运行

WSL 中在工作台目录运行 `TMPDIR=/var/tmp .venv/bin/python run.py`，然后重新上传并应用配对数据，再添加 Pooling。也可把 `TMPDIR` 指向**已存在、可写、有足够空间的磁盘目录**。后端代码不热更新；刷新浏览器不能替代重新启动进程，重启不会恢复上次会话的数组。不要把 `TMPDIR` 设在 `/dev/shm` 等内存盘。

- 未指定 `TMPDIR`/`TEMP`/`TMP` 时，Linux 优先用可写的 `/var/tmp`；其他平台沿用系统临时目录。在此次 WSL 上 `/tmp` 是 3.4 GiB 的 tmpfs，`/var/tmp` 是 ext4。可用 `df -hT /tmp /var/tmp` 自查，不应假定所有机器都如此。
- 单份 `40×100×130×1028` 的 float32 输入约 **1.99 GiB**。默认因子 1 仍产生独立的 **3.98 GiB float64 科学结果**，不是丢弃 q/E 的缩略图；改成 x/y 各 2 后结果约 **1.00 GiB**。事务提交前旧结果不能释放，否则不能回退。仅这个例子源暂存 + 新旧结果就约 7 GiB，建议临时盘至少预留 **10 GiB**；目录中的其他文件、同尺寸重算、背景、多分支和导出另算。上传解析期间还可能同时存在 multipart 暂存和已发布副本。

## 对齐结果的精度和存储

- **HAADF Align → EELS/ZLP Align**：float32 输入的主数组及 float32 背景，使用 float64 寻峰/插值，在每片计算完成后只舍入一次，直接写入 float32 结果。EELS/ZLP Align 的本谱与参考绑定模式一致。float64 输入仍保留原有精度；位移、物理坐标、NaN 支持和掩膜规则不变。
- 在 `40×100×512×1028` 未裁边的情况下，原始 float32 输入和两次 float32 对齐输出各约 **7.84 GiB**，共约 **23.53 GiB**（此前约 39.22 GiB）。这是三份主数组的存储预算，不是 RAM 峰值；重算、裁剪拷贝、伴随数组和导出另算。离线缓存模式中降维仍不释放上游缓存；积分、Pooling 和现有拟合等下游保留各自的精度契约，未分块的旧块仍可能需要整卷 float64 输入。
- float32 保存会带来舍入，不能与 float64 链路保证逐位相同。对小残差或弱信号敏感的分析应另做精度对照。

## 故障定位与改动

现场内核日志记录过 `Out of memory: Killed process … (python3)`。`Failed to fetch` 本身不是 OOM 的证据；这里另外用同尺寸合成输入定位到了旧 `WorkbenchEngine._evaluate` 对整卷执行 `np.asarray(..., dtype=float64)` 的 **3.98 GiB 单次分配**。之后的旧 Pooling 还需要全卷级结果、掩膜、`where` 和渲染临时量。未读取或改写用户的实验文件。

| 路径 | 当前行为 |
|---|---|
| `workbench/kernels/large_arrays.py` | 小数组在内存中；使用该分配器的独立数值结果达到 128 MiB 后，先预留临时盘空间再创建映射，以免稀疏文件写满触发 SIGBUS。文件随最后一个映射/视图释放；空间不足不回退到巨额堆分配。 |
| `workbench/{engine,packet,block_spec}.py`、`workbench/scratch_blocks/spatial_{pooling,crop}.py` | 只有支持原 dtype 分块取数的块才跳过全卷预提升；旧/自定义块保持 float64 输入。Pooling 用基本切片和 float64 求和，跨块完成整组后才做平均。严格传播 NaN/±Inf、同步 HAADF/背景/全覆盖掩膜；边缘策略及物理坐标不变。因子 1 直接复制并规整非有限值；大结果的紧凑预览和精确范围/支持率在写最终片时统计，不为状态再读两遍。旧配方的 Crop 先切再复制；处理块输出自动裁剪见 [空间算子](spatial_blocks.md)。 |
| `workbench/{server,import_data,blocks/ingest_blocks,kernels/npy_io}.py` | 会话与 multipart 落盘；NPY 及选定的实数 DM4 数据集均可按原 dtype 只读映射。DM4 使用 ncempy 的索引/尺度表，恢复单例维和命名能量轴，不猜标尺。连续行选择保留视图，乱序/重复行按原选择分块收集。打开积木抽屉复用引擎摘要。 |
| `workbench/blocks/`、`workbench/kernels/`、`workbench/{fit_windows,zlp_toolbox,vacuum_zlp}.py` | 积分、指引谱和显示投影分块累加和与实际计数；保留各路径原本不同的非有限值规则。行对齐的临时收集不再随整行 4D 体积增长。大的校能、背底/残差及诊断、区域端口、FFT/KK 数组可落盘；显示局部谱面不先展平整卷。真空模板按共同有限支持聚合，不缓存整份对齐后的真空体积。谱分区仍使用完整 SVD；Linux 上已知工作区估算超过可用内存时，明确拒绝并建议先用 Pooling 或选择较小输入，不偷换聚类算法。 |
| `workbench/{workflow_export,server}.py` | HTTP Play 仍完整重放并先验证、完成 ZIP，之后从会话临时文件发送，成功/发送中断/打包失败清理，不在 Python 堆保留整份 ZIP。Python 的原有 bytes 接口、文件选择、清单、PPT 和配方格式不变。 |

## 实测（合成数据，不是实验吞吐承诺）

WSL2，Python 3.14.4 / NumPy 2.5.5 / ncempy 1.17，单线程 BLAS，ext4 临时盘。下表为独立进程单次记录，计时包括实际节点计算、绘图和状态序列化，不含上传和建根。大源是带局部非零值和 Inf 的稀疏合成 NPY；读取、求和、预览和验证使用完整形状，未抽样估算。

| 合成 float32 形状 | 默认 Pooling（前 → 后） | 再改 2×2（前 → 后） | Python/NumPy 可追踪分配峰值（前 → 后） |
|---|---:|---:|---:|
| 8×20×65×1028 | 0.89 → 0.61 s | 0.61 → 0.56 s | 254.9 → 116.6 MiB |
| **40×100×130×1028**，导入后 `RLIMIT_DATA` 私有数据增长余量 512 MiB | 原实现 `MemoryError` → **5.36 s** | 原实现未到达 → **2.77 s** | 修复后 **14.3 MiB** |

512 MiB 是**额外私有数据**额度，不是进程 RSS 或文件映射上限；14.3 MiB 不含映射文件。大例修复后的进程峰值 RSS **4536 MiB**，含可回收的文件页、运行库、输入、输出与绘图，不能宣传为“只占 14 MiB 内存”。没有用无限制旧代码尝试触发第二次系统 OOM。

另用同尺寸合成 NPY + HAADF，通过临时本机 HTTP 服务**实际流式 multipart 上传 → 按组应用 → POST 添加默认 Pooling → PATCH 为 2×2 → 再读状态**，同样限制私有数据增长。验证返回形状 `20×50×130×1028`、图件、计数、同步 HAADF、缺测通道和服务存活。小型 HTTP 回归还强制磁盘空间失败，检查错误可读、添加事务回退、可继续操作及真实 ZIP 清理。

```bash
export TMPDIR=/var/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m tests.benchmark_spatial_pooling --reported-shape --heap-margin-mib 512
EELS_TEST_LARGE_HTTP=1 .venv/bin/python -m unittest tests.test_http_workflow.WorkflowHTTPTests.test_reported_shape_over_real_multipart_and_pooling
.venv/bin/python -m unittest tests.test_large_arrays tests.test_spatial_blocks -v
```

本次共运行 **177 项受影响 Python 检查**（含上述大 HTTP 用例、导入、科学内核、事务、显示与导出），不是全套浏览器或跨平台验收。`tests/test_large_arrays.py` 以很小的分片/映射阈值覆盖非连续轴、跨片合并、整数累加、Inf/NaN、仅被裁去边缘缺测、伴随数组、独立映射生命周期、磁盘失败、SVD 预检和旧积木精度。

**边界：**映射节省的是不可回收的大块堆内存，不消除磁盘带宽、地址空间、完整二维显示面的成本或缓存整条工作流的存储。完整 SVD 的预检是估计，不为其他进程并发分配提供保证。非线性逐谱求解、任意自定义块、PPT/HTML/选中图件和浏览器解码仍可能成为瓶颈。强制终止可能留下上传会话目录；不自动删除旧会话或原始数据。分块浮点相加顺序可能不同，不承诺逐位一致，也不以拟合速度代替物理验证。
