# RUNS · 运行台账

一行一个 run。跑之前写「预期」，跑完写「实际」，差异要解释。

## 环境与进场

| 时间 | run | commit | 配置 | 命令 | 耗时 | 结果 | 结论 |
|---|---|---|---|---|---|---|---|
| 12-01 16:30 | env-check | cb00295 | 4×H20 / torch 2.13+cu130 / py3.12 | `verify.py --strict` | 45 s | 44 OK / 0 FAIL | 先修了 verify.py 写死备料机路径的问题 |
| 12-01 17:10 | selfcheck_gpu | cb00295 | 骨干 bf16 / 8 帧 | `selfcheck_gpu.py` | 20 s | GPU 可用 | 脚本读 image_grid_thw，本版返回 video_grid_thw |
| 12-01 22:20 | smoke | cb00295 | 8 帧 / 6 方法 | `smoke.py` | 12 min | MATCH=True | R=1.0 与 model.generate 逐 token 一致 |
| 12-01 23:40 | judge probe | cb00295 | 8 条 | `judge.py --limit 8` | 3 min | 解析失败 8/8 → 0/8 | 必须 enable_thinking=False |

## 帧缓存（PROTOCOL §2）

| 时间 | run | 配置 | 命令 | 耗时 | 结果 |
|---|---|---|---|---|---|
| 12-01 23:30 | frames(test) | 656 视频 / 2565 QA | `make_frames.py --split test --shards 4` | ~32 min | 2565 qid 就绪 |
| 12-02 00:20 | frames(train 200) | 校准子集 | `make_frames.py --split train --subset 200` | ~15 min | 200 qid 就绪 |
| 12-02 01:40 | localize(test) | 2565 qid → /tmp | `localize_frames.py` | 37 min | 1946 + 之前 619，2 例重抽 |
| 12-02 02:10 | localize(train) | 200 qid → /tmp | 同上 | 4 min | 197 qid（3 例由 calibrate 补抽） |

> 共享盘随机小文件读取约 1 MB/s/进程，是全场瓶颈；预缩放 + 本地副本把单样本预处理从 5.6 s 降到 ~0.2 s。

## 校准（开发集 train.csv，目标 ±0.005）

| 方法 | R50 param / 实测 | R25 param / 实测 | R75 | R10 |
|---|---|---|---|---|
| pruemerge | 0.49581 / 0.5000 | 0.24472 / 0.2499 | 0.74610 / 0.7501 | 0.09534 / 0.0992 |
| scissor | 0.83759 / 0.4985 | 0.78251 / 0.2493 | 0.88084 / 0.7678 | 0.69960 / 0.0983 |
| eadaprune | 0.99998 / 0.4979 | 0.99679 / 0.2485 | 上限 ~0.52（不可达 0.75） | 0.97100 / 0.1001 |
| twostage | 0.04816 / 0.4973 | 0.02421 / 0.2500 | 0.07321 / 0.7531 | 0.00855 / 0.0879 |
| vidcom2 | 0.49998 / 0.5000 | 0.24997 / 0.2500 | 0.75250 / 0.7525 | 0.09961 / 0.0996 |
| vista | 0.50002 / 0.5000 | 0.25003 / 0.2500 | 0.75078 / 0.7508 | 0.10026 / 0.1002 |

## 全量测试（test.csv 2565 QA，per_sample.jsonl 各 2565 行）

| 时间 | 配置 | 单样本耗时 | 实际 R_micro | 备注 |
|---|---|---|---|---|
| 12-02 03:00–05:30 | 6 方法 × R50/R25 + dense | 0.35–1.0 s | 0.243–0.538 | 4 卡并行，每卡一个配置；judge 与实验不同卡 |
| 12-02 04:50 | pruemerge 重跑（权重归一化后）| 0.5 s | 0.500/0.250 | 修复前 R50 score 1.48，修复后 2.85 |
| 12-02 06:00 | dense 重跑（同一计时路径）| 0.7 s | 1.000 | 原 dense 的 TTFT 混入解码，重跑以得到可比 TTFT |

## 曲线（全量 2565 条，2026-12-02 补跑）

11 个配置（pruemerge/scissor/twostage/vidcom2/vista × R75/R10 + eadaprune R10）各 2565 条，
共 463 GPU·min，4 卡约 2 h。eadaprune R75 不可达（能量准则上限 ~0.52），未跑，已在报告注明。
先前 500 条子集的版本已被覆盖（work/curve/*）。

## 判分（Qwen3.6-35B-A3B，bf16，单卡，enable_thinking=False，batch=8）

| run | 条数 | 耗时 | 解析失败 |
|---|---|---|---|
| all（主实验 + 曲线）| 11,201 unique | ~25 min | 0 |
| curve | 1,896 unique（1,712 命中缓存）| 3 min | 0 |
| noise（100 条，temperature=0.7）| 100 | 2 min | 0 |

噪声底：100 条重判，分数差 mean=+0.015，std=0.403（逐条）；2565 条均值差的 SE≈0.008。

## 环境变更记录

- 未安装任何包；未改 torch / CUDA / driver
- `env.sh`：CUDA_VISIBLE_DEVICES 默认 0 → 0,1,2,3
- `scripts/verify.py`：manifest 路径按 `$SHARED_ROOT` 重映射
- 骨干与 judge 权重复制到 /tmp/models 作本地缓存（源仍为 $SHARED_MODELS）
## 档位修正（2026-12-02 下午）

用户指出静态/动态档位搞反了：BRIEF 要求 4 篇论文为动态方法、VidCom² 与 VISTA 为静态基线（固定 budget），
而首轮把 PruMerge 跑成固定比例、VISTA 跑成查询引导动态。修正如下：

| 动作 | 内容 |
|---|---|
| 代码 | VISTA 增加 `static_budget`（FixedBudget）；PruMerge `adaptive=True` 时用 IQR 计数 × 可校准 scale |
| 重命名 | 旧的 `pruemerge_R*` → `pruemerge_fixed_R*`，旧的 `vista_R*` → `vista_dyn_R*`（保留为消融）|
| 重新校准 | pruemerge 动态 scale 28.9/13.4/57.9/5.0（R50/R25/R75/R10），vista 静态 0.499/0.248/0.749/0.098 |
| 重跑 | 主表 4 配置（pruemerge/vista × R50/R25）+ 曲线 4 配置（R75/R10），各 2565 条，共约 100 min |
| 判分 | 新增 1839 条，解析失败 0 |

注意：PruMerge 的 IQR 计数在这些特征上只保留 ~2%，命中 R50 需要 scale≈29。
## 控制组实验 E0–E5（2026-12-04，按 docs/EXPERIMENT_SPEC_dyn_budget.md）

| 项 | 配置 | 条数 | 结果 |
|---|---|---|---|
| E0 | 离线拟合（无 GPU） | — | 形状效应 ≤0.007；曲面凹（c2<0）→ 加方差略减分 |
| E1 | randbudget R50/R25 + divprune_fixed R50/R25 | 4×2565 | 随机 ≈ 固定（R50）／更差 −0.077（R25） |
| E2 | antisignal R50/R25 | 2×2565 | 反向显著更差 −0.064 / −0.118 |
| E3 | novelty_alloc R50/R10 + divprune_fixed R10 | 3×2565 | R10 +0.034 [+0.011,+0.057] 显著；R50 持平 |
| E4 | 仅 dev CV 预检 | 120 | CV=0.079 < 0.15 → 按 §10 跳过测试集 |
| E5 | 拒答判 0 重判 | 17,066 | 分数整体 −0.65~−0.90，排序基本不变 |

- 新结果目录：`work/runs2/`（9 配置）、`work/judge2/`；`work/runs`、`work/curve` 未改动。
- 校准（dev）：randbudget 0.510/0.254、antisignal 0.503/0.251、novelty 0.503/0.102、divprune_fixed 直接取 0.50/0.25/0.10。
- 判分：runs2 共 6,228 条唯一预测，解析失败 0。
- 修正：`NoveltyAllocBudget` 初始版本在逐帧裁剪后总量会掉（param=1.0 只到 0.50），已加余量再分配；修正后 R 精确等于 param。
- `verify.py`：`required=false` 的资源（mvbench）缺失改为 WARN；现在 44 OK / 1 WARN / 0 FAIL。
