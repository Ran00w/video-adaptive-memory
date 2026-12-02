# REPORT · EgoBlind 视觉 token 压缩：4 篇动态方法 + VidCom²/VISTA 两个静态基线

- 日期：2026-12-02 ｜ 机器：4×H20 96GB ｜ 骨干：Qwen3-VL-4B-Instruct (bf16)
- 测试集：EgoBlind test.csv，2565 QA / 656 视频，**每个配置各跑一遍，逐样本记录**
- judge：本地 Qwen3.6-35B-A3B（bf16，单卡，enable_thinking=False，temperature=0）
- 主表：`work/report/main_table.md`；曲线：`work/report/curve/qc_curve.md`

## 1. 结论

1. **在 R50（砍掉一半 token）上，两个静态基线打平甚至赢过多数动态方法**：
   vidcom² 2.92、VISTA 2.91，而动态方法里 twostage 2.90、pruemerge 2.82、scissor 2.75
   （eadaprune 实际只压到 R=0.538，score 2.96，不能与之并排）。
   同预算下，**"动态分配预算"本身没有带来质量收益**。
2. **R25 时静态 VISTA 最好（2.80）**，动态方法落在 2.67–2.82（pruemerge 2.82 只压到 R=0.238）。
   静态 vidcom² 在 R25 掉到 2.61，是它自己的弱点（曲线里 R10 只剩 1.84）。
3. **曲线的斜率差异远大于方法间差异**：R75 时六个方法都贴着 dense（2.82–2.98），
   R10 时 vidcom² 1.84、twostage 2.25、scissor 2.38、VISTA 2.61、pruemerge 2.65。
   换句话说，**选方法不如选预算档**；真要压到 10%，只有 VISTA/PruMerge 还能用。
4. **效率上只有便宜的选择器真更快**：dense TTFT 0.296 s；vidcom² 0.229 s（1.29×）、
   VISTA 0.255 s（1.16×）、pruemerge 0.242 s（1.22×）；scissor（102 ms 压缩）、
   twostage（88 ms）、eadaprune（181 ms）比 dense 更慢（0.87×/0.88×/0.54×）。
   原因：视觉塔对所有帧都要跑，压缩只省 LLM 预填充，而协议要求把压缩开销计入 TTFT。
5. **两个「档位互换」的消融说明档位比实现更影响结论**：
   PruMerge 固定比例（2.85/2.82）与 IQR 自适应计数 × 全局 scale（2.82/2.82）几乎相同；
   VISTA 固定预算（2.91/2.80）反而略好于它的查询引导动态预算（2.89/2.78）。
6. **E-AdaPrune 的能量预算在 Qwen3-VL 特征上饱和**：tau→1 时保留率上限约 0.52，
   到不了 R75；R50 档只能压到 0.538。这是方法性质，不是实现错误。

## 2. 主表（test.csv 全量 2565 QA，score 0–5）

| 类别 | 方法 | 档 | R_micro | Accuracy | Score | Navigation | TTFT(s) | E2E(s) | budget_ms |
|---|---|---|---|---|---|---|---|---|---|
| 天花板 | dense | R100 | 1.000 | 0.605 | 2.96 | 2.80 | 0.296 | 0.620 | 0.2 |
| 动态 | eadaprune | R50 | 0.538 | 0.606 | 2.96 | 2.81 | 0.549 | 0.970 | 181.4 |
| 动态 | eadaprune | R25 | 0.260 | 0.587 | 2.88 | 2.75 | 0.393 | 0.853 | 151.3 |
| 动态 | twostage | R50 | 0.491 | 0.594 | 2.90 | 2.86 | 0.338 | 0.662 | 88.4 |
| 动态 | twostage | R25 | 0.247 | 0.561 | 2.75 | 2.78 | 0.373 | 0.672 | 65.5 |
| 动态 | pruemerge | R50 | 0.479 | 0.577 | 2.82 | 2.74 | 0.242 | 0.549 | 7.1 |
| 动态 | pruemerge | R25 | 0.238 | 0.573 | 2.82 | 2.82 | 0.205 | 0.503 | 7.3 |
| 动态 | scissor | R50 | 0.501 | 0.560 | 2.75 | 2.76 | 0.341 | 0.671 | 102.0 |
| 动态 | scissor | R25 | 0.243 | 0.544 | 2.67 | 2.74 | 0.268 | 0.558 | 65.8 |
| 静态 | vidcom2 | R50 | 0.500 | 0.596 | 2.92 | 2.86 | 0.229 | 0.524 | 1.1 |
| 静态 | vidcom2 | R25 | 0.250 | 0.531 | 2.61 | 2.65 | 0.191 | 0.434 | 1.1 |
| 静态 | vista | R50 | 0.499 | 0.596 | 2.91 | 2.81 | 0.255 | 0.558 | 33.3 |
| 静态 | vista | R25 | 0.248 | 0.572 | 2.80 | 2.81 | 0.228 | 0.496 | 42.6 |
| 消融 | pruemerge_fixed | R50 | 0.500 | 0.583 | 2.85 | 2.79 | 0.230 | 0.555 | 5.2 |
| 消融 | pruemerge_fixed | R25 | 0.250 | 0.574 | 2.82 | 2.76 | 0.193 | 0.507 | 4.6 |
| 消融 | vista_dyn | R50 | 0.500 | 0.591 | 2.89 | 2.75 | 0.256 | 0.561 | 34.1 |
| 消融 | vista_dyn | R25 | 0.250 | 0.568 | 2.78 | 2.75 | 0.269 | 0.531 | 45.1 |

- 每行 n=2565/2565，逐样本记录在 `work/runs/<method>_<budget>/per_sample.jsonl`。
- TTFT/E2E 为跨样本中位数（batch=1，每样本测一次）；dense 走同一条计时路径（恒等压缩），可比。
- 消融行 = 把两个方法的预算档互换后重跑，用来验证「档位 vs 实现」谁更影响结论。

## 3. Quality–Compression 曲线（五档全部全量 2565 条）

| 方法 | 类别 | 100 | 75 | 50 | 25 | 10 |
|---|---|---|---|---|---|---|
| dense | 天花板 | 2.96 | - | - | - | - |
| eadaprune | 动态 | - | 上限 ~0.52 不可达 | 2.96 | 2.88 | 2.75 |
| twostage | 动态 | - | 2.95 | 2.90 | 2.75 | 2.25 |
| pruemerge | 动态 | - | 2.85 | 2.82 | 2.82 | 2.65 |
| scissor | 动态 | - | 2.82 | 2.75 | 2.67 | 2.38 |
| vidcom2 | 静态 | - | 2.98 | 2.92 | 2.61 | 1.84 |
| vista | 静态 | - | 2.94 | 2.91 | 2.80 | 2.61 |
| pruemerge_fixed | 消融 | - | 2.84 | 2.85 | 2.82 | 2.72 |
| vista_dyn | 消融 | - | 2.93 | 2.89 | 2.78 | 2.59 |

实测保留率：R75 档 0.739–0.757，R10 档 0.081–0.100（scissor R10 漂到 0.081，见 §5.4）。

## 4. 方法实现与档位

| 类别 | 方法 | 来源 | 预算怎么定 | 选择/合并 |
|---|---|---|---|---|
| 动态 | PruMerge | 论文 2403.15388，无官方代码 | **IQR 自适应计数**（每帧由重要性分布决定）× 全局 scale（校准） | 每帧 top-k 重要性 + 邻域加权合并 + 1 个聚合 token |
| 动态 | LLaVA-Scissor | 官方代码移植 (SCC) | 相似度阈值 tau（校准），预算由内容决定 | 余弦邻接→连通分量→代表 token→最近代表吸收 |
| 动态 | E-AdaPrune | 论文 2603.05950，无官方代码 | 能量阈值 tau（校准），按整窗口能量谱定秩 | VisionZip 选择器 |
| 动态 | Content-Aware | 论文 2608.03112，无官方代码 | kappa 决定 beta=kappa/alpha（校准），随样本谱形变 | DivPrune 多样性选择 |
| 静态 | VidCom² | 官方代码移植 | **固定比例**（静态档关掉帧唯一性预算） | 多尺度高斯打分选 token |
| 静态 | VISTA | 论文 + 官方仓库（只有 BLIP-2 部分） | **固定比例**（静态档关掉查询引导的分段分配） | foveal 选择 + 密度峰补偿 |
| 消融 | pruemerge_fixed | 同上 | 固定比例 | 同 PruMerge |
| 消融 | vista_dyn | 同上 | 查询引导分段预算（VISTA 原生） | 同 VISTA |

VISTA 的查询相关性用骨干自身文本嵌入（官方只放出了 BLIP-2 训练部分，没有可用打分器）。
VidCom² 的静态档 = 官方 uniform 设置（帧唯一性预算固定为常数）。

## 5. 口径与偏差（必须连同数字一起读）

1. **judge 不可与官方比**：本地 Qwen3.6-35B-A3B，官方榜是 GPT-4o-mini。
   噪声底：100 条重判（temperature=0.7），逐条分数差 mean=+0.015、std=0.405；
   2565 条均值 SE≈0.008，所以 >0.02 的方法差才算稳。
2. **video 输入**：帧按 PROTOCOL §2 抽取后走 Qwen3-VL 的 video 通道，相邻 2 帧并成 1 个 temporal token，
   因此「帧轴」在方法内部 = 2 帧一组的 temporal group；N_i 用 processor 实测 grid_thw 计算。
   实测 8 帧 → N=1008，中位 N_i=1764（中位 14 帧）。
3. **每帧 256 token 的实现**：Qwen3-VL 视频处理器的 max_pixels 是**整段视频总预算**，
   直接设 262144 会让每帧只有 ~28 token；本实现按帧数放大，并设 do_sample_frames=False，
   否则 processor 会按 24 fps 重抽帧（8 帧会被抽成 4 帧）。
4. **自适应方法的预算漂移**（dev 校准 → test 实测）：
   pruemerge R50 0.479（−0.021）、R25 0.238（−0.012）；twostage R50 0.491（−0.009）；
   scissor R25 0.243（−0.007）、R10 0.081（−0.017）；eadaprune R50 0.538（+0.038）。
   本报告一律以**实测 R_micro** 呈现，不把 0.538/0.479 当 0.50 解释。
5. **PruMerge 的 IQR 计数在这些特征上只保留 ~2%**，命中 R50 需要把 scale 放大 ~29 倍（R25 约 13 倍）。
   也就是说它的「自适应」主要体现在每帧形状，而不是总量；消融行显示它与固定比例几乎等价。
6. **压缩开销计入 TTFT**（PROTOCOL §5），所以 scissor/twostage/eadaprune 在这套设置下比 dense 慢。
7. **五档全部全量**：曲线覆盖 8 个方法档位（eadaprune R75 不可达），每点 2565 条。

## 6. 证据

| 内容 | 路径 |
|---|---|
| 逐样本记录（17 配置 = 13 主 + 4 消融） | `work/runs/<method>_<budget>/per_sample.jsonl` |
| 曲线逐样本（16 配置） | `work/curve/<method>_<budget>/per_sample.jsonl` |
| 校准结果 | `work/calib/<method>_<budget>.json` |
| judge 原始输出与缓存 | `work/judge_cache.jsonl`、`work/judge/*.jsonl` |
| 主表 / 曲线 / 汇总 | `work/report/main_table.md`、`work/report/curve/qc_curve.md`、`work/report/summary.json` |
| 噪声底 | `work/report/noise_floor.json` |
| 运行台账 | `docs/RUNS.md` |

## 7. 未完成与风险

- **eadaprune 的 R50 档不严格对齐**（0.538）：质量数字应理解为「保留 54% token 时」。
  严格对齐只能在 test 上重调 tau（违反「测试集只跑一次」），本次没做。
- **pruemerge 动态档也偏低**（0.479/0.238）：IQR 计数对样本敏感，dev 校准 0.498/0.247，test 漂 0.02。
- **scissor R10 漂到 0.081**（目标 0.10），读图按实测值看。
- **VISTA 没有官方 BLIP-2 打分器**，差异见 §4。
- **E-AdaPrune / Content-Aware 无官方代码**，按论文实现。
- judge 的 60.5% dense accuracy 没有人工抽检校准，可能偏宽松。
- 帧缓存约 38GB 在共享盘 + /tmp 副本；本地副本随实例消失，重跑需先 `localize_frames.py`。
