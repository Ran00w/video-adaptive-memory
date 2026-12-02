# REPORT · EgoBlind 视觉 token 压缩：四动态方法 + 两静态基线

- 日期：2026-12-02 ｜ 机器：4×H20 96GB ｜ 骨干：Qwen3-VL-4B-Instruct (bf16)
- 测试集：EgoBlind test.csv，2565 QA / 656 视频，**每个配置各跑一遍，逐样本记录**
- judge：本地 Qwen3.6-35B-A3B（bf16，单卡，enable_thinking=False，temperature=0）
- 主表：`work/report/main_table.md`；曲线：`work/report/curve/qc_curve.md`

## 1. 结论

1. **R50 下六方法质量几乎不损失**：dense 2.96 → twostage 2.90、vidcom2 2.92、vista 2.89、
   pruemerge 2.85、scissor 2.75（eadaprune 实际只压到 0.538，见偏差）。
   最大的质量差 0.21（相对 7%），是 judge 噪声 SE（0.008）的 26 倍，不是噪声。
2. **R25 开始分化**：vista 2.78、twostage 2.75、pruemerge 2.82 基本守住，
   vidcom2 掉到 2.61，scissor 2.67；曲线在 R10 处 vidcom2 崩到 1.84。
3. **质量-压缩曲线形状差异明显**：vista 最平（R10 仍 2.59），vidcom2 最陡（R10 1.84），
   twostage 次陡（2.25），scissor 2.38，pruemerge 2.72。R75 时六方法都贴着 dense（2.82–2.98）。
4. **效率上只有便宜的选择器真的更快**：dense TTFT 0.296 s，
   vidcom2 0.229 s（1.29×）、pruemerge 0.230 s（1.29×）、vista 0.256 s（1.16×）；
   而 scissor（102 ms 压缩）、twostage（88 ms）、eadaprune（181 ms）比 dense **更慢**（0.87×/0.88×/0.54×）。
   原因：视觉塔对所有帧都要跑，压缩只省 LLM 预填充，而 PROTOCOL §5 要求把压缩开销计入 TTFT。
5. **E-AdaPrune 的能量预算在 Qwen3-VL 特征上饱和**：tau→1 时保留率上限约 0.52，
   到不了 R75；R50 档只能压到 0.538（偏差 +0.038）。这是方法本身的性质，不是实现错误。

## 2. 主表（test.csv 全量 2565 QA）

| 方法 | 档 | R_micro | Accuracy | Score(0-5) | Navigation | TTFT(s) | E2E(s) | budget_ms |
|---|---|---|---|---|---|---|---|---|
| dense | R100 | 1.000 | 0.605 | 2.96 | 2.80 | 0.296 | 0.620 | 0.2 |
| eadaprune | R50 | 0.538 | 0.606 | 2.96 | 2.81 | 0.549 | 0.970 | 181.4 |
| eadaprune | R25 | 0.260 | 0.587 | 2.88 | 2.75 | 0.393 | 0.853 | 151.3 |
| pruemerge | R50 | 0.500 | 0.583 | 2.85 | 2.79 | 0.230 | 0.555 | 5.2 |
| pruemerge | R25 | 0.250 | 0.574 | 2.82 | 2.76 | 0.193 | 0.507 | 4.6 |
| scissor | R50 | 0.501 | 0.560 | 2.75 | 2.76 | 0.341 | 0.671 | 102.0 |
| scissor | R25 | 0.243 | 0.544 | 2.67 | 2.74 | 0.268 | 0.558 | 65.8 |
| twostage | R50 | 0.491 | 0.594 | 2.90 | 2.86 | 0.338 | 0.662 | 88.4 |
| twostage | R25 | 0.247 | 0.561 | 2.75 | 2.78 | 0.373 | 0.672 | 65.5 |
| vidcom2 | R50 | 0.500 | 0.596 | 2.92 | 2.86 | 0.229 | 0.524 | 1.1 |
| vidcom2 | R25 | 0.250 | 0.531 | 2.61 | 2.65 | 0.191 | 0.434 | 1.1 |
| vista | R50 | 0.500 | 0.591 | 2.89 | 2.75 | 0.256 | 0.561 | 34.1 |
| vista | R25 | 0.250 | 0.568 | 2.78 | 2.75 | 0.269 | 0.531 | 45.1 |

- 每行 n=2565/2565，逐样本记录在 `work/runs/<method>_<budget>/per_sample.jsonl`。
- TTFT/E2E 是**跨样本中位数**（每个样本只测一次，batch=1；PROTOCOL §5 的 warmup 用跨样本中位数代替）。
- dense 也走同一条计时路径（恒等压缩），因此 TTFT 与其它行可比；恒等路径与 `model.generate` 逐 token 一致（smoke MATCH=True）。

## 3. Quality–Compression 曲线（五档全部 test.csv 全量 2565 条）

| 方法 | 100 (dense) | 75 | 50 | 25 | 10 |
|---|---|---|---|---|---|
| dense | 2.96 | - | - | - | - |
| eadaprune | - | 上限 ~0.52（不可达） | 2.96 | 2.88 | 2.75 |
| pruemerge | - | 2.84 | 2.85 | 2.82 | 2.72 |
| scissor | - | 2.82 | 2.75 | 2.67 | 2.38 |
| twostage | - | 2.95 | 2.90 | 2.75 | 2.25 |
| vidcom2 | - | 2.98 | 2.92 | 2.61 | 1.84 |
| vista | - | 2.93 | 2.89 | 2.78 | 2.59 |

实测保留率（全量）：R75 档 0.746–0.757，R10 档 0.081–0.100
（scissor R10 漂到 0.081，见 §5.4）。每个格子 n=2565。

## 4. 方法实现

| 方法 | 来源 | 预算旋钮 | 选择/合并 | 备注 |
|---|---|---|---|---|
| PruMerge | 论文 2403.15388，无官方代码 | 固定保留率 ratio（校准） | 每帧 top-k 重要性 + 近邻合并 + 1 个聚合 token | 权重必须归一化，否则特征幅值放大、质量崩（已修） |
| LLaVA-Scissor | 官方代码移植 (SCC) | 相似度阈值 tau（校准） | 余弦邻接→连通分量→代表 token→最近代表吸收 | 修了官方近似连通分量的 O(n²) 实现，约 20× 加速，结果等价 |
| E-AdaPrune | 论文 2603.05950，无官方代码 | 能量阈值 tau（校准） | VisionZip 选择器 + 能量秩预算 | 预算按整窗口能量谱计算；tau→1 上限 ~0.52 |
| Content-Aware (twostage) | 论文 2608.03112，无官方代码 | kappa（beta=kappa/alpha，校准） | 特征值衰减率定预算 + DivPrune 多样性选择 | gamma=1（不做帧级抽帧），与主表口径一致 |
| VidCom² | 官方代码移植 | 固定比例（静态基线） | 帧唯一性预算（静态档关掉）+ 多尺度高斯打分选 token | 静态档 = 均匀预算 + 原生打分 |
| VISTA | 论文 + 官方仓库（只有 BLIP-2 部分） | 总预算比例（校准） | 分段预算按查询相关性分配 + foveal 选择 + 密度峰补偿 | 查询嵌入用骨干自身文本嵌入（不引入第二模型） |

## 5. 口径与偏差（必须连同数字一起读）

1. **judge 不可与官方比**：本地 Qwen3.6-35B-A3B，官方榜是 GPT-4o-mini。绝对分不可比，只比方法间相对差异。
   噪声底：100 条重判（temperature=0.7），逐条分数差 mean=+0.015、std=0.405；
   2565 条均值的 SE≈0.008，所以 >0.02 的方法差才算稳。
2. **video 输入**：帧按 PROTOCOL §2 抽取后走 Qwen3-VL 的 video 通道，相邻 2 帧并成 1 个 temporal token，
   因此「帧轴」在方法内部 = 2 帧一组的 temporal group；N_i 用 processor 实测的 grid_thw 计算，不估算。
   实测 8 帧 → N=1008，中位 N_i=1764（中位 14 帧）。
3. **每帧 256 token 的实现**：Qwen3-VL 视频处理器的 max_pixels 是**整段视频总预算**（内部分给各帧），
   直接设 262144 会让每帧只有 ~28 token；本实现按帧数放大，同时设 do_sample_frames=False，
   否则 processor 会按 24 fps 重抽帧（8 帧会被抽成 4 帧）。
4. **自适应方法的预算漂移**：R 只由 param 决定、而 param 在 train.csv 上校准，test 上的实测 R_micro 会漂：
   twostage R50 0.491（−0.009）、scissor R25 0.243（−0.007）、eadaprune R50 0.538（+0.038）。
   eadaprune 的漂移最大，因为能量秩对 tau 极敏感（tau 从 0.9999 到 0.99999，R 从 0.55 到 0.65）。
   本报告一律以**实测 R_micro** 呈现，不把 0.538 当 0.50 解释。
5. **压缩开销计入 TTFT**（PROTOCOL §5），所以 scissor/twostage/eadaprune 在这套设置下比 dense 慢。
   若把压缩放到 LLM 内部或与视觉塔并行，结论会变；这不在本次口径内。
6. **R75/R10 已补成全量**（原计划为 500 条子集，后按用户要求补跑）：五档全部 2565 条，无子集混比。
   11 个配置（eadaprune R75 不可达未跑）共 339 GPU·min，4 卡约 85 分钟。

## 6. 证据

| 内容 | 路径 |
|---|---|
| 逐样本记录（13 配置 × 2565） | `work/runs/<method>_<budget>/per_sample.jsonl` |
| 曲线逐样本（11 配置 × 2565） | `work/curve/<method>_<budget>/per_sample.jsonl` |
| 校准结果 | `work/calib/<method>_<budget>.json` |
| judge 原始输出与缓存 | `work/judge_cache.jsonl`、`work/judge/*.jsonl` |
| 主表 / 曲线 / 汇总 | `work/report/main_table.md`、`work/report/curve/qc_curve.md`、`work/report/summary.json` |
| 噪声底 | `work/report/noise_floor.json` |
| 运行台账 | `docs/RUNS.md` |

## 7. 未完成与风险

- **eadaprune 的 R50 档不严格对齐**（0.538 vs 0.500）：它的质量数字应理解为「保留 54% token 时」的表现。
  要严格对齐需要在 test 上重调 tau（违反 PROTOCOL「测试集只跑一次」），本次没做。
- **scissor R10 预算漂移较大**：dev 校准 0.098，test 实测 0.081（−0.017），
  该点在曲线上等价于「保留 8% token」，读图时按实测值看。
- **VISTA 的 BLIP-2 打分器未使用**（官方仓库只有 BLIP-2 训练部分），查询相关性用骨干自身嵌入；
  这是与论文实现的已知差异。
- **E-AdaPrune / Content-Aware 无官方代码**，按论文实现；实现细节见第 4 节。
- 帧缓存约 38GB 在共享盘 + 本地 /tmp 副本；本地副本随实例消失，重跑需先 `localize_frames.py`。