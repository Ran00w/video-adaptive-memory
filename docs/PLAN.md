# PLAN · 视觉 token 压缩六方法复现（GPU 端执行计划）

- 项目：video-adaptive-infer ｜ 执行端：GPU（4×H20 96GB）
- 日期：2026-12-01 ｜ 状态：进行中
- 契约来源：BRIEF.md（用户原话） > docs/PROTOCOL.md（公平性口径 v1.0） > 本文件

## 1. 目标

在单一骨干 Qwen3-VL-4B-Instruct 上，用同一套输入、同一套预算（R50/R25）、同一个本地 judge，
跑出四个动态方法（PruMerge、LLaVA-Scissor、E-AdaPrune、Content-Aware）与两个静态基线
（VidCom²、VISTA）的 EgoBlind 结果，并给出 dense 天花板。

## 2. 用户确认（2026-12-01，原话/近似原话）

| 问题 | 用户回答 |
|---|---|
| 输入模式 | video 输入（相邻 2 帧并成 1 个 temporal token，与官方 finetune/eval 一致） |
| 测试规模 | 全量 2565 QA × 6 方法 × 2 档 + dense |
| judge | 全量判分 + 缓存（单卡 bf16，不量化） |
| 交付 | 主表 + per_sample.jsonl + 报告 + Quality–Compression 曲线 |

## 3. 验收标准（开跑前冻结）

| # | 标准 | 判定方式 |
|---|---|---|
| A1 | 六个方法 × R50/R25 在 test.csv 2565 QA 上都有逐样本记录 | work/runs/<run_id>/per_sample.jsonl 行数 = 2565，字段完整 |
| A2 | 每档 R_micro 校准误差 ≤ 0.005 | work/calib/<method>_R50.json 的 `r_micro` 与目标差 |
| A3 | 主表列 = R_micro / R_macro / Accuracy / Score / Navigation / TTFT / E2E / budget_ms | work/report/main_table.md |
| A4 | dense 基线作为天花板，score 落在 30–70（EXPERIMENT_NOTES 的合理性区间） | work/runs/dense/per_sample.jsonl |
| A5 | Quality–Compression 曲线 R=100/75/50/25/10 | work/report/qc_curve.md（R75/R10 用固定 500 条子集，见 §6） |
| A6 | judge 解析失败率 ≤ 2% | judge 缓存里 score=-1 的占比 |
| A7 | judge 噪声底（100 条重判）与报告「偏差」一节 | work/report/noise_floor.json |

## 4. 失败与中止条件

- 单样本连续 3 次 OOM → 停该 run，记 RUNS.md，降到 R75 或减帧重试前先改 PLAN。
- 单条推理 > 60 s 或整体吞吐 < 3 样本/分钟/卡 → 停，查原因，不硬刷。
- 同一错误重试 3 次不通过 → 停，写 COORDINATION + 报告用户。
- dense score < 30 或 > 70 → 先查 prompt/帧/像素配置，不继续往下跑方法。
- judge 解析失败率 > 2% → 判 judge 不可用，先修 prompt，不出主表。

## 5. 单变量原则

- 参数档（R50/R25）只由各方法的标量 param 控制，其余配置逐字相同。
- 同一 qid 的所有方法读到逐字节相同的帧（缓存 $EGOBLIND_FRAMES/<qid>/）。
- 对照组：dense（不压缩）＋ uniform 选择器同预算（work/report 里作为 sanity，不进主表）。
- A/B 对照写死在 work/runs/<run_id>/meta.json：method、param、budget、commit、帧数、max_pixels、dtype。

## 6. 预算（显存 / 时间 / 磁盘）

| 项 | 上限 | 现状 |
|---|---|---|
| 显存 | 单卡 ≤ 90 GB | 骨干 bf16 约 9 GB + 激活；judge 72 GB 独占 1 卡 |
| 时间 | 方法全量 ≤ 12 h；judge ≤ 8 h | 4 卡并行：3 卡跑方法，1 卡判分 |
| 磁盘 | work/ ≤ 200 GB | 只存 jsonl 与缓存，不存 token 特征 |
| 曲线子集 | R75/R10 各 500 条固定子集（seed=0） | 全量五档 ≈ 7.7 万次推理，超预算 |

## 7. 技术口径（本机实测后确定，写进报告「实现细节」）

- 视频走 processor 的 video 通道，**关闭自动抽帧**（do_sample_frames=False），帧由 PROTOCOL §2 公式决定。
- max_pixels=262144 / min_pixels=4096 设在 processor.size 上（本版 transformers 用 size.longest_edge/shortest_edge，不认 content 里的 max_pixels）。
- 视觉塔输出（含 deepstack）在 projector 之后压缩：`proj @ feats` 或 `feats[keep]`，同一映射同时作用于 5 层 deepstack。
- 压缩后的序列按 VidCom2 官方做法重建：丢弃被剪 token 的 inputs_embeds / position_ids / attention_mask；
  mrope 位置沿用原 grid 位置，rope_delta = max(kept_pos)+1 − S'。
- 等价性自检：R=1.0（不压缩）时必须与 `model.generate(**inputs)` 输出逐 token 相同，否则不允许开长任务。

## 8. 复现命令

```bash
cd $PROJECT && source ./env.sh
python3 scripts/smoke.py                      # 等价性 + 单样本计时
python3 scripts/calibrate.py --split train --n 300
bash scripts/run_all.sh                       # 六方法 × 两档，4 卡分片
python3 scripts/judge.py --preds work/runs/*/per_sample.jsonl
python3 scripts/report.py
```

## 9. 已知偏差（报告必须写）

- judge 用本地 Qwen3.6-35B-A3B，绝对分与官方 GPT-4o-mini 不可比，只比方法间相对差异。
- video 输入把 2 帧并成 1 个 temporal token，故「帧」在方法内部 = 2 帧一组的 temporal group；N_i 以 grid_thw 实测为准。
- E-AdaPrune 与 Content-Aware 无官方代码，按论文实现；VISTA 只用其 BLIP-2 打分思路之外的 backbone 内嵌相似度。
- PruMerge 用固定保留率（ratio）替代 IQR 自适应计数，否则无法对齐 R50/R25。
