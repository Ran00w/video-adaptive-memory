# STATUS · EgoBlind 视觉 token 压缩复现

- 更新：2026-12-02 ｜ 执行端：GPU 4×H20 96GB ｜ commit：本地分支 gpu/video-adaptive-infer-20261202
- 阶段：**全量完成**（4 动态方法 + 2 静态基线 + 2 个档位消融；曲线五档全量）

## 结论

- **R50**：静态 vidcom² 2.92、VISTA 2.91；动态 twostage 2.90、pruemerge 2.82、scissor 2.75。
  同预算下动态分配预算没有带来质量收益。
- **R25**：静态 VISTA 2.80 最好；动态 2.67–2.82；vidcom² 掉到 2.61。
- **曲线**：R75 六方法都贴着 dense（2.82–2.98）；R10 时 vidcom² 1.84、VISTA 2.61、pruemerge 2.65。
- **效率**：vidcom² 1.29×、pruemerge 1.22×、VISTA 1.16×（相对 dense TTFT）；scissor/twostage/eadaprune 更慢。
- **消融**：PruMerge 固定比例 vs IQR 自适应几乎等价；VISTA 固定预算略优于查询引导动态预算。

## 产物

| 内容 | 路径 |
|---|---|
| 主表（17 行：天花板/动态/静态/消融） | `work/report/main_table.md` |
| 曲线（五档全量） | `work/report/curve/qc_curve.md` |
| 逐样本 | `work/runs/*/per_sample.jsonl`（17 配置）、`work/curve/*/per_sample.jsonl`（16 配置）|
| 校准 | `work/calib/*.json` |
| judge | `work/judge/all.jsonl`、`work/judge_cache.jsonl` |
| 报告 / 台账 / 计划 | `docs/REPORT.md`、`docs/RUNS.md`、`docs/PLAN.md` |

## 代码改动（相对 base_commit）

- `vainfer/backbone.py`（新）：视觉塔后压缩 + deepstack 同步 + 计时；恒等路径与 model.generate 逐 token 一致。
- `vainfer/frames.py`（新）：PROTOCOL §2 抽帧、缓存、缩放到 processor 目标尺寸。
- `vainfer/methods/factory.py`（新）：方法注册 + 静态/动态/消融档位 + 快速 K_i 估计。
- `vainfer/methods/pruemerge.py`：权重归一化；`adaptive=True` 时用 IQR 计数 × 可校准 scale。
- `vainfer/methods/vista.py`：`static_budget=True` 走 FixedBudget（协议静态档）；修广播 bug。
- `vainfer/methods/scissor.py`：近似连通分量 O(n²)→O(n log n)（约 20×，结果等价）。
- `scripts/`：smoke / make_frames / localize_frames / repair_frames / calibrate / run_method / gpu_queue / judge / report。
- `scripts/verify.py`：manifest 路径按 `$SHARED_ROOT` 重映射；`env.sh`：CUDA_VISIBLE_DEVICES 0,1,2,3。

## 已知偏差

- eadaprune R50 实测 R=0.538；pruemerge 动态档 0.479/0.238；scissor R10 0.081 —— 都是 dev→test 预算漂移，按实测值报告。
- 静态/动态档位互换过的两行保留为消融（pruemerge_fixed、vista_dyn）。
- 少数视频解码报 h264 NAL 错误，已有回退；2 例 qid 重抽。

## 下一步（若继续）

1. 与官方榜对齐：换 GPT-4o-mini judge 重判（缓存结构已就绪）。
2. 压预算漂移：在更大 dev 子集（1000 条）重校准，或改用「按样本自适应归一」的预算策略。
3. 效率结论：把压缩与视觉塔并行、或把选择器 GPU 批处理后再测 TTFT。
## 控制组实验（2026-12-04，E0–E5）

- **E1 随机预算**（同 DivPrune 选择器）：R50 随机 −0.016（持平）、R25 随机 −0.077（显著更差）；
  twostage 自适应 R25 比随机好 +0.052，但比固定差 −0.024（不显著）。
- **E2 反向信号**：−0.064 / −0.118，显著更差 → 信号有方向，但没有增量。
- **E3 帧间重分配**（总量固定）：R10 **+0.034 [+0.011, +0.057]** 显著；R50 +0.004 持平。
- **E4 中心化谱**：dev 上 CV=0.079 < 0.15 → 按 §10 跳过测试集（记录为"不可检验"）。
- **E5 拒答判 0**：分数整体下移 0.65–0.90，排序基本不变 → 结论稳健。
- 结论：**L0（给哪个样本多少 token）无效；L1（给哪一帧多少 token）在 R10 弱有效。**

产物：`work/runs2/`（9 配置 × 2565）、`work/judge2/all_ref0.jsonl`、`work/stats/{e0_control,e4_cv,dyn2_*}`、
`docs/lit/ANALYSIS_dynamic_vs_static.md §8`。

验证：`python3 scripts/verify.py --strict` → 44 OK / 1 WARN（mvbench 可选资源未落地）/ 0 FAIL。
