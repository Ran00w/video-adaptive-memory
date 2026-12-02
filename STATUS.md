# STATUS · EgoBlind 视觉 token 压缩复现

- 更新：2026-12-02 ｜ 执行端：GPU 4×H20 96GB ｜ commit：cb00295 + 本地改动（见下）
- 阶段：**全量完成**。六方法 × R50/R25 + dense 各 2565 条，判分完成，主表与曲线已出。

## 结论

- R50：dense 2.96 → twostage 2.90 / vidcom2 2.92 / vista 2.89 / pruemerge 2.85 / scissor 2.75
  （eadaprune 实测 R=0.538，score 2.96）。
- R25：2.61–2.88；曲线在 R10 处分化，vidcom2 1.94、vista 2.66。
- 效率：只有便宜选择器比 dense 快（vidcom2/pruemerge 1.29×、vista 1.16×）；
  scissor/twostage/eadaprune 因为压缩开销（102/88/181 ms）比 dense 更慢。
- E-AdaPrune 能量预算上限 ~0.52，到不了 R75。

## 产物

| 内容 | 路径 |
|---|---|
| 主表 | `work/report/main_table.md` |
| 曲线 | `work/report/curve/qc_curve.md` |
| 逐样本 | `work/runs/*/per_sample.jsonl`（13 配置）、`work/curve/*/per_sample.jsonl`（12 配置）|
| 校准 | `work/calib/*.json`（24 个）|
| judge | `work/judge/all.jsonl`、`work/judge_cache.jsonl` |
| 报告 | `docs/REPORT.md` |
| 台账 | `docs/RUNS.md`、`docs/PLAN.md` |

## 代码改动（相对 base_commit）

- `vainfer/backbone.py`（新）：Qwen3-VL 视觉塔后压缩 + deepstack 同步 + 计时；恒等路径与 model.generate 逐 token 一致。
- `vainfer/frames.py`（新）：PROTOCOL §2 抽帧、缓存、缩放到 processor 目标尺寸。
- `vainfer/methods/factory.py`（新）：方法注册 + 快速 K_i 估计（校准用）。
- `vainfer/methods/scissor.py`：近似连通分量 O(n²)→O(n log n)（约 20× 加速，结果等价）。
- `vainfer/methods/pruemerge.py`：合并权重归一化（修复前 R50 score 1.48，修复后 2.85）。
- `vainfer/methods/vista.py`：修一个广播 bug。
- `scripts/`：smoke / make_frames / localize_frames / repair_frames / shrink_frames / calibrate / run_method / gpu_queue / judge / report。
- `scripts/verify.py`：manifest 路径按 `$SHARED_ROOT` 重映射。
- `env.sh`：CUDA_VISIBLE_DEVICES 默认 0,1,2,3。

## 失败项 / 已知偏差

- eadaprune R50 实测 R=0.538（校准集 0.4979）；原因见 REPORT §5.4，未在 test 上重调。
- 曲线五档已全部补齐为全量 2565 条（原 500 条子集版本已覆盖）。
- 少数视频解码报 h264 NAL 错误，已回退到上一帧；缺帧 qid 已重抽（2 例）。
- 曾因中断原地缓存重写产生截断 JPEG，已全量校验并重抽（修复脚本保留）。

## 下一步（若继续）

1. 若要与官方榜对齐：换 English GPT-4o-mini judge 重判（缓存结构已就绪，换 judge 即可）。
2. 若要压 R50 的预算漂移：在更大 dev 子集（如 1000 条）上重校准。
3. 若关心效率结论的鲁棒性：把压缩与视觉塔并行、或把选择器移到 GPU 上批处理。