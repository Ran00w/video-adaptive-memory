# PROTOCOL — 公平比较的输入/预算/计时/评测契约（冻结版 v1.0，2026-12-01）

> 本文件是"公平"的操作定义。任何方法在这一层之下都必须走同一套输入构造、同一套预算换算、同一套计时与评测。
> 改动本文件 = 改动实验结论，必须升版本号并重跑全部方法。

## 1. 固定项（所有方法共享）

| 项 | 值 | 说明 |
|---|---|---|
| 骨干 | Qwen3-VL-4B-Instruct @ ebb281ec | 所有方法（含静态基线）都在同一骨干上 |
| 精度 | bf16，单卡 | 不做 4bit 量化；量化会改变 N_i 与延迟 |
| 解码 | greedy，max_new_tokens=128 | 生成答案必须短，否则 E2E 被解码主导 |
| 帧率/帧数 | past-only，1 fps，8 ≤ n ≤ 64 | 见 §2 |
| 每帧 token | ≤ 256 visual tokens/帧 | 见 §3 |
| 提示词 | EgoBlind 盲人辅助 (blind-specific) prompt，官方式样，全程同一份 | 见 docs/DATA_DICTIONARY.md §4 |
| 判定 | 本地 Qwen3.6-35B-A3B（@345d467b），官方 eval.py 的 prompt 原样，score∈[0,5] | 见 §6 |
| 主指标 | Micro 保留率 R_micro = ΣK_i / ΣN_i | 见 docs/evidence/experiment-plan.md |
| 预算档 | R50、R25（目标 R_micro） | 每档单独校准 |
| 计时 | TTFT、E2E，**含预算估计与压缩开销** | 见 §5 |

## 2. 输入构造（past-only）

EgoBlind 每条 QA 带 `start-time/s` t（提问时刻）。为模拟"盲人当下提问"，只允许看 `[0, t]` 的内容：

    n = clamp(ceil(t), 8, 64)                       # 1 fps，至少 8 帧，最多 64 帧
    f_k = (k + 0.5) * t / n,  k = 0..n-1             # 等间隔取帧中心，避免取到 t 之后

- t > 64 s 时退化为"整段均匀采样 ≤64 帧"，等效帧率 < 1 fps；这点必须在结果表里标注实际帧率分布。
- t < 8 s 时补到 8 帧（等效帧率 > 1 fps），避免极短片段下 token 数过小导致压缩率失真。
- **同一 qid 的所有方法必须读到逐比特相同的帧**：帧提取结果按 qid 缓存到 `$SHARED_CACHE/egoblind_frames/<qid>/`，缓存命中后不再解码视频。
- 帧格式：JPEG q=95，短边不缩放（缩放交给 processor 的 min/max_pixels）。

## 3. 每帧 token 上限

Qwen3-VL：patch=16，2×2 merge → 1 个 visual token 覆盖 32×32 像素。

    max_pixels = 256 * 32 * 32 = 262144     # 每帧 ≤256 visual token
    min_pixels = 4 * 32 * 32  = 4096

processor 侧用 `max_pixels` 限制，**不要**用固定 resize（固定 resize 会改变长宽比并引入与论文不一致的插值）。

N_i（未压缩 token 数）以 **processor 实际输出的 `grid_thw` 为准并逐条落盘**，不允许用 n×256 估算：
不同长宽比的帧 token 数不同（256 是上界）。

## 4. 预算与校准（R50 / R25）

1. 每个方法暴露一个单调标量 `param`（固定比例、能量阈值、衰减系数、片段相关阈值……）。
2. 在 **开发集 = `train.csv`（2746 QA / 673 视频）** 上用二分法校准 `param`，使 `R_micro` 落在目标值 ±0.005 内。
3. 校准结果写入 `work/calib/<method>_R50.json`（含 param、实测 R_micro、R_macro、样本数）。
4. **测试集 `test.csv`（2565 QA / 656 视频）只跑一次**，不再调参。若发现需要调参，回到 2 并重跑全部方法。
5. plug-in 组合（Vista+TwoStageBudget 等）只替换预算策略，选择器保持原生；预算策略的 `param` 同样按 (2) 校准。

## 5. 计时口径

- 计时只测**单样本、batch=1、warmup 3 次后取中位数**（GPU 时钟波动大，均值会被长尾污染）。
- T0 = processor 开始；T1 = 视觉编码完成；T2 = 压缩/选择完成（含 Vista 打分、SVD、聚类等）；T3 = 首 token；T4 = 末 token。
  - `budget_ms = T2 - T1`（预算估计 + 压缩开销，**必须计入**）
  - `ttft_ms = T3 - T0`（端到端首 token，含压缩）
  - `e2e_ms  = T4 - T0`
- 同时记录 `K_i`、`N_i`、`n_frames`、`peak_mem_GB`。
- 报告里"加速比"定义：`dense_e2e / method_e2e`（同一批样本、同一次运行）。

## 6. 判定（本地 judge，经用户确认）

- 模型：`Qwen/Qwen3.6-35B-A3B` @ `345d467b117d1fd5eda9b879a5988de9ae5f47a7`（用户 2026-12-01 指定）。它与骨干 Qwen3-VL-4B 同属 Qwen 家族但不同模型，仍满足"不与被评模型同源"。
- prompt：**逐字复制**官方 `annotations/eval.py` 的 system+user 文本，只把调用端从 OpenAI 换成本地推理。
- 输出解析：只接受 `{'pred': yes/no, 'score': 0-5}` 形式；解析失败记 -1 并计入失败率（>2% 视为 judge 不可用）。
- 缓存：`work/judge_cache.jsonl`，key = sha256(qid + pred)，重跑不重复打分。
- **显存约束**：bf16 权重 71.9 GB，需 ≥80 GB 单卡或 `device_map="auto"`（多卡 / CPU offload）。**不允许为了塞进小卡而量化 judge**——量化会改变判定边界，等于换了一个 judge。
- **已知偏差**：绝对分与 GPT-4o-mini 不可直接比，只能比方法间相对差异。报告必须写明这一点。
- 噪声底：随机抽 100 条样本，用同一 judge 重打一次（换 seed），报告分数差的均值/标准差；方法间差异小于噪声底时不下结论。

## 7. 统计与报告

- 主表：每方法 × 预算档（R50/R25），列 = `R_micro`、`R_macro`、EgoBlind score（Overall / Navigation）、TTFT、E2E、budget_ms。
- 辅表：Quality–Compression 曲线（R = 100/75/50/25/10%），同一批方法同一条曲线。
- 所有原始逐样本记录落 `work/runs/<run_id>/per_sample.jsonl`，含 qid、N_i、K_i、n_frames、pred、score、各段耗时。
- **禁止**只报聚合值：没有 per_sample.jsonl 的结果视为无效。

## 8. 方法与档位对照

| 方法 | A 块（原生） | B 块（plug-in 预算） | 备注 |
|---|---|---|---|
| TwoStage (PruMerge) | ✅ | Vista+TwoStageBudget | 两阶段：重要性选 token → 聚类合并 |
| Scissor | ✅（可选） | — | SCC 空间+时间两段 |
| E-AdaPrune | ✅ | Vista+E-AdaPruneBudget | 能量谱自适应预算 |
| ContentAware | ✅ | — | 相关性结构 → 谱衰减预算 |
| VidCom² | ✅（静态） | VidCom²+最优动态 Budget | 静态基线 |
| VISTA | ✅（静态） | — | 静态基线，自带 BLIP-2 打分器 |
