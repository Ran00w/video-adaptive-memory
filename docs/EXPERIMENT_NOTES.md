# EXPERIMENT NOTES · 建议的做法与已知坑（可推翻）

> 这些是 CPU 侧的建议，不是命令。每条都写了代价，你可以换做法，只要结果能回答 BRIEF 的验收标准。
> 公平性的硬口径在 docs/PROTOCOL.md；这里只讲"怎么做省事"。

## 建议顺序与代价

| 步骤 | 建议做法 | 代价 / 不这么做的后果 |
|---|---|---|
| 1 抽帧 | 按 PROTOCOL §2 的公式抽帧并缓存到 $EGOBLIND_FRAMES/<qid>/ | 不缓存的话每个方法都要重新解码视频，六方法 × 2187 条 ≈ 6 倍解码时间 |
| 2 dense 基线 | 先跑不压缩的全量，拿到天花板与延迟参照 | 没有 dense 就无法判断"降了多少"，只能横向比方法 |
| 3 六方法 A 块 | 先 R50 再 R25；先 TwoStage/VidCom²（有官方代码）再 E-AdaPrune/ContentAware（按论文） | 反序会让你在无代码方法上耗掉大部分时间 |
| 4 校准 | 在 train.csv 上二分 param 命中 R_micro ±0.005 | 不校准直接跑，预算档对不齐，跨方法比较无效 |
| 5 测试集 | 每个 (方法, 档) 只跑一次，逐样本落盘 | 反复跑挑最好的一次，结果不可复现也不可比 |
| 6 judge | 预测全存完再批量判分，写缓存 | 边跑边判会被 judge 的 72GB 显存占住，挤掉主实验 |

## dense 基线的合理性检查

- 若 dense 的 EgoBlind score <30 或 >70，先别往下做：多半是 prompt、帧数或 max_pixels 配错。
- 参照量级：同规模 7B 级 VLM 在 EgoBlind 的官方榜在 45–58 之间（见 third_party/EgoBlind/README.md 的 Benchmarking 表）。

## per_sample.jsonl（建议字段，改了请记录）

~~~json
{"qid": "v_00923_1", "method": "twostage", "budget": "R50", "param": 0.5,
 "n_frames": 38, "N_i": 9344, "K_i": 4681, "R_micro_sample": 0.501,
 "pred": "...", "score": 4, "judge_pred": "yes",
 "t_encode_ms": 812.4, "t_compress_ms": 96.1, "t_first_token_ms": 1180.5,
 "t_e2e_ms": 1640.2, "peak_mem_gb": 21.7}
~~~

- N_i 用 processor 实际输出的 visual token 数（不是帧数 × 上限）；K_i 是压缩后真正进 LLM 的数量。
- 时间单位毫秒，单样本 batch=1，warmup 后取中位数。

## 资源不够时的降级选项（各有代价）

| 情况 | 选项 A | 选项 B | 说明 |
|---|---|---|---|
| 显存 <24GB | 帧上限 64→32、token/帧 256→128 | 换更小的骨干（需重做全部） | A 可接受但必须在报告里标注，N_i 分布会变 |
| 时间不够 | 先 R50 全量，R25 只跑 500 条子集 | 只跑有官方代码的四个方法 | 前者要在报告写抽样方式 |
| judge 太慢 | 先判 1000 条子集 | 全量排队过夜 | judge 不参与计时，慢不影响效率结论 |
| 测试集缺视频 | 用现有 525 个视频（2187 QA） | 等补齐再跑 | 缺样本只影响统计功效，不影响方法间可比性 |

## 无官方代码的两个方法，建议的对照方式

- E-AdaPrune：能量阈值 τ 与论文 eq.(6) 对齐；实现差异（特征归一化、rank 上界）要写出来。
- ContentAware：谱衰减率 α 的拟合窗口、top-K 的选择要写出来。
- 两者都需要在报告里标"按论文复现，非官方实现"，并给出你补的实现细节。
