# 实验方法（来自 /data/workspace/video-paper/实验方法/ 两张图，OCR 转录）

> 源文件：`6c818480c95ad6c10b53da22b5a11bca.png`（实验矩阵）、`bc3af36d25f4edb9226a908d5310909a.png`（比较协议）
> 转录方式：rapidocr-onnxruntime，2026-12-01。OCR 有排版噪声，语义已按上下文复原；**歧义处以图片为准**。

## 图 2：怎么做对比实验

三个研究问题：

1. 同等平均 Token 预算下，动态压缩是否比固定压缩表现更好？（核心有效性验证）
2. 随压缩强度增加，各方法性能如何下降？（Quality–Compression trade-off）
3. 动态压缩是否真的带来系统加速？（Quality–Latency trade-off，**需计入预算估计与压缩开销**）

### 统一压缩率定义

设第 i 个视频窗口原始有 N_i 个 visual tokens，最终进入 LLM 的有 K_i 个：

    R_macro = (1/M) * Σ_i (K_i / N_i)      每个窗口权重相同 → 平均样本保留率
    R_micro = (Σ_i K_i) / (Σ_i N_i)        每个原始 token 权重相同 → 总体 token 消耗

- R 是**保留率**（Retention Ratio），不是压缩掉的比例；C = 1 − R 才是压缩率。
- 例：R = 20% 意味着删除/合并了 80% 的 token。
- 主报 Micro，附报 Macro；沿用之前实验，保留原始输入长度。

## 图 1：实验矩阵

数据集 `EgoBlind (2,565 QA)` · 骨干 `Qwen3-VL-4B-Instruct` · `Past-only`

### A · Standalone 原生复现（完整原生压缩机制，不依赖 VISTA）

| 方法 | 备注 |
|---|---|
| Two-Stage | 即 LLaVA-PruMerge 的两阶段（重要性选 token → 聚类合并） |
| E-AdaPrune | 能量驱动自适应预算 |
| Scissor（可选） | 按适配成本决定是否执行 |

### B · Plug-in 动态增强（尽量只替换总预算，保留原选择机制）

| 组合 | 备注 |
|---|---|
| Vista + Two-Stage Budget | 静态方法保留选择机制，预算换成动态 |
| Vista + E-AdaPrune Budget | 同上 |
| VidCom² + 最优动态 Budget | 同上 |
| （附注） | 还有直接基于 backbone 做动态预算的变体 |

### 预算档与指标

- 预算：R50（目标保留 50%）、R25（目标保留 25%）；两档都需要"统一预算匹配"。
- 精度：EgoBlind GPT-score，报 Overall / Navigation。
- 效率：TTFT / E2E Latency，**包含预算估计与压缩开销**。
- 协议：Micro 主指标、Macro 辅助；开发集校准，测试集冻结参数。

### 核心验证与复用规则

- 核心问题：同等平均 Token 预算下，动态方法单独是否有效？加入 Vista/VidCom² 后能否进一步提高精度与效率？
- 已有 Vista、VidCom² 原生结果作为对照；**同栈、同输入、同 Judge**，已有结果符合协议则复用。
- Scissor 与第二增强对象按适配成本决定是否执行。
