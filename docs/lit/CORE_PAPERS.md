# CORE_PAPERS · 五篇核心论文精读笔记

> 来源：`/data/workspace/video-paper/` 四篇 + VISTA（ACL 2026）。PDF 副本在 `papers/core/`，全文文本在 `refs/*.txt`。
> 每篇回答四个问题：**预算由谁定（how many）**、**选谁（which）**、**论文原设置**、**与本仓库复现的对照/风险**。
> 更新：2026-12-04

---

## 0. 一张表看清"预算信号 × 选择器"的解耦

| 方法 | 预算信号（how many） | 粒度 | 选择器（which） | 训练 | 论文骨干 |
|---|---|---|---|---|---|
| PruMerge (2403.15388) | CLS→patch 注意力的 IQR 离群点个数 | 图像/帧 | top 注意力 + key 相似度合并 | 否 | LLaVA-1.5, Video-LLaVA |
| LLaVA-Scissor (2506.21862) | 相似度阈值 τ 下的连通分量数 | 帧内 + 跨帧 | SCC 代表 token + 合并 | 否 | LLaVA-OV 0.5B/7B |
| E-AdaPrune (2603.05950) | 奇异值能量累计 ≥ τ 的最小秩 k* | 图像 | FastV / PDrop / VisionZip（插件） | 否 | Qwen2.5-VL-3B/7B, LLaVA 等 |
| **Content-Aware (2608.03112)** | **特征值谱指数衰减率 α，β=κ/α** | **整段视频** | DivPrune（多样性） | 否 | LLaVA-Video-7B, InternVL3, Qwen2.5-VL-7B |
| VISTA / Vista-LLM (ACL'26) | 查询-段相似度 softmax，base+bonus 分配到段 | 段/帧 | BLIP-2 Q-Former 选 foveal + DPC-KNN 补偿 | 打分器需训练 | LLaVA-OV, Qwen2.5-VL |

共同点：**都把"预算估计"和"token 选择"写成可解耦的两步**。2608.03112 和 E-AdaPrune 明确把自己定位为"预算器（budgeter）"，可接任意选择器。这正是实验方法图里 B 组「已有方法 + 动态预算」的理论依据。

---

## 1. Content-Aware Adaptive Token Pruning (arXiv 2608.03112v2) ★ 锚点论文

- 作者：Regmi, Chen, Zhang, Aly, Kim, Mao（Amazon）。arXiv v2 2026-10-25，未注明会议。
- **问题**：固定比例剪枝对冗余度不同的视频是一刀切的。Scissor 虽然能自适应，但连通分量会传递合并（链首尾语义不同也被合并），而且算得慢。
- **方法**（Alg. 1）：
  1. 第一阶段做帧级 DivPrune，保留 γ·N′ 帧（LLaVA-Video/InternVL 用 γ=0.5，**Qwen2.5-VL 用 γ=1**，即不做帧级剪枝）。
  2. 第二阶段对剩余 token 的**相关矩阵**用 `svd_lowrank` 取 top-K=32 个特征值，拟合 `log λ_n = log A − α n`。
  3. 保留率取 β=κ/α。κ 是全局旋钮，在小代表集上标定，使 β 的均值等于目标值。
  4. 用 DivPrune 选出 β·N 个 token。
- **结果**：LLaVA-Video-7B 上，VideoDC 10% 保留时 76.75 vs DivPrune 68.47（+8.3）；30% 时保留率实际分布为 30±6%。Qwen2.5-VL 上增益明显变小：VideoDC 10% 75.15 vs PruMerge 76.35（**PruMerge 反而更高**），VideoChatGPT 和 NextQA 与 DivPrune 基本持平。
- **消融**（Tab.4，LLaVA-Video）：自适应对比固定比例，30% 时 +1.4，15% 时 +5.0，10% 时 +7.5（VideoDC Acc）。**增益集中在激进压缩档**，30% 档几乎没有。
- **要警惕的地方**：
  - κ 的取值（Tab.6）在不同数据集和档位之间不单调（例如 LLaVA-Video NextQA 15% 用 0.074，30% 却只有 0.0185），等于**按数据集分别调 κ**。"一个全局旋钮"的说法因此打折扣。
  - Qwen2.5-VL 的 κ 随保留率*增大*而增大（0.009→0.0270），与其它骨干方向相反，论文没有解释。可能是表格错误，也可能是 Qwen 特征的谱形态不同。
  - 评测 judge 是 Claude 3.7，benchmark 以 caption 和开放 QA 为主。**caption 任务对信息覆盖最敏感，最容易显示出自适应的收益。**
  - 没有报告帧数短、内容单一的场景（如 EgoBlind 这类中位 14 帧的短片）。
- **与本仓库复现（`vainfer/budget.py::spectral_decay_alpha`）的对照**：
  - ⚠️ 论文说的是 token embeddings 的**相关矩阵**，复现直接对**未中心化的原始特征**做 SVD。未中心化时 λ₁ 主要由均值方向（DC 分量）贡献，α 会混入"平均特征范数 / 残差能量"这一与冗余度无关的量。建议做两个对照：(a) 中心化 + L2 归一化（cosine Gram）；(b) 中心化 + 按维标准化（Pearson）。然后比较 α 与"视频动态性"代理量（如帧间差）的秩相关。
  - Qwen 骨干上论文用 γ=1，与复现一致。
  - 复现结果（REPORT §2）：R50 2.90 / R25 2.75 / R10 2.25，与固定预算的 VISTA 相比没有优势。这和论文在 Qwen2.5-VL 上增益本就小的现象一致。

## 2. E-AdaPrune (arXiv 2603.05950v2)

- 作者：Jialuo He, Huangxun Chen（HKUST-GZ）。
- **方法**：对视觉特征矩阵 Z∈R^{n×d} 做 SVD，取累计能量 ≥τ 的最小秩作为 k*，再交给 FastV / PDrop / VisionZip 选 token。τ 提供的"质量–τ"曲线比"质量–k"曲线更平滑、更接近线性（Fig.4）。
- **结果**：Qwen2.5-VL-3B 在 SQA-I 上，简单样本少用 35.8% token、相对性能只降 0.52%；困难样本多用 52.5% token、相对性能升 1.94%。论文主要是**图像**基准。
- **关键结构性限制（解释了复现里"保留率上限约 0.52"）**：k* ≤ min(n, d)。视频把整窗 token 拼起来后 n ≫ d（Qwen3-VL-4B 的 LLM hidden 为 2560；视频 N_i 中位约 1764，长视频可达约 8k），秩的上限就是 d，再加上能量快速饱和，τ→1 时保留率也到不了 0.75。**这是方法从图像迁移到视频时的定义域问题，不是实现 bug。** 若想在视频上使用，需要按帧或按段分别计算再求和。
- 相关工作里提到的自适应方法：ATP-LLaVA（学习阈值）、VCM、VisionThink（用 RL 决定是否需要高分辨率）。

## 3. LLaVA-PruMerge (arXiv 2403.15388v6)

- 作者：Shang, Cai, Xu, Lee, Yan。最早的"自适应"视觉 token 削减方法之一（图像为主）。
- **方法**：CLS→patch 注意力呈稀疏分布，用 IQR 离群点检测决定保留个数（即自适应预算），再按 key 相似度把被剪 token 合并进保留 token。PruMerge+ 额外补充空间均匀采样的 token。
- **结果**：LLaVA-1.5 上约 4× 削减，性能相当（需要 LoRA 微调才能完全追平；training-free 版有一定下降）。
- **迁移问题**：Qwen-VL 的视觉塔没有 CLS token，复现时只能用替代的重要性度量。复现中 IQR 只保留约 2% 的 token，需乘约 29× 的 scale 才能对齐 R50，**此时"自适应"基本只剩每帧之间的相对形状**（REPORT §5.5）。

## 4. LLaVA-Scissor (arXiv 2506.21862v1)

- 作者：Boyuan Sun, Jiaxing Zhao, Xihan Wei, Qibin Hou（南开 / 通义）。代码：github.com/HumanMLLM/LLaVA-Scissor。
- **方法**：Semantic Connected Components。按相似度阈值 τ 建图，取连通分量作为语义区域，每个分量合成一个代表 token。先在帧内（空间）做一次，再跨帧（时间）做一次。token 数由内容决定（τ 固定时）。
- **结果**：LLaVA-OV 上在低保留率（5%/10%）时优于 FastV、VisionZip、DyCoke、PruneVid 等。
- **已知缺陷**（2608.03112 指出）：连通性具有传递性，长链两端语义可能不同却被合并；连通分量计算开销大。复现里已改为 O(n log n) 近似，仍需约 100ms。

## 5. Vista-LLM (ACL 2026 Long, pp.13171–13187)

- 作者：Zhenyu Li, Zuchao Li 等（武汉大学）。代码：github.com/lizhenyu-123/Vista-LLM。
- **方法**（三步，粗到细，全在 LLM 之前，因此兼容 FlashAttention）：
  1. **Query-Guided Dynamic Budgeting**：相邻帧均值特征的 cos 相似度 < τ 处切段；段原型与查询算 cos 相似度，softmax 得到 α_m；分配采用 base-plus-bonus：`B(S_m)=|S_m|·b_min + α_m(B_total − T·b_min)`。
  2. **Semantic Scout**：BLIP-2 Q-Former 的 cross-attn（head 上取 max、query 上求和）给每个 patch 打分，取 ⌊ρ·B_t⌋ 个 foveal token。
  3. **Structure-Aware Compensation**：剩余预算用 DPC-KNN 选结构锚点，被丢弃的 token 吸收进最近的锚点。
- **结果**：LLaVA-OV 上削减 90% visual token，平均保留 >98% 的性能。
- **自身消融的关键一句**："Static Allocation remains competitive on short-term tasks"，动态分配**只在长视频（LongVideoBench +1.72）上有明显收益**，平均相对精度从 99.5% 升到 100.3%。
  → **这与本仓库 EgoBlind（短视频、中位 14 帧）上"动态 ≈ 静态"的结论直接吻合**，是解释主结论的第一条文献依据。
- 复现差异：官方只放出了 BLIP-2 训练部分，复现用骨干自身的文本嵌入代替 Scout 打分器。

---

## 6. 由五篇论文推出的研究判断（供后续 idea 阶段用）

1. **"多少 token"信号目前都是视觉侧的无监督统计量**（注意力离群、连通分量、能量秩、谱衰减），**与问题无关**。VISTA 是唯一用了 query 的方法，但它只在段间分配预算，总量仍然固定。EgoBlind 的问题高度依赖意图（导航、读文字、找物体），预算信号与任务需求错位，可能是动态方法拿不到收益的根本原因。
2. **自适应的收益只在激进压缩（≤15%）和长视频或高方差输入上出现**（2608 Tab.4，VISTA 消融）。R50/R25 两个主档本来就处在收益最小的区间。若要做出正结果，应主攻 R10 及以下，并按"难样本 / 易样本"分层报告（E-AdaPrune 的做法）。
3. **TTFT 被视觉塔主导**：只在 LLM 之前压缩，省不下 ViT 的计算。真要加速，预算信号必须**便宜**（<几 ms），或者往前移到视觉塔内部或之前（帧级 / patch 级早停）。
4. **校准漂移**：所有"阈值 → 预算"的方法（τ、κ、IQR scale）都存在 dev→test 漂移（复现里为 ±0.02–0.04）。一个"保证平均预算"的分配器（例如按样本分数在 batch/窗口内做分位数归一，或用在线 PID 控制目标均值）本身就可以是一个贡献点。
