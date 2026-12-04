# LANDSCAPE · 视频 VLM 视觉 token 压缩与动态/自适应预算：领域综述

- 日期：2026-12-04 ｜ 覆盖：162 篇（核心 5 篇精读 + 157 篇检索，时间跨度 2022–2026-12，重点 2025–2026）
- 配套：`CORE_PAPERS.md`（五篇核心精读）、`PAPER_INDEX.md`（全表）、`references.bib`、`merged.json`（机器可读）
- 核验：161 篇通过 arXiv API 的 ID 与标题双重核验；Vista-LLM 用本地 ACL 2026 PDF 核验。关键结论已对照原摘要复核（§8 标 ✔ 的条目）。venue 和部分数字来自摘要；引用前请看原文。

---

## 0. 一页结论

1. **领域主线已经从"选哪些 token"转向"给多少 token、给到哪里"**。2025 年以前的方法（FastV、SparseVLM、VisionZip、DivPrune、PruneVid、DyCoke）基本都是固定预算下的选择器。2026 年的新工作大多在做**预算分配**。按分配的方向可以分成两类：
   - **样本内重分配**：总量固定，在帧、段、层之间重新分配。代表有 VidCom²、V-CAST、TimeTD、InfoMerge、GSTEP、MMG-Vid、TeQCo、Vista-LLM。
   - **样本间自适应**：每个样本的总量也随内容变化。代表有 PruMerge、Scissor、E-AdaPrune、**2608.03112**、AdaInfoSelector、DyMU、ET-Prune、AdaptToken。
2. **有证据的正结果几乎都来自"样本内重分配 + 长视频 / 稀疏证据"**。这类场景里 AdaAlloc 比等预算均匀采样最多高 10.5pp，AdaptToken 在 Qwen2.5-VL-7B 上平均高 6.7。"样本间"的训练无关启发式在短视频上的增益通常 ≤1 分，而且很少报告方差。2608.03112 在 LLaVA-Video 上的 +7 是例外，但它在 Qwen2.5-VL 上的增益明显缩小（见 CORE_PAPERS §1）。
3. **本仓库在 EgoBlind 上"同预算下动态 ≈ 静态"的结论，与 2026 年评测文献的主流发现一致**：
   - UniPruneBench：预算档位比方法更重要，随机选择基线很强。
   - VTC-Bench：简单下采样能打败多数方法。
   - 2611.25537：在 Qwen3-VL 上，query-agnostic 的覆盖型方法不输 query-aware 方法。
   - Vista-LLM 自己的消融：短视频上静态分配就有竞争力。
   - **但目前没有任何论文在视频上、等平均预算下系统比较"静态 vs 样本间动态"预算**（D 组检索确认了这一空白），也**没有任何论文在 EgoBlind 上做 token 压缩**（EgoBlind 约 30 篇引用中都没有）。这两点就是本项目可以占的空位。
4. **TTFT 的瓶颈在视觉编码器，不在 LLM**：
   - 2610.33688：LLM 阶段加速 3.49×，端到端 TTFT 只快 1.54×；在编码器里保留 40% 比在 projector 保留 10% 还快。
   - ESSENCE（Qwen3-VL）主张按**等 TTFT** 比较精度。
   - 本仓库测得 scissor、twostage、eadaprune 比 dense 还慢，与此完全一致。**"动态预算带来系统加速"这个命题必须把预算信号放到编码器之前或编码器内部才能成立。**
5. **Qwen-VL 系有特有的结构问题**：两帧合成一个 3D patch（temporal_patch_size=2）。帧间隔稀疏时一个 token 会混入两个场景（ESSENCE），而且 MRoPE 的 (t,h,w) 位置必须保留（V-CAST）。凡是在 LLaVA 系上验证的方法，移植到 Qwen3-VL 时都要重新审视。

---

## 1. 问题形式化（统一记号）

视频窗口 i 有 N_i 个视觉 token，进入 LLM 的有 K_i 个，保留率 R_i=K_i/N_i。实验协议主报 R_micro=ΣK/ΣN，附报 R_macro。

一个压缩器 = **预算器 B**（决定 K_i，以及它在帧、段、层上的分解 {K_{i,t}}） + **选择器 S**（在给定配额下选或合并哪些 token） + **位置**（编码器前 / 编码器内 / projector 后 / LLM 层内 / KV cache）。

"动态"可以发生在三个层级，文献里经常混用。**写论文时必须说清是哪一级**：

| 层级 | 定义 | 代表 | 等预算比较时的含义 |
|---|---|---|---|
| L1 样本内（intra-sample） | ΣK 固定，按帧、段分配 | VidCom², Vista-LLM, V-CAST, TimeTD, InfoMerge, GSTEP, MMG-Vid, TeQCo, FastVID | 天然满足 R_macro=R_micro=目标值，比较最公平 |
| L2 样本间（inter-sample） | K_i 随样本内容变化，只约束平均值 | PruMerge, Scissor, E-AdaPrune, 2608.03112, AdaInfoSelector, DyMU, ET-Prune, TimeChat-Online(DTD) | 要靠校准（κ/τ）对齐均值，存在 dev→test 漂移；R_micro≠R_macro |
| L3 层间（inter-layer） | 在 LLM 各层逐步削减、或按层自适应 | ZipVL, ATP-LLaVA, SparseVLM, PDrop, AdaSpark, SA-MoD, STAR-Pro | 需要定义"平均层预算"，与 pre-LLM 方法不可直接比较 |

本仓库的四个"动态方法"都属于 L2。两个静态基线里，VidCom² 和 VISTA 的原版其实是 L1，被本仓库按协议降成了"全固定"。这一点在报告里要明确写出来。

---

## 2. 分类体系（Taxonomy）

### 2.1 按"预算信号"分（how many）——本课题的主轴

| 信号族 | 原理 | 代表（ID） | 训练 | 成本 | 主要问题 |
|---|---|---|---|---|---|
| **谱 / 秩 / 能量** | 特征矩阵越低秩，冗余越大 | E-AdaPrune 2603.05950；**2608.03112**；AgilePruner 2603.01236(erank)；InfoMerge 2606.02161(谱熵)；EntropyPrune 2602.17196(决定"在哪层剪") | 否 | 低（低秩 SVD 约 1ms） | 与 query 无关；视频拼接后 n≫d 时秩饱和；中心化方式影响很大 |
| **信息论 / 率失真** | 在信息损失容忍度内逐步加入 token | AdaInfoSelector 2612.01154；StackTok 2609.16841；SERA 2612.01812；Memryoshka 2611.35456 | 否 | 中 | 容忍度仍是全局超参，同样有漂移 |
| **时间新颖度 / 帧变化** | 与历史差异越大，给的 token 越多 | TimeChat-Online(DTD) 2504.17343；TimeTD 2612.03269(Hellinger)；DynaTok 2605.19322(EMA)；V-CAST 2603.27650(曲率)；GSTEP 2608.03083；VidCom² 2505.14454；CodecSight 2604.06036 / 2610.12959（编解码器运动矢量） | 否 | 很低（可在 ViT 之前算） | **天然因果，适合 past-only**；但对自我中心视频的头部晃动敏感 |
| **相似度阈值 / 聚类数** | 阈值固定，token 数由内容决定 | Scissor 2506.21862；DyMU 2504.17040；CacheFlow 2511.13644；STTM 2507.07990 | 否 | 中–高 | 存在传递性合并问题，计算量较大 |
| **注意力分布** | 注意力质量累计阈值、IQR 离群点 | PruMerge 2403.15388；ZipVL 2410.08584；AdaSpark 2604.08077 | 否 | 低 | 注意力有位置偏置和 sink（§4），且与 FlashAttention 冲突 |
| **模型自身不确定性** | 先少给，输出熵或置信度低时再追加 | AdaptToken 2603.28696；EcoFrame 2608.03918；Confidence cascade 2604.12035；ET-Prune 2608.01979 | 否 | 高（多一次前向） | **唯一直接对齐"任务难度"的信号**；代价是额外前向，延迟可能增加 |
| **查询相关性 / 类型路由** | 问题决定全局还是局部、静态还是动态的配比 | Vista-LLM；AdaAlloc 2611.09092；DIG 2512.04000；Static-or-Dynamic 2504.21403；OmniDelta 2607.25669；Q-Frame 2506.22139 | 否 | 中 | 只用原始问题嵌入不可靠（2611.25537：低 8–16 点），需要做问题分解 |
| **学习型预算器** | 用门控、路由或 RL 预测 K | RUTA 2608.04132；ATP-LLaVA 2412.00447；VisionThink 2507.13348；AdaptVision 2512.03794；SCORE 2603.26365；EviSelect 2608.05780；Adaptive-VoCo 2512.18496；策略路由 2609.10346；AdaLLaVA 2503.10905 | 是 | 低（推理时） | 需要训练，泛化性未知；但上限最高（RUTA 用 4.2% token 保住 94.4% 性能） |
| **弹性表示**（提供可变 K，不负责选 K） | Matryoshka 嵌套 token | M3 2405.17430；MQT 2405.19315；TokenFLEX 2504.03154；PARCEL 2605.30126；VisionWeave 2610.07987 | 是 | — | 需要搭配一个外部预算器；M3 的 oracle 分析显示多数样本只需极少 token |

### 2.2 按"选择器"分（which）

- **重要性型**：FastV（LLM 第 2 层的文本→视觉注意力）、SparseVLM、PDrop、FitPrune、VisionZip（编码器 CLS）、FlowCut、HiPrune。
- **多样性 / 覆盖型**：DivPrune（Max-Min）、CDPruner（条件 DPP）、FLoC（设施选址）、DART（pivot 去重）。**2604.12035 发现覆盖型选择器最少丢掉"证据"，校准性也最好。**
- **合并型**：ToMe、PruMerge 合并、Scissor SCC、HoliTom、FlashVID（树合并）、STTM（四叉树）、ForestPrune、FastVID（DPC）。
- **视频时空型**：先分段再剪（FastVID、HoliTom、MMG-Vid、InfoMerge），或做帧间去重（DyCoke、FrameFusion、PruneVid、TimeChat-Online）。

### 2.3 按"位置"分（where）——决定了能不能真的加速

| 位置 | 代表 | 省的是什么 | Qwen3-VL 上的实际收益 |
|---|---|---|---|
| ViT 之前（像素 / 编解码器 / 帧级） | FlashGaze 2610.04225（四叉树，ViT 5.4×）、CoFiE 2609.03675、CodecSight、ESSENCE（编码前决定 grid） | 编码器 + LLM | **最大**。FlashGaze 在 Qwen3-VL-8B 上 ViT 快 5.4×、prefill 快 17× |
| ViT 内部 | EvoPrune 2603.03681、FlowCut、2610.33688 的"编码器轻剪" | 部分编码器 + LLM | 中 |
| projector 之后、LLM 之前（**本仓库所在位置**） | 绝大多数视频方法：VidCom², Vista, DivPrune, Scissor, FastVID, FlashVID, 2608.03112 | 只省 LLM | TTFT 收益受编码器占比限制（本仓库 ≤1.29×） |
| LLM 层内 | FastV, PDrop, SparseVLM, FrameFusion, HoliTom(inner) | LLM 的后几层 | 需要注意力矩阵，与 FlashAttention 冲突（2508.00367） |
| KV cache | InfiniPot-V, ReKV, StreamMem, StreamKV, MuKV, ReSQue, LiveVLM | 显存和解码阶段 | 对流式 / 长视频重要，对 TTFT 帮助有限 |

---

## 3. 研究脉络（叙述）

**第一阶段（2023–2024）：图像 VLM 的 token 冗余被发现。** ToMe 把 ViT 内的 token 合并做成即插即用。FastV（ECCV'24）指出 LLM 第 2 层之后一半的视觉 token 几乎不被关注。PruMerge 首次提出用 IQR 离群点"自适应决定个数"，但仍以 CLS 注意力为核心。同期出现的 M3、MQT 等弹性表示证明了"大多数图像只需极少 token"（M3 的 oracle 分析），这为后来的自适应预算提供了上限依据。这一阶段的方法几乎全是 L3（层内）或固定比例的 pre-LLM 方法。

**第二阶段（2024 末 – 2025）：视频专用压缩与"反思注意力"。** 视频的时间冗余催生了 DyCoke、PruneVid、FrameFusion、FastVID、HoliTom、VidCom²、LLaVA-Scissor、STTM 等方法，主战场是 LLaVA-OV 和 LLaVA-Video，在 10–25% 保留率下普遍能保住 95–99% 的性能。同时，一批批判性工作动摇了"注意力 = 重要性"的假设：
- "Are We Solving the Right Problem?"（ACL'25 Findings）发现很多注意力剪枝器不如随机。
- Feather the Throttle（ICCV'25）发现 FastV 的位置偏置。
- DART 主张"别找重要 token，去找重复 token"。
- DivPrune、CDPruner 让**多样性 / 覆盖**成为更稳健的选择准则。

E-AdaPrune 和 2608.03112 都把 DivPrune 一类方法当作"选择器"，只研究"给多少"，这一定位就来自这一阶段。

**第三阶段（2026）：预算分配成为主题，评测开始"去泡沫"。** 一方面，几乎所有新方法都在做分配：
- **样本内（L1）**：V-CAST（曲率）、TimeTD（新颖度）、InfoMerge（谱熵）、GSTEP（密度）、TeQCo（帧变化配额，Qwen3-VL）。
- **样本间（L2）**：E-AdaPrune（能量）、2608.03112（谱衰减）、AdaInfoSelector（率失真）、ET-Prune（证据不确定性）。
- **基于模型自信度**：AdaptToken、EcoFrame、Confidence cascade。
- **学习型**：RUTA、SCORE、EviSelect、AdaVSkip、SA-MoD。

另一方面，评测文献集中指出三个问题：
1. **多数基准对压缩不敏感**。VTC-Bench 发现下采样就能胜出；PAA-Bench 的 Random-Pass@k 显示大量题目随机剪也能答对。
2. **LLM 阶段的 FLOPs 或 token 数会高估端到端收益**。2610.33688 和 LiteFrame 2605.17260 指出瓶颈已经移到编码器。
3. **精度掩盖了证据丢失和置信度失真**。2612.01178 和 2604.12035 指出，证据被剪掉时模型依然自信地答错。

Qwen3-VL 成为新的主力骨干。ESSENCE 发现它的两帧 3D patch 会在稀疏采样下造成"双重曝光"；2611.25537 在 Qwen3-VL 上做了 21 种 pre-LLM 原则的受控比较，结论是"默认保证覆盖，只在紧预算、证据集中的任务上再加结构化相关性"。

**流式 / 自我中心分支。** VideoLLM-online、Flash-VStream、Dispider、ReKV、StreamingVLM、StreamMem、InfiniPot-V、TimeChat-Online、CoFiE 等工作把问题放进 past-only 的约束下：
- 问题出现之前只能用 query-agnostic 的信号（帧变化、相对历史的新颖度、固定内存上限）。
- 问题出现之后的检索和打分全部计入 TTFT。

EgoBlind（NeurIPS'25 D&B）正是这种时间戳受限的协议。GPT-4o 只得 59.3，人类为 87.4；Qwen2.5-VL-7B 为 45.5。论文还发现**问题时刻的单帧就已经很有竞争力**，即证据高度集中在最近的帧上。

---

## 4. 已知的"坑"与评测共识（写论文必须正面回应）

| # | 坑 | 证据 | 对本项目的要求 |
|---|---|---|---|
| P1 | 随机 / 均匀 / 下采样基线很强 | 2502.11501, UniPruneBench 2511.02650, VTC-Bench 2510.07143 | 主表加入 **uniform-stride 和 random** 两个同预算基线（PLAN §5 已有 uniform sanity，建议进主表） |
| P2 | 大量题目对压缩不敏感，均值掩盖差异 | VTC-Bench（过滤敏感题）、PAA-Bench（Random-Pass@k） | 在 EgoBlind 上按"dense 对 / R10 错"等方式切出**压缩敏感子集**，在子集上报告方法差 |
| P3 | 注意力重要性有位置偏置和 sink | 2412.13180, 2508.17807, 2604.23950, SToP 2604.20937 | 少依赖注意力；Qwen3-VL 的 deepstack 特征也要检查 sink |
| P4 | FLOPs/token ≠ 延迟；编码器主导 | 2610.33688, LiteFrame, FastVLM, ESSENCE | 报 **等 TTFT 精度**曲线；把预算开销计入 TTFT（协议已经这样做） |
| P5 | 注意力类方法与 FlashAttention 冲突 | 2508.00367 | 位置在 pre-LLM 的方法（本仓库全部）没有这个问题，可作为卖点 |
| P6 | 自适应预算的校准漂移 | 本仓库实测 ±0.02–0.04；2604.12035 用 conformal risk control | 自适应方法要报**预算分布**（均值 ± 方差，dev vs test），或者用有保证的分配器 |
| P7 | 精度之外：证据保留和置信度 | 2612.01178, 2604.12035 | 可加"与 dense 答案的一致率"作为辅助指标 |
| P8 | Qwen 两帧 3D patch 与 MRoPE | ESSENCE 2611.26933, V-CAST 2603.27650 | "帧"实际是 2 帧组成的 temporal group（REPORT §5.2 已写）；剪枝要保持 (t,h,w) 位置 |
| P9 | judge 差异 | EgoBlind 官方用 GPT-4o-mini（κ=0.73 与人一致），2608.03112 用 Claude 3.7 | 本地 Qwen3.6 judge 的分数不能与官方榜比较（REPORT 已声明） |

---

## 5. 与本仓库复现结果的对照解读

| 本仓库观察 | 文献解释 | 依据 |
|---|---|---|
| R50/R25 下静态 VidCom²/VISTA ≥ 动态方法 | 自适应的收益集中在 ≤15% 的激进档和长视频；EgoBlind 中位 14 帧、证据集中在最近帧 | 2608.03112 Tab.4；Vista-LLM 消融；EgoBlind 单帧发现 |
| R10 时 VidCom² 崩到 1.84，VISTA/PruMerge 还能维持 | （假设，待验证）静态档已关闭帧间预算，每帧固定 10%，而 token 级的"唯一性"打分倾向于保留离群 token，缺少空间覆盖。VISTA 的 DPC 补偿和 PruMerge 的合并保留了覆盖。可以检查 R10 下 VidCom² 保留 token 的空间分布 | 2604.12035（覆盖型选择器更少丢失证据）；2611.25537 |
| eadaprune 上限约 0.52 | 秩上限 min(n,d)=d=2560，加上能量饱和；这是从图像迁移到视频时的定义域问题 | E-AdaPrune Eq.6；Qwen3-VL-4B hidden=2560 |
| PruMerge 的 IQR 需要 ×29 放大 | 没有 CLS 时注意力分布不稀疏；"自适应"退化为每帧之间的相对形状 | PruMerge 原理；Qwen-VL 无 CLS |
| twostage（2608.03112）≈ 固定比例 | 论文在 Qwen2.5-VL 上的增益本来就小；复现对未中心化特征做 SVD，α 混入了均值方向 | CORE_PAPERS §1 |
| 动态方法 TTFT 比 dense 慢 | 压缩在编码器之后，只能省 LLM；预算估计和选择的开销 ≥ 省下的部分 | 2610.33688；ESSENCE；FlashGaze |
| 预算漂移 ±0.02–0.04 | 所有"阈值 → 个数"的方法共有的问题 | 2604.12035（CRC）；DyMU 离线校准 |

---

## 6. 研究空白与可做方向（供 /idea-creator 使用，未做新颖性核查）

1. **G1｜视频上"静态 vs 样本间动态"的系统性对照研究**（空白已确认）。
   - 核心问题："什么时候、什么样的样本间自适应才有用？"
   - 设计：等 R_micro；按视频动态性、问题类型、证据位置分层；区分 L1/L2；纳入随机和均匀基线；同时报告等 TTFT 精度。
   - 本仓库已有 17+16 个配置的逐样本记录，**可以零成本先做分层分析**（例如按 α 或帧变化量把样本分成五档，看各方法的差距是否随动态性单调变化）。
2. **G2｜因果（past-only）预算器**。问题出现前用帧新颖度做 L1 分配（TimeTD/DynaTok 风格，ViT 之前就能算），问题出现后再按不确定性追加证据（AdaptToken/EcoFrame/Confidence cascade 风格）。EgoBlind 的"最近帧最重要"提示还可以加一个**时间衰减先验**。目前没有工作在 EgoBlind 上这样做。
3. **G3｜编码器前的动态预算**。把预算信号从 projector 之后挪到像素或编解码器层面（帧差、运动矢量、FlashGaze 四叉树、ESSENCE 的 moment 化），**同时决定 ViT 处理多少帧和多少 grid**。只有这样，"动态 → 加速"才在 Qwen3-VL 上成立。可以直接回应 REPORT 里"只有便宜的选择器才真的更快"这一发现。
4. **G4｜有保证的预算对齐**。用 conformal / PID / 在线分位数归一，把任何自适应分数映射成"平均预算有保证"的 K_i，从根本上消除 dev→test 漂移。这一点可以作为 L2 方法的通用插件。（本仓库 STATUS 的"下一步 2"正好对应。）
5. **G5｜任务感知的样本间信号**。现有样本间信号都只看视觉统计量，与问题无关。EgoBlind 有六种问题类型（信息阅读、安全、导航……），信息阅读类需要高分辨率，导航类需要时间覆盖。可以借鉴 DIG、AdaAlloc 的"问题类型 → 策略"路由，或者 Static-or-Dynamic 的配比思路。
6. **G6｜修正谱信号本身**。中心化 / 白化后的相关谱、按帧计算的有效秩（避开 n≫d 的饱和）、deepstack 多层谱的一致性。成本低，可以作为 2608.03112 的"正确版本"消融。

---

## 7. 建议补充的基线（按优先级）

| 优先级 | 方法 | 理由 | 代码 / Qwen 支持 |
|---|---|---|---|
| P0 | **uniform-stride / random**（同预算） | 评测共识要求（P1） | 自写，1 小时 |
| P0 | **DivPrune 固定比例** | 2608.03112 的选择器本身，用来分离"预算器"与"选择器"的贡献 | 已有选择器 |
| P1 | **FlashVID**（ICLR'26 Oral） | 2026 年事实上的固定预算 SOTA，有 Qwen2.5-VL 实现 | 有代码 |
| P1 | **TimeTD / V-CAST / TeQCo** 中选一个 | 最强的 L1 样本内分配器；V-CAST、TeQCo 已在 Qwen3-VL 上验证 | V-CAST 有代码 |
| P1 | **AdaInfoSelector** | 与 2608.03112 最直接竞争的视频 L2 方法，有 Qwen3-VL 结果 | 摘要未给代码，需确认 |
| P2 | ESSENCE | Qwen3-VL、等 TTFT 评测、编码器前 | 有代码 |
| P2 | FastVID / HoliTom | NeurIPS'25 的标准强基线 | 有代码 |
| P2 | TimeChat-Online DTD | 流式、阈值自适应，与 past-only 协议最契合 | 有代码 |

---

## 8. 必读清单（已下载到 `papers/related/`，按阅读顺序）

| # | 论文 | 为什么读 | 已核摘要 |
|---|---|---|---|
| 1 | EgoBlind 2503.08221 | 基准本身：协议、题型、"单帧有竞争力" | ✔ |
| 2 | Rescuing Your Pruning 2610.33688 | 编码器主导 TTFT；在哪剪比剪多少更重要 | ✔ |
| 3 | Query-Aware vs Agnostic 2611.25537 | 同为 Qwen3-VL、pre-LLM 的 21 原则受控比较，是最接近本项目的方法论参照 | ✔ |
| 4 | ESSENCE 2611.26933 | Qwen 两帧 patch 问题；等 TTFT 评测范式 | ✔ |
| 5 | AdaInfoSelector 2612.01154 | 最直接的视频 L2 竞争者 | ✔ |
| 6 | AdaptToken 2603.28696 | 基于不确定性的全局分配 + 早停 | ✔ |
| 7 | Confidence under Pruning 2604.12035 | 覆盖型选择器的优势；用 CRC 给出有保证的样本级预算 | ✔ |
| 8 | AdaAlloc 2611.09092 | 动态分配取胜的反例（长视频，NeurIPS'26） | ✔ |
| 9 | TimeTD 2612.03269 | 因果新颖度做 L1 帧预算 | ✔ |
| 10 | V-CAST 2603.27650 / InfoMerge 2606.02161 | Qwen3-VL 上的 L1 分配；谱熵分段预算 | |
| 11 | FlashVID 2602.08024 / VidCom² 2505.14454 / DivPrune 2503.02175 | 基线原文 | |
| 12 | UniPruneBench 2511.02650 / PAA-Bench 2610.24740 / ET-Prune 2608.01979 / TimeChat-Online 2504.17343 | 评测方法与样本级预算 | |
