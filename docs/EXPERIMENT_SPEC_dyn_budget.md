# EXPERIMENT SPEC · 动态预算的"控制组"实验（给 GPU 执行 agent）

- 发起：2026-12-04（CPU 侧分析后）｜ 执行端：GPU（4×H20 96GB）｜ 协议基线：`docs/PROTOCOL.md` v1.0
- 背景：`docs/lit/ANALYSIS_dynamic_vs_static.md`（结论）、`docs/lit/LANDSCAPE.md`（文献）
- 目的：**判定"每样本自适应预算"在 EgoBlind 上到底有没有效应，并给出可发表的阴性/阳性结论。**

---

## 0. 一句话背景（执行前必读）

已有 33 个配置（`work/runs`、`work/curve`）显示：换预算策略（自适应 ↔ 固定）的质量差 **落在 judge 噪声内**（配对 SE 0.011–0.023，最小可检测效应 MDE 0.03–0.06 分），且自适应信号与"样本难度"的相关系数只有 0.02–0.08。

**但这个结论缺三个控制组**，缺了就无法区分「信号没用」与「每样本预算本身没用」：

1. **随机预算**（同均值、同方差）—— 最关键的缺失对照。
2. **反向信号**（故意给难样本少发 token）—— 证明信号有无方向性。
3. **视频内（L1）重分配**：总量固定，只在帧/段间重新分配 —— 文献里所有正结果都在这层，本仓库从未测过。

本规格书定义 **5 个实验（E0–E5）**，其中 **E0 不需要 GPU**，请先做。

---

## 1. 硬约束（不可改）

继承 `BRIEF.md` 用户约束，外加本次：

- 骨干 Qwen3-VL-4B-Instruct bf16，不量化；输入协议 1 fps / ≤64 帧 / ≤256 token/帧；max_pixels 不变。
- **不得修改** `work/runs/**`、`work/curve/**`（已有结果）、`docs/PROTOCOL.md`、`refs/`。
- 新结果一律写 **`work/runs2/<method>_<budget>/`**，judge 输出写 `work/judge2/`。
- 测试集**只跑一次**：`R_micro` 校准只能在 `--split train` 上做（`scripts/calibrate.py`），测试集上不调参。
- 新方法只能是 `vainfer/budget.py` 新增 `BudgetPolicy` + `vainfer/methods/factory.py` 注册，或在 `scripts/` 加后处理脚本；**不要改已有 policy 的默认行为**（否则旧结果失去可比性）。
- 每个 run 必须产 `per_sample.jsonl`（字段与现有一致）+ `meta.json`（含 commit、param、实测 R）。
- 提交前跑 `python3 scripts/verify.py --strict`，FAIL 就停。

---

## 2. 实验矩阵总览

| ID | 要回答的问题 | 新代码 | GPU 时间（估） | 优先级 |
|---|---|---|---|---|
| **E0** | 用现有数据，随机预算的效应是多少？（**先做，纯 CPU**） | `scripts/e0_offline_control.py` | 0 | **P0** |
| **E1** | 同选择器 + 随机每样本预算，与自适应/固定谁好？ | `RandomBudget` | 4.9 万次推理 ≈ 6 h | **P0** |
| **E2** | 反向信号是否比正常信号更差？（信号有无方向性） | `AntiSignalBudget` | ≈ 6 h | P1 |
| **E3** | 总量固定、帧间重分配（L1）是否胜过等分？ | `NoveltyAllocBudget` | ≈ 6 h | P1 |
| **E4** | 用中心化余弦谱重算 α（修正 2608.03112 的复现）后，自适应能否真正生效？ | `CenteredSpectralBudget` | ≈ 7.5 h（含校准） | P2 |
| **E5** | 拒答判 0 后结论是否变化？ | 无（只重判） | judge ≈ 2 h | **P0** |

> 全部 GPU 实验可用 `scripts/gpu_queue.sh` 分卡并行；建议 E1/E1-ctl 用 2 卡、E2、E3 各 1 卡，E4 放后。

---

## 3. E0 · 离线控制组（先做，不需要 GPU）

**问题**：不再跑任何推理，只用已有五档结果，估计"随机每样本预算"在 R50 附近的预期分数，从而给自适应预算一个**不依赖 judge 噪声**的上界估计。

**做法**（写 `scripts/e0_offline_control.py`）：

1. 对每个方法取 `R25 / R50 / R75` 三档的 `per_sample.jsonl`，按 qid 对齐。
2. 对每个 qid 计算 `(R_j, score_j)`，拟合该方法的**局部线性曲线** `score = a_m + b_m · R`（只用 3 个点，最小二乘；也报二次拟合作对照）。
3. 用 `pruemerge_R50` 的实测 per-sample `R_micro_sample` 分布作为"自适应预算分布" P_ada（mean 0.479，std 0.171）。
4. 生成"随机预算分布" P_rand（同均值、同 std，1000 次抽样）。
5. 两个估计量：
   - `E[score | P_rand] = a_m + b_m · E[R]`（因为线性，只依赖均值）；
   - `E[score | P_ada]` 同理 —— **若两者相等，说明"分配形状"在该区间不影响期望分数**，与 06 号结论一致，且不依赖 oracle 的噪声挑选。
6. 另报一个**非线性检验**：把 qid 按 `N_i` 和 `n_frames` 分 5 桶，在每桶内重算 `b_m`；若 `b_m` 在桶间符号或大小差异显著（bootstrap），说明"给某类样本更多 token"有局部价值，可作为 E3 的先验。

**验收**：`work/stats/e0_control.json` + 一段文字结论写进 `docs/lit/ANALYSIS_dynamic_vs_static.md` 的 §C5。

---

## 4. E1 · 随机每样本预算（核心对照）

### 4.1 代码

在 `vainfer/budget.py` 末尾新增：

```python
class RandomBudget(BudgetPolicy):
    """Control: per-sample retention drawn from a lognormal matched to
    mean = param and coefficient of variation = self.cv. Deterministic per input
    (seeded by a hash of the feature tensor) so resume/re-run is reproducible."""
    name = "random_budget"

    def __init__(self, param: float, cv: float = 0.35, seed: int = 0):
        super().__init__(param)
        self.cv = float(cv)
        self.seed = int(seed)

    def param_bounds(self):
        return (0.02, 1.0)

    def counts(self, tokens):
        import hashlib, math, random
        key = int(hashlib.md5(tokens.feats[:4].detach().cpu().numpy().tobytes()).hexdigest()[:8], 16)
        rng = random.Random(self.seed * 1000003 + key)
        sig = math.sqrt(math.log(1.0 + self.cv ** 2))       # 使 CV 精确匹配
        ln_mu = math.log(max(float(self.param), 1e-6)) - sig ** 2 / 2
        r = min(1.0, max(0.01, rng.lognormvariate(ln_mu, sig)))
        return split_total(int(round(r * tokens.n)), tokens)
```

> **自检**：抽 2000 个样本，实测 mean 应等于 `param` ±0.01，std/mean 应等于 `cv` ±0.01。
> **注意**：qid 当前不在 `tokens.meta` 里，所以用特征张量的哈希做种子（确定性、可续跑）。若希望严格按 qid 播种，可在 `Backbone.run()` 里加一句 `tokens.meta["qid"]=...`，但那会改主路径，非必要不做。

在 `vainfer/methods/factory.py` 的 `METHODS` 加 `"randbudget"`，`build()`：

```python
if name == "randbudget":
    from ..budget import RandomBudget
    from ..selectors import make_selector
    from .base import PolicyMethod
    return PolicyMethod(policy=RandomBudget(param, cv=0.35), operator=make_selector("divprune"),
                        name="randbudget", family="control (random budget)")
```

**关键点：选择器与 `twostage` 完全一致（DivPrune）**，这样"预算策略"是唯一变量，与 `twostage_R50` 形成严格对照。

### 4.2 运行

```bash
cd $PROJECT && source ./env.sh
# 1) dev 校准：让 R_micro ≈ 目标（RandomBudget 的 param 就是均值保留率，通常可直接用 0.50/0.25，不必校准，但要走一遍以记录）
python3 scripts/calibrate.py --method randbudget --budget R50 --split train --n 300 --device cuda:0
python3 scripts/calibrate.py --method randbudget --budget R25 --split train --n 300 --device cuda:0
# 2) 测试集全量（两档，两卡并行）
python3 scripts/run_method.py --method randbudget --budget R50 --device cuda:0 --out work/runs2/randbudget_R50 > logs/run2_randbudget_R50.log 2>&1 &
python3 scripts/run_method.py --method randbudget --budget R25 --device cuda:1 --out work/runs2/randbudget_R25 > logs/run2_randbudget_R25.log 2>&1 &
```

**额外一个"同选择器 + 固定预算"对照**：`twostage` 已有 `work/runs/twostage_R50`（DivPrune + 固定-ish 谱预算），若想更干净，再跑一个真正的 `FixedBudget + DivPrune`：

```python
# factory 里加：
if name == "divprune_fixed":
    from ..budget import FixedBudget
    from ..selectors import make_selector
    from .base import PolicyMethod
    return PolicyMethod(policy=FixedBudget(param), operator=make_selector("divprune"),
                        name="divprune_fixed", family="control (fixed budget)")
```

```bash
python3 scripts/run_method.py --method divprune_fixed --budget R50 --param 0.50 --device cuda:2 --out work/runs2/divprune_fixed_R50 > logs/run2_divprune_fixed_R50.log 2>&1
```

### 4.3 判读（写进 `docs/lit/ANALYSIS_dynamic_vs_static.md`）

三个方法（`randbudget`、`divprune_fixed`、`twostage`）在 R50 上各 2565 条，用配对 bootstrap（SE 预期 ≈0.02）：

| 结果 | 含义 | 对应结论 |
|---|---|---|
| `randbudget` ≈ `divprune_fixed` ≈ `twostage`（都在 ±0.05 内） | 预算分配形状完全无关 | **强阴性**：可直接写"每样本预算是错的问题" |
| `randbudget` < `divprune_fixed`，且 `twostage` ≈ `divprune_fixed` | 随机分配反而更差 → 谱信号有一点方向性，但不足以带来收益 | 中性：信号弱正 |
| `twostage` > `randbudget` 且 > `divprune_fixed`（≥0.08） | 谱自适应确实有正效应 | **阳性**：值得深挖，转 E4 修 α |

**MDE 参考**：SE≈0.02 → 0.05–0.06 以上的差才算稳。

---

## 5. E2 · 反向信号（诊断"信号有没有信息"）

**做法**：用 PruMerge 的 IQR 计数作为"正常信号"，取其**反向**（给 IQR 高、也就是冗余度低的样本更少 token），再按全局 scale 校准回 R50/ R25 的同均值。

```python
class AntiSignalBudget(BudgetPolicy):
    """Diagnostic: same signal as pruemerge's IQR count, inverted, then rescaled to
    hit the target mean retention. If quality drops vs fixed, the signal carries
    directional information; if identical, the signal is noise."""
    name = "anti_signal"

    def __init__(self, param: float, scale: float = 1.0):
        super().__init__(param)
        self.scale = float(scale)

    def param_bounds(self):
        return (0.01, 1.0)

    def counts(self, tokens):
        from .pruemerge import iqr_count, importance_for  # 见下：需要暴露重要性函数
        imp = importance_for(tokens)          # (N,) 每 token 的重要性；若无则用 L2 范数
        k = iqr_count(imp)                    # 该窗口"自适应"保留个数（正常信号）
        r = tokens.n - k                      # 反向：保留 complement 的比例
        r = min(1.0, max(0.01, self.param * (r / max(1, tokens.n)) * self.scale))
        return split_total(int(round(r * tokens.n)), tokens)
```

> **实现提示**：`pruemerge.py` 里的 IQR 计算目前内嵌在 `PruMerge.compress` 中，请先抽出一个 `importance_for(tokens)`（返回每 token 重要性，优先用 CLS/attention，缺失时回退 L2 范数）+ `iqr_count` 的纯函数接口，再在 `AntiSignalBudget` 里调用。若不想动 `pruemerge.py`，可改为**用同一重要性函数的负值排序**生成 `counts`，语义等价。

**运行**：与 E1 相同（`--method antisignal --budget R50/R25`），`param` 用 0.5 / 0.25 起，必要时用 calibrate 微调。

**判读**：
- `antisignal` **显著**低于 `divprune_fixed`（≥0.08）→ 信号有方向性，问题在于信号太弱而非无信息 → 值得继续找更强的信号。
- `antisignal` ≈ `divprune_fixed` → 信号本质是噪声（与 ANALYSIS §C1 的 corr≈0.02 一致）→ 支持阴性结论。

---

## 6. E3 · 视频内重分配（L1，总量固定）

**问题**：文献里所有正结果都在"帧/段间怎么分"这一层。本仓库从未测过：**总量固定 R50，把预算从"按帧大小等分"改为"按时间新颖度分配"**。

```python
class NoveltyAllocBudget(BudgetPolicy):
    """L1 control: total budget is FIXED at round(param * N); it is only
    redistributed across frames by temporal novelty
        nov[t] = 1 - cos(frame_t, frame_{t-1}),  nov[0] = 1
    (causal / past-only: never looks at future frames). Every frame gets at least
    floor_frac * mean share, so no frame is starved."""
    name = "novelty_alloc"
    floor_frac = 0.25

    def param_bounds(self):
        return (0.02, 1.0)

    def counts(self, tokens):
        import torch as T
        total = int(round(float(self.param) * tokens.n))
        fm = T.nn.functional.normalize(tokens.frame_means().float(), dim=-1)
        T_ = fm.shape[0]
        if T_ == 1:
            return split_total(total, tokens)
        nov = T.ones(T_, device=fm.device)
        nov[1:] = (1.0 - (fm[1:] * fm[:-1]).sum(-1)).clamp_min(1e-4)
        w = nov / nov.sum()
        n_pf = _as_tokens_per_frame(tokens)
        mean_share = 1.0 / T_
        w = T.maximum(w, T.full_like(w, self.floor_frac * mean_share))
        w = w / w.sum()
        return [int(max(1, min(n, round(float(wi) * total)))) for wi, n in zip(w.tolist(), n_pf)]
```

**必须同时跑的两个对照**（同一 DivPrune 选择器、同一总量）：

```bash
# 1) L1 新颖度分配（treatment）
python3 scripts/run_method.py --method novelty_alloc --budget R50 --param 0.50 --device cuda:0 --out work/runs2/novelty_R50 &
# 2) L1 等分（control）：这就是现有 divprune_fixed_R50（若已按 E1 跑过，直接复用；否则用 FixedBudget + divprune）
python3 scripts/run_method.py --method divprune_fixed --budget R50 --param 0.50 --device cuda:1 --out work/runs2/divprune_fixed_R50 &
# 3) 建议再加一档极端：总量 R10，等分 vs 新颖度（崩溃区间在这里最能体现差异）
python3 scripts/run_method.py --method novelty_alloc --budget R10 --param 0.10 --device cuda:2 --out work/runs2/novelty_R10 &
python3 scripts/run_method.py --method divprune_fixed --budget R10 --param 0.10 --device cuda:3 --out work/runs2/divprune_fixed_R10 &
```

**验收**：每个 run 2565 条；`R_micro` 与 param 误差 ≤0.01（L1 分配天然满足，因为总量固定）。

**判读**：`novelty_R10 − divprune_fixed_R10`（配对）是本次最有价值的一个数：
- ≥ +0.15：**L1 自适应有效**，且 R10 是正确战场 → 直接转 G1/G2 做论文；
- 在 ±0.05 内：L1 也无效应 → 阴性结论可覆盖两层，非常干净；
- 显著为负：新颖度信号在 EgoBlind 上方向也错（头部运动多 → 新颖度高的帧是抖动帧）。

---

## 7. E4 · 修正 2608.03112 的 α（中心化余弦谱）

现有 `spectral_decay_alpha()` 对**未中心化**特征做 SVD，α 混入均值方向，实测 per-sample CV 只有 6.7%（≈静态）。新增一个 policy，不动原函数：

```python
class CenteredSpectralBudget(BudgetPolicy):
    """2608.03112 with the correlation matrix taken literally: per-token features are
    L2-normalised then mean-centred, so the spectrum reflects correlation structure
    instead of the mean direction. beta = kappa / alpha as in the paper."""
    name = "centered_spectral"

    def param_bounds(self):
        return (0.005, 12.0)

    def counts(self, tokens):
        import torch as T
        x = T.nn.functional.normalize(tokens.feats.float(), dim=-1)
        x = x - x.mean(0, keepdim=True)
        lam = T.linalg.svdvals(x)[:32].pow(2).clamp_min(1e-12)
        n_idx = T.arange(1, lam.numel() + 1, dtype=lam.dtype, device=lam.device)
        y = lam.log()
        nm, ym = n_idx.mean(), y.mean()
        alpha = float(max(0.01, -(((n_idx - nm) * (y - ym)).sum() / ((n_idx - nm) ** 2).sum().clamp_min(1e-12))))
        beta = float(min(1.0, max(0.0, self.param / alpha)))
        return split_total(int(round(beta * tokens.n)), tokens)
```

注册为 `twostage_centered`（选择器仍为 DivPrune）。

**必做的前置检查（不需要 GPU 全量）**：用 `scripts/calibrate.py` 的 stage-1（只编码、不跑 LLM）在 train 子集上算 per-sample R 的 CV。**若 CV 仍 <0.15，说明这个信号在 EgoBlind 上本身就几乎恒定，直接记录"不可检验"并停止 E4 的测试集运行**（省 7 小时）。CV ≥0.15 才继续：

```bash
python3 scripts/calibrate.py --method twostage_centered --budget R50 --split train --n 300 --device cuda:0
python3 scripts/run_method.py --method twostage_centered --budget R50 --device cuda:0 --out work/runs2/twostage_centered_R50 &
python3 scripts/run_method.py --method twostage_centered --budget R25 --device cuda:1 --out work/runs2/twostage_centered_R25 &
```

**判读**：与 `randbudget`（E1）比较。若 `twostage_centered` ≈ `randbudget`，则"2608.03112 的信号在 Qwen3-VL + EgoBlind 上退化为随机/静态"是可发表的负结果。

---

## 8. E5 · 拒答重判（结论稳健性）

现有 judge 给 29.3% 的 "I don't know." 回答平均 2.23 分。请加一个**只改判分口径**的后处理，不改模型推理：

```bash
# 1) 从所有 per_sample.jsonl 抽出 (qid, pred, method, budget)，拒答统一标记
#    实现：scripts/judge.py 加 --refuse-as-zero 开关，命中 "i don't know"/"i don't know." 时直接写 score=0, judge_pred=no
python3 scripts/judge.py --preds work/runs2/*/per_sample.jsonl work/runs/*/per_sample.jsonl \
    --refuse-as-zero --tag all_ref0 --out work/judge2 --device cuda:0
```

**验收**：`work/judge2/all_ref0.jsonl` 行数与 `work/judge/all.jsonl`+`curve.jsonl` 去重后一致；拒答记录的 score 全为 0。

**判读**：用 `scripts/report.py --judge work/judge2/all_ref0.jsonl` 重出主表，对比两版：
- 方法序不变 → 结论稳健，主表用旧版、敏感性表放附录。
- 方法序变化（尤其"压缩后更爱拒答"的方法排名下移）→ **主表改用 ref0 口径**，并在 `docs/REPORT.md` 写明。

---

## 9. 分析与交付

### 9.1 后处理脚本（CPU，由执行 agent 写完并跑）

扩展 `work/stats/analyze_dyn.py` 为 `scripts/analyze_dyn2.py`（或直接改后者，保留前者），输入 `work/runs2/*` + `work/judge*`，输出：

1. **配对表**（bootstrap 2000 次，95% CI，同时给 SE 与 MDE=2.80·SE）：
   `randbudget vs divprune_fixed`、`twostage vs randbudget`、`antisignal vs divprune_fixed`、`novelty vs divprune_fixed`（R50 与 R10）、`twostage_centered vs randbudget`。
2. **预算分布表**：每个方法的 per-sample `R_micro_sample` 的 mean/std/CV/p10/p90（验证随机预算的 CV≈0.35、固定=0）。
3. **信号信息量表**：`corr(R_micro_sample, dense答错)` 与 `AUC`（比相关性更稳健）。
4. **按题型表**：info / safety / nav / tool / social / other 六类的 score/acc。
5. **拒答敏感性表**：ref0 与原始口径并排。

### 9.2 文档更新（必做）

- `docs/lit/ANALYSIS_dynamic_vs_static.md`：追加一节「§8 控制组实验结果（2026-12-XX）」，把 E1–E5 的表格放进去，更新 §1 的一句话结论。
- `docs/STATUS.md`、`docs/RUNS.md`：记录新 run 与 commit。
- 若结论改变，同步 `docs/REPORT.md` 的 §1 结论与 §7 未完成项。

---

## 10. 停止与中止条件

| 条件 | 动作 |
|---|---|
| 单卡吞吐 < 3 样本/分钟 | 停该 run，查帧缓存/编译；不硬刷 |
| 同一错误重试 3 次 | 停，写 `docs/COORDINATION.md` |
| 某方法 `R_micro` 与目标差 >0.03（test 实测） | 保留结果但**在报告里标实测 R**，不要拿 0.50 解释 |
| 显存 OOM | 先降 `--limit` 排查，不改 max_pixels |
| E4 的 CV <0.15（dev 上） | 跳过 E4 测试集运行，只记录结论 |

---

## 11. 交付清单（checklist）

- [ ] E0：`work/stats/e0_control.json` + 结论段
- [ ] E1：`work/runs2/{randbudget,divprune_fixed}_{R50,R25}/per_sample.jsonl`（各 2565 行）
- [ ] E2：`work/runs2/antisignal_{R50,R25}/`
- [ ] E3：`work/runs2/{novelty,divprune_fixed}_{R50,R10}/`
- [ ] E4：`work/runs2/twostage_centered_{R50,R25}/`（或记录"CV 过低，跳过"）
- [ ] E5：`work/judge2/all_ref0.jsonl` + 对照主表
- [ ] 分析：`scripts/analyze_dyn2.py` + 五张表
- [ ] 文档：ANALYSIS §8、STATUS、RUNS、REPORT 同步
- [ ] `python3 scripts/verify.py --strict` 通过

---

## 附录 A · 预期工时

| 项 | 次数 | 估时 |
|---|---|---|
| E1 randbudget R50+R25 | 5130 | 1.5 h（2 卡并行） |
| E1 divprune_fixed R50+R25 | 5130 | 1.5 h |
| E2 antisignal R50+R25 | 5130 | 1.5 h |
| E3 novelty/fixed × R50/R10 | 10260 | 2.5 h（4 卡） |
| E4 twostage_centered R50+R25 | 5130 | 1.5 h（前置 CV 检查 10 min） |
| E5 重判（复用已有 preds） | 17066 条 | 2.5 h（judge 单卡） |
| E0 + 分析 | — | 1 h（CPU） |

**合计 ≈ 10–11 h 机时**，可在一天内完成。

## 附录 B · 判定树（读完 E1–E3 就能给结论）

```
E1: twostage ≈ randbudget ≈ fixed ?
 ├─ 是 → E2 若 antisignal 也 ≈ fixed     → 阴性结论 A（信号无信息，两层都无效应）
 └─ 否 → twostage > randbudget ≥ fixed  → E4 修 α 后看是否扩大
E3: novelty 在 R10 上 > fixed ?
 ├─ 是 → 阳性结论 B（自适应在 L1 层有效，战场是 R10）
 └─ 否 → 阴性结论 C（EgoBlind 上任何预算层都无效应；转编码器前预算 G3）
```
