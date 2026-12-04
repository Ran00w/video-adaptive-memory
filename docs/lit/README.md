# docs/lit · 文献管理基地

| 文件 | 内容 | 怎么更新 |
|---|---|---|
| `LANDSCAPE.md` | **领域综述**：分类体系、脉络、评测坑、与复现结果对照、研究空白、补充基线、必读清单 | 手写；每轮调研后追加"更新记录" |
| `CORE_PAPERS.md` | 五篇核心论文（PruMerge / Scissor / E-AdaPrune / 2608.03112 / Vista-LLM）精读与复现差异 | 手写 |
| `PAPER_INDEX.md` | 162 篇全表（按主题，自动生成） | `python3 docs/lit/build_index.py` |
| `references.bib` | BibTeX（自动生成，作者已缩写） | 同上 |
| `merged.json` | 机器可读事实源（去重后；含 arXiv 核验标题与日期） | 新论文追加到这里再重建 |
| `raw/*.json` | 四路检索代理的原始输出（A 自适应预算 / B 视频压缩 / C 查询·流式·基准 / D 分析·评测） | 只读存档 |

PDF：
- `papers/core/`：五篇核心论文（入 git，约 13MB）
- `papers/related/`：18 篇必读论文（**不入 git**，约 146MB），用 `bash papers/fetch_related.sh` 重新下载
- 全文文本：`refs/*.txt`（复现期抽取）

核验口径：ID 和标题经 arXiv API 逐条比对（2026-12-04，161/161 通过）；Vista-LLM 用本地 ACL PDF 核验。venue 和部分数字来自摘要或检索代理，正式引用前请看原文。临时核验文件在 `.aris/verify-papers/`。

## 更新记录
| 日期 | 变更 |
|---|---|
| 2026-12-04 | 首轮调研：4 路检索 → 162 篇；核心精读；综述 v1 |
