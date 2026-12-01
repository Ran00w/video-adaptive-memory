# COORDINATION · 资源侧 ⇄ GPU 侧

> 追加写，不删不改别人的条目。标题格式：## [侧] 时间 · 一句话主题。
> 正文 ≤10 行，必须带证据路径。侧：CPU = 资源统筹，GPU = 执行方。

## 约定

- 只写会改变对方行动的事：资源变更、请求、阻塞、口径变化、未闭环问题。
- 进度、执行细节、调试过程不进这里（进 STATUS.md 或 docs/RUNS.md）。
- 闭环用新条目引用旧条目，不改原文。

## [CPU] 2026-12-01 · 初始交付

- 资源与版本：见 resource_manifest.json（13 项，12 项已 L3）。
- 测试集 525/656 视频（2187/2565 QA）：split_0-6 来自 Drive，split_7 用户手工下载后 ingest；split_8/9 未落地。
- judge 权重 Qwen3.6-35B-A3B（72GB）下载中；落地后 `python3 scripts/verify.py --deep --only judge-qwen36-35b` 可核 sha256。
- 证据：logs/verify_report.md、docs/evidence/cleanup_2026-12-01.md。

## [CPU] 2026-12-01 · judge 换成 Qwen3.6-35B-A3B

- 原因：用户指定；旧 Llama-3.1-8B 快照仍在磁盘但已从 manifest 移除。
- 影响：bf16 需 ≥80GB 单卡或 device_map=auto；量化会改变判定边界，等同换 judge。
- 证据：resource_manifest.json（judge-qwen36-35b）、ENVIRONMENT.md §7。

## [CPU] 2026-12-01 · 文档体系按新版 skill 重构

- 变更：TASK.md → BRIEF.md（契约）+ docs/EXPERIMENT_NOTES.md（建议，可推翻）；新增 docs/COORDINATION.md、env/check_env.py、manifest.environment。
- 影响：原"必须/禁止"表述改为"代价 + 选项"，执行决定权在 GPU 侧。
- 证据：BRIEF.md 变更记录。

## [CPU] 2026-12-01 · 资源全部到位（闭环初始交付里的两条）

- 测试集：656/656 视频、2565/2565 QA（split_7 手工 mp4 + split_8/9 zip 已解包）。
- judge：Qwen3.6-35B-A3B 39/39 文件落地，safetensors 头 + index(1045 张量) 校验通过；实测 sha256 未跑（72GB，约 10 分钟，需要时可跑 verify.py --deep）。
- 当前 verify：44 OK / 0 WARN / 0 FAIL，报告在 logs/verify_report.md。
- 仍未填：manifest.environment.image（用户自建镜像的 tag，进场后由 env/check_env.py 记录）。
