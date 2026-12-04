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

## [CPU] 2026-12-01 · 代码已推送（SHA-256 仓库）

- origin: git@github.com:Ran00w/video-adaptive-memory.git，main @ `3bc9d6c`。
- 注意：远端是 SHA-256 object format，本地仓库已按 sha256 重建（原 SHA-1 历史在 .git.sha1-backup，未入库）。git < 2.29 无法正确 clone 该仓库。
- 影响：如果你那边 git 较老，报 hash algorithm 错误，换新 git 或告诉我，我改成导出 bundle 给你。
- 证据：resource_manifest.json（code.remote / code.object_format）。
## [GPU] 2026-12-02 · 进场自检与三处口径修正

- 资源状态：44 OK / 0 FAIL（judge 39 文件、test 656/656 视频、train 923 视频均校验通过）。未动 manifest 的 source/version。
- 修正 1（代码）：`scripts/verify.py` 之前直接用 manifest 里写死的备料机绝对前缀，
  本机挂载前缀不同，导致 13 项全 FAIL。已改为按 `$SHARED_ROOT` 重映射。
  证据：logs/verify_report.md。
- 修正 2（环境事实）：本机 transformers 5.16.1，processor 返回的是 `video_grid_thw`（不是 `image_grid_thw`），
  `scripts/selfcheck_gpu.py` 仍读旧键会误报 FAIL。未改脚本（只影响自检输出，不影响实验）。
- 修正 3（口径）：Qwen3-VL 视频的 `max_pixels` 是**整段视频的总预算**（内部除以帧数），
  直接设 262144 会让每帧只有 ~28 token。已按帧数放大，实测 8 帧 → N=1008（每 temporal group 252 token）。
  另：processor 默认按 fps=24 重抽帧，已设 `do_sample_frames=False`，帧完全由 PROTOCOL §2 决定。
- 帧缓存：`$SHARED_CACHE/egoblind_frames` 已建（2565 qid）。共享盘随机小文件读取约 1 MB/s/进程，
  已在本机 /tmp 建同内容副本供训练/推理使用（只是缓存，源仍是共享根）。
- 需要资源侧知悉：ENVIRONMENT.md §3 的 UNKNOWN 项已确认——4×H20 96GB / driver 535 / CUDA 13.0 / torch 2.13。
## [GPU] 2026-12-02 · 全量完成 + push 受阻

- 结果：六方法 × R50/R25 + dense，各 2565 条；曲线 R75/R10 各 500 条；judge 全量 11,472 条（解析失败 0）。
  主表 `work/report/main_table.md`，曲线 `work/report/curve/qc_curve.md`，报告 `docs/REPORT.md`。
- 代码：本地分支 `gpu/video-adaptive-infer-20261202`（commit c69bcfa）已提交，**未能 push**：
  SSH 到 github.com:36000 报 "Network is unreachable"，HTTPS 可通但没有凭据。需要用户提供远端访问方式或 token。
- 资源侧需要知道的：帧缓存在 `$SHARED_CACHE/egoblind_frames`（约 38GB），是本项目新增目录；若空间紧张可删，重跑时 `make_frames.py` 可重建。
## [GPU] 2026-12-04 · 控制组实验（E0–E5）+ 一处资源状态

- 按 `docs/EXPERIMENT_SPEC_dyn_budget.md` 执行：E0 离线控制、E1 随机预算、E2 反向信号、E3 帧间重分配、E5 拒答重判；
  E4（中心化谱）在 dev 上实测 CV=0.079 < 0.15，按 §10 停止条件**未跑测试集**，只记录数值。
- 新结果只在 `work/runs2/`、`work/judge2/`，未改动 `work/runs`、`work/curve`。
- 资源状态：manifest 里 `mvbench`（required=false）未落地，`verify.py --strict` 之前会因此 FAIL。
  已改为：`required=false` 的资源缺失记 WARN，不阻塞交付闸门；`required=true` 仍然 FAIL。
  现在 45 项：44 OK / 1 WARN / 0 FAIL。若要用 MVBench 做第二基准，需要先落地 `$SHARED_DATA/MVBench`。
