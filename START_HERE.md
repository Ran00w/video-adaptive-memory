# START HERE · 视觉 token 压缩：四方法 + 两基线的公平复现

这个项目归你负责。CPU 侧把资源、版本和事实准备好了，执行上的决定由你做。

## 现在能不能开工

- 资源：13 项全部通过校验（0 FAIL）。judge 权重 Qwen3.6-35B-A3B 已落地（39 文件 / 72GB，safetensors 头与 index 校验通过）。
- 数据：开发集 923 视频 / 2746 QA；测试集 **656/656 视频 / 2565 QA**，全部到位。
- 代码：项目根即仓库，base_commit 见 resource_manifest.json 的 code.base_commit。
- 未决：GPU 镜像 tag（UNKNOWN，进场后 env/check_env.py 可记录）；代码远端未配。

## 你可以直接决定

跑什么配置、用哪种精度、要不要放弃某个资源、代码怎么改、要不要合并到 main。这些不需要批准，CPU 侧只提供选项和代价。唯一不能动的是 BRIEF.md 里"用户约束"那五条。

## 30 秒自检（建议先做）

~~~bash
cd <本目录>
source ./env.sh                      # 打印路径变量，MISS 说明挂载前缀要改
python3 scripts/verify.py --strict   # 约 40 秒（--deep 约 4 分钟，含权重 sha256）
python3 env/check_env.py             # 环境指纹：python/cuda/torch/驱动/GPU
~~~

FAIL/WARN 会写具体缺什么，原始输出在 logs/verify_report.md。

## 建议的开工顺序

1. 读 BRIEF.md：用户原话、验收、硬约束
2. 跑上面的自检；FAIL 先修路径或依赖
3. 读 ENVIRONMENT.md 的路径映射 + §7 judge 显存三档
4. 读 SYNC.md 再动代码
5. 按你的判断执行，产物写 work/

## 文档地图

| 文件 | 回答什么 | 什么时候读 |
|---|---|---|
| BRIEF.md | 用户原话、验收、硬约束、已定决策 | 开工前 |
| docs/PROTOCOL.md | 公平性契约：帧协议、预算校准、计时、judge | 写第一行实验代码前 |
| ENVIRONMENT.md | 环境事实、GPU 端 UNKNOWN、依赖、judge 显存 | 动手前 |
| RESOURCES.md | 每个资源的版本、路径、校验方式 | 用到某个资源时 |
| resource_manifest.json | 机器可读事实源 | 写脚本时 |
| docs/DATA_DICTIONARY.md | 字段、类型口径、官方 prompt 原文 | 构造输入时 |
| docs/EXPERIMENT_NOTES.md | 建议的做法与已知坑（可推翻） | 想省时间时 |
| docs/COORDINATION.md | 与资源侧的异步对话 | 遇到资源问题时写 |
| logs/、docs/evidence/ | 原始输出与证据 | 怀疑某个结论时 |
| docs/lit/（LANDSCAPE / CORE_PAPERS / PAPER_INDEX）、papers/ | 领域综述、核心论文精读、162 篇文献表与 PDF | 想做新方法或写论文前 |
| docs/EXPERIMENT_SPEC_dyn_budget.md | 动态预算控制组实验（E0–E5）的需求、代码改动、命令与判定树 | GPU 端执行前必读 |

## 已知的坑（带代价，自己判断）

- 重下模型：Qwen3-VL-4B 8.9GB（约 10 分钟）；judge 72GB（约 1 小时，HF 限速时更久）。verify 只要几十秒，值不值得重下你判断。
- 往共享根写文件：$SHARED_MODELS / $SHARED_DATA 被别的项目共用，写进去可能影响它们；产物写 work/。
- 大文件进 git：>100MB 会让 clone 变慢，且 third_party 是独立仓库。
- 用 4bit 量化骨干或 judge：token 数、延迟、判定边界都会变，六组数字不再可比。

## 用户约束（不可协商）

- 只做 EgoBlind（来源：用户 2026-12-01）
- judge = 本地 Qwen/Qwen3.6-35B-A3B（来源：用户 2026-12-01）
- 输入 1fps / ≤64 帧 / ≤256 token per frame（来源：用户 2026-12-01）
- 共享存储、挂载前缀不同、可联网（来源：用户 2026-12-01）

## 未决与假设

- 未决：GPU 镜像 tag；代码远端地址。
- 假设：GPU 显存 ≥24GB 才能跑 Qwen3-VL-4B bf16 + 六方法；judge 需 ≥80GB 单卡或 device_map=auto。验证方法：env/check_env.py。

## 需要更多资源时

在 docs/COORDINATION.md 追加一条 [GPU] 条目（要什么、为什么、卡在哪），或在 STATUS.md 的「需要 CPU 侧配合」写。用户会转达，CPU 侧不会主动改你的运行环境。