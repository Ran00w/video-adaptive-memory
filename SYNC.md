# SYNC · 代码与产物的协作方式

## 所有权

| 事项 | owner | 另一方的角色 |
|---|---|---|
| 执行计划、超参、精度、是否降级 | GPU 端 | 提供选项与代价 |
| 代码改动、分支、是否合并 main | GPU 端 | 记录 base_commit，保证可回溯 |
| manifest 的 source/version/checksum | CPU 侧 | 只读引用，不手改 |
| 共享根写权限 | CPU 侧 | 只读；产物写 work/ |
| 镜像与环境 | 用户申实例时定 | CPU 记录期望，GPU 进场核对 |
| 需求与验收口径 | 用户 | 记录原话（BRIEF.md） |

## 代码

- 项目根即 git 仓库，origin = git@github.com:Ran00w/video-adaptive-memory.git。
- **该仓库是 SHA-256 object format**（不是默认 SHA-1）：clone 需要 git ≥ 2.29，`git rev-parse --show-object-format` 应返回 sha256。老版本 git 会报 "the receiving end does not support this repository's hash algorithm"。
- third_party/ 是六个独立仓库，已 pin commit，被 .gitignore 排除。
- 建议在 gpu/video-adaptive-infer-<日期> 分支工作；合并到 main 由你判断。force push 的代价是别人 clone 到的历史会变。
- 单文件 >100MB 不进仓库：clone 变慢、CI 变卡。确需版本化用 git-lfs。
- 产物（work/）不进 git，通过共享存储直接可见。

## 状态与对话

- work/runs/<run_id>/per_sample.jsonl 是结果的事实源；建议同时留 meta.json（方法、预算、param、commit、机器）。
- STATUS.md 是你自己的记录，不是作业；写了对后来者有参考。
- docs/COORDINATION.md 是与资源侧的异步通道：资源变更、请求、阻塞。追加写，不改对方条目。

## 未解决

| 项 | 现状 |
|---|---|
| 代码远端 | code.remote 为空，push 需要用户提供地址 |
| split_8/9 | 磁盘上没有，测试集 525/656 |
| GPU 镜像 tag | 未知，manifest.environment.image 为空 |