# ENVIRONMENT — 两侧环境、依赖与启动

> 读法：FACT 段是已核实的事实；UNKNOWN 段是必须在 GPU 端第一条命令里确认的项，不要猜。

## 1. 已验证的事实 · CPU 备料机（本次交付在这里完成）

| 项 | 值 |
|---|---|
| 角色 | 只做备料与校验，**没有 GPU**（`nvidia-smi` 不存在） |
| Python | 3.11.6（系统级，只装了 pypdf / pillow / rapidocr / gdown 用于核验） |
| git | 2.41.0，git-lfs 3.3.0 |
| 共享存储 | `$SHARED_ROOT` = /apdcephfs/ryyanli，2.0T，已用 656G，可用 1.4T |
| 本地盘 | /data 492G（可用 441G），只用于拼接/解包临时文件 |

## 2. 用户口述 · GPU 执行端（未实测，进场后用 env/check_env.py 核对）

| 项 | 值 | 影响 |
|---|---|---|
| 共享存储挂载 | **同一套存储，但挂载前缀可能不同** | 所有路径必须走 `env.sh` 变量；换机器只改 `SHARED_ROOT` |
| 网络 | **可联网** | 依赖可现场 pip 安装；git 可 fetch；HF 可下载（但见 §5 禁止项） |
| 精度口径 | **只用本地 judge**（Qwen3.6-35B-A3B，@345d467b） | 不需要 OpenAI API key；绝对分不可与官方 GPT-4o-mini 比；bf16 需 ≥80GB 显存（见 §7） |
| 输入协议 | past-only，1 fps，8–64 帧，每帧 ≤256 visual tokens | 见 `docs/PROTOCOL.md` |

## 3. UNKNOWN · 进场先确认（不要假设）

| 未知项 | 确认命令 | 如果是坏情况怎么办 |
|---|---|---|
| 实例镜像地址与 tag | `echo $IMAGE_TAG; cat /etc/os-release | head -2` | 记进 manifest.environment.image；不知道就别猜 |
| 显卡型号 / 显存 | `nvidia-smi --query-gpu=name,memory.total --format=csv` | <24GB：把 `max_pixels` 降到 128 token/帧，帧数上限降到 32，并在报告里注明 |
| 驱动 / CUDA | `nvidia-smi | head -3`、`nvcc --version` | 驱动 <535 时 bf16 可能不可用，退 fp16 并在报告里注明 |
| 共享存储挂载前缀 | `ls `$SHARED_ROOT`/models` | 不是 /apdcephfs/ryyanli 就改 `env.sh` 的 `SHARED_ROOT` |
| 是否有 conda / venv | `which conda python3` | 无 conda 时用 `python3 -m venv .venv` |
| flash-attn 可用性 | `python3 -c "import flash_attn"` | 不可用就用 `attn_implementation="sdpa"`，不影响正确性，只影响速度 |

## 4. 依赖策略

**底层跟随镜像，不自己装、不升级、不降级**（manifest.environment.must_not_change = torch / torchvision / cuda / driver）。
实例镜像由用户预先申请，torch 与 CUDA 的搭配在镜像里已经定好；在镜像外重装 torch 会把环境变成不可复现的一次性产物。

缺什么补什么，补完记账（写进 STATUS.md 的"资源变更"）：

| 包 | 为什么需要 | 版本要求 | 缺了会怎样 |
|---|---|---|---|
| transformers | Qwen3-VL 与 Qwen3.6 的模型类 | ≥4.57（Qwen3-VL 的 video_preprocessor_config 依赖） | 低于此版本加载骨干直接 KeyError |
| accelerate | device_map="auto"（judge 多卡/offload 必需） | 任意近期版本 | 单卡可不用；judge 上 2 卡则必需 |
| pillow | 抽帧与 processor 输入 | ≥10 | 抽帧失败 |
| numpy | vainfer 的谱分析/聚类 | 任意 | 方法跑不起来 |
| opencv-python-headless | 按 start-time 抽帧 | 任意 | 只能用 ffmpeg 兜底 |

**不建议装**（会让环境变重且本实验用不到）：
- VidCom² 自带的 lmms-eval 依赖树（只复用其 token_compressor 算法，不跑它的评测框架）
- LLaVA 全家桶（TwoStage/Scissor/VISTA 的官方权重不是本实验的骨干）

若镜像里的 torch 与 CUDA 不匹配（例如 import torch 报 libcudart 缺失）：按 policy 停止并报告，不要现场换 CUDA 或编 torch。

## 5. 启动

    cd `$PROJECT`
    source env.sh                       # 会打印每个变量是否存在
    python3 scripts/verify.py --strict  # 资源自检
    python3 env/check_env.py            # 环境指纹：python/cuda/torch/驱动/GPU/关键包
    python3 scripts/selfcheck_gpu.py    # L4：加载 processor + 跑一次前向

## 6. judge 模型（Qwen3.6-35B-A3B）的显存要求

FACT：bf16 权重 71.9 GB（26 个 safetensors 分片），HF revision `345d467b`，public、非 gated。

三种部署方式，按显存从大到小选，**优先不改精度**：

| 显存 | 方式 | 分数影响 | 速度 |
|---|---|---|---|
| ≥80 GB（H100/H200/A100-80G 单卡） | `dtype=torch.bfloat16, device_map="cuda:0"` | 无 | 最快 |
| 2×40/48 GB | `dtype=torch.bfloat16, device_map="auto"` | 无（按层切分） | 中 |
| 单卡 <80 GB | `device_map="auto"` + `offload_folder`（CPU offload） | 无（数值一致） | 慢，1000 条判分可能数小时 |

**不要**为了塞进显存把 judge 量化成 4bit/8bit：判定边界会变，等于换了一个 judge，所有方法的分数都要重算。
如果只能量化，必须在 `STATUS.md` 的"偏差"一节写明方案，并把它当作"另一个 judge"单独报一列，不与其他 run 混表。

判分是离线任务，不参与 TTFT/E2E 计时，所以 judge 慢不影响效率结论——先把预测全存下来，判分排队跑。

## 7. judge 相关依赖

- `transformers>=4.57` 已覆盖 Qwen3.6 的加载；若报 `KeyError` 指向新模型类型，先 `pip install -U transformers`。
- 该仓库带 `configuration.json` 与 `preprocessor_config.json`，加载时用 `trust_remote_code=True`。
- 判分只用文本（question + 4 个参考答案 + 预测），不需要视觉通路。

## 8. 已知待办（与 judge 有关）

- judge 权重 71.9 GB 从 HF 下载中，落地后跑 `python3 scripts/verify.py --deep --only judge-qwen36-35b` 核 sha256。
- 判分脚本尚未实现（属 `TASK.md` W7）：把官方 `eval.py` 的 prompt 抽出来改成 `transformers.generate`，并写 `work/judge_cache.jsonl` 缓存。

## 9. 代价清单（不是禁令，自己判断）

| 动作 | 代价 |
|---|---|
| 改 BACKBONE_MODEL 指向别的模型 | 六组数字全部作废，等于换了一个实验 |
| 重下 $SHARED_MODELS 下已有权重 | 覆盖后别的项目可能受影响；Qwen3-VL 约 10 分钟，judge 约 1 小时 |
| 改 docs/PROTOCOL.md 的固定项 | 已跑的 run 全部不可比；要改就升版本号并重跑 |
| 把 third_party 更新到新 commit | 版本锚点漂移，别人复现不到同一状态 |
| 4bit/8bit 量化骨干或 judge | token 数、延迟、判定边界同时变化，结论不可与其它 run 并列 |
| 往共享根写新目录 | $SHARED_MODELS / $SHARED_DATA 被其它项目引用，可能互相影响 |

改动的记账方式：写进 STATUS.md 的"偏差"一节，或在 docs/COORDINATION.md 追加一条 [GPU]。
