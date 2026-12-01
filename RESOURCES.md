# RESOURCES — 资源清单（由 scripts/render_manifest.py 生成，勿手改）

项目：视觉 token 压缩四方法 + VidCom²/VISTA 的公平复现（EgoBlind · Qwen3-VL-4B）  
版本：v9，更新于 2026-12-01  
资源数：13，合计约 180.4GB  
唯一事实源：`resource_manifest.json`；校验证据：`logs/verify_report.md`

## 环境（期望，GPU 端请用 env/check_env.py 核对实际）

| 项 | 期望值 |
|---|---|
| GPU | UNKNOWN |
| python | 3.11 |
| cuda | 12.1 |
| torch | 2.4 |
| 驱动下限 | >=535（bf16 需 Ampere 及以上） |
| 不可变动 | torch, torchvision, cuda, driver |

## 数据

| ID | 用途 | 来源与版本锚点 | 体积 | 落点 | 状态 |
|---|---|---|---|---|---|
| `egoblind-annotations` | QA、划分与官方 judge 脚本 | HF DogNeverSleep/EgoBlind + 官方仓库 eval.py | 1.4MB | `shared_data/EgoBlind/annotations` | present |
| `egoblind-train-videos` | 开发集视频（673 被引用 + 250 备用），用于预算参数校准 | HF DogNeverSleep/EgoBlind Video/video_part_aa..ac（3 段分卷拼接后解包） | 49.7GB | `shared_data/EgoBlind/videos` | present |
| `egoblind-test-videos` | 测试集视频（656 个，覆盖 00923-01578） | Google Drive folder `1gLcqwKrJcZ7tTbaBI8aWEhPImRdDsGQx`（9 个分卷） | 32.2GB | `shared_data/EgoBlind/test_raw/Videos` | verified |
| `egoblind-test-videos-extracted` | 测试集视频解包后的扁平目录（<video_id>.mp4），GPU 端直接读这里 | 由 egoblind-test-videos 的 split_*.zip 解包（只取 basename，过滤 __MACOSX） | 18.7GB | `shared_data/EgoBlind/test_videos` | verified |

## 方法与基线代码

| ID | 用途 | 来源与版本锚点 | 体积 | 落点 | 状态 |
|---|---|---|---|---|---|
| `repo-prumerge` | TwoStage（LLaVA-PruMerge）参考实现 | https://github.com/42Shawn/LLaVA-PruMerge (branch `main`) @ `8989c4304db1` | 19.7MB | `project_root/third_party/LLaVA-PruMerge` | present |
| `repo-scissor` | Scissor（SCC 时空压缩）参考实现 | https://github.com/HumanMLLM/LLaVA-Scissor (branch `main`) @ `b63354c81e55` | 3.3MB | `project_root/third_party/LLaVA-Scissor` | present |
| `repo-vidcom2-main` | VidCom² 主干（LLaVA 系列实现，作算法参考） | https://github.com/xuyang-liu16/VidCom2 (branch `main`) @ `0e0159a0aca0` | 10.5MB | `project_root/third_party/VidCom2` | present |
| `repo-vidcom2-qwen` | VidCom² 的 Qwen 分支（含 token_compressor/vidcom2/models/qwen3_vl.py，Qwen3-VL 唯一可用实现） | https://github.com/xuyang-liu16/VidCom2 (branch `qwen`) @ `a85d485cc220` | 7.0MB | `project_root/third_party/VidCom2-qwen` | present |
| `repo-vista` | VISTA（Vista-LLM）参考实现，含 BLIP2/LLava/Qwen 三套推理脚本 | https://github.com/lizhenyu-123/Vista-LLM (branch `main`) @ `ec4e4a1e48d7` | 54.3MB | `project_root/third_party/Vista-LLM` | present |
| `repo-egoblind` | EgoBlind 官方仓库：eval.py、官方 blind prompt（finetune/convert.py）、数据说明 | https://github.com/doc-doc/EgoBlind (branch `main`) @ `14f8c828c7d0` | 2.9MB | `project_root/third_party/EgoBlind` | present |

## 模型权重（方法自带）

| ID | 用途 | 来源与版本锚点 | 体积 | 落点 | 状态 |
|---|---|---|---|---|---|
| `vista-blip2` | VISTA 的查询引导 BLIP-2 打分器（论文官方微调权重） | `zy125885/Vista-LLM-BLIP2` @ `b82e5b270c96` | 4.4GB | `shared_models/zy125885__Vista-LLM-BLIP2` | present |

## 评测

| ID | 用途 | 来源与版本锚点 | 体积 | 落点 | 状态 |
|---|---|---|---|---|---|
| `judge-qwen36-35b` | 本地 judge（用户 2026-12-01 指定替换 Llama-3.1-8B） | `Qwen/Qwen3.6-35B-A3B` @ `345d467b117d` | 67.0GB | `shared_models/Qwen__Qwen3.6-35B-A3B` | verified |

## 骨干模型

| ID | 用途 | 来源与版本锚点 | 体积 | 落点 | 状态 |
|---|---|---|---|---|---|
| `qwen3vl-4b` | 全部方法共用的统一骨干与 processor | `Qwen/Qwen3-VL-4B-Instruct` @ `ebb281ec70b0` | 8.3GB | `shared_models/Qwen__Qwen3-VL-4B-Instruct` | present |

## 未决问题

| 问题 | 影响 | 谁能答 |
|---|---|---|
| GPU 实例镜像地址与 tag | environment.image 只能填 UNKNOWN，check_env 无法核对 | 用户 |
| 远端的写权限（push 需要凭据） | 本地可提交，无法推送 | 用户 |

## 自检命令

``bash
source env.sh
python3 scripts/verify.py --strict        # L0-L3
python3 scripts/verify.py --deep          # 含权重 sha256
python3 scripts/selfcheck_gpu.py          # GPU 端 L4
``
