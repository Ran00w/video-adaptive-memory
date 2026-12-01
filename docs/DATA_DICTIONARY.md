# DATA DICTIONARY — EgoBlind（本项目实际使用的文件与字段）

所有路径以 `env.sh` 的变量为准，本文只写相对结构。

## 1. 标注与划分（`$EGOBLIND_ANN`）

| 文件 | 行数 | 视频数 | 视频 id 范围 | 用途 |
|---|---|---|---|---|
| `train.csv` | 2746 QA | 673 | 00000–00921 | **开发集**：校准预算参数 |
| `test.csv` | 2565 QA | 656 | 00923–01578 | **测试集**：只跑一次 |
| `test_half_release.csv` | 1283 QA | — | 同 test | 官方半公开划分（含答案），本项目不用 |
| `test_half_hold.csv` | 1283 QA | — | 同 test | 官方半公开划分（无答案，用于盲测提交），本项目不用 |
| `eval.py` | — | — | — | 官方 judge（OpenAI 版），本项目只复用其 prompt |
| `example_pred.jsonl` | 2565 行 | — | — | 官方预测文件格式示例 |

字段（train.csv / test.csv）：

- `question_id`：`v_<video_id>_<idx>`，例如 `v_00923_1`；**全局唯一**，作所有缓存/结果的 key。
- `video_name`：视频 id，3–5 位数字字符串；对应 `<video_id>.mp4`。
- `question`：盲人在场景中提出的问题（英文）。
- `answer0..answer3`：参考答案（≤4 条，可能为空串）；judge 判定"命中任意一条"即为对。
- `type`：问题类型。
- `start-time/s`：提问时刻 t（秒），past-only 截断依据。

**类型口径陷阱（必须归一化后再统计）**：

| test.csv 中的值 | train.csv 中的值 | 归一化后的报告名 |
|---|---|---|
| `navigation` | `local navigation and positioning` | Navigation |
| `information reading` / `Information reading`（2 条，大小写不一致） | `information reading` | Information Reading |
| `other resources` | `resource acquisition and others` | Other Resources |
| `social communication` | `communication and interaction` | Social Communication |
| `safety warnings` | `safety warnings` | Safety Warnings |
| `tool use` | `tool use` | Tool Use |

test.csv 分布：information reading 1164、safety warnings 619、navigation 386、other resources 173、tool use 149、social communication 72、Information reading 2。

## 2. 视频（`$EGOBLIND_TRAIN_VIDEOS` / `$EGOBLIND_TEST_VIDEOS`）

| 目录 | 文件数 | id 范围 | 体积 | 来源 |
|---|---|---|---|---|
| `train_videos/videos/` | 923（含 250 个未被 train.csv 引用的） | 00000–00922 | 53.4 GB | HF `DogNeverSleep/EgoBlind` 的 `Video/video_part_aa..ac`（3 段分卷 zip，需按序拼接） |
| `test_videos/split_*.zip` | 10 个 zip | — | 34.6 GB | 官方 Google Drive（`Videos/` 子目录） |
| `test_videos/videos/` | 656 | 00923–01578 | 约 34 GB | 上者解包 |

- 视频命名：`<video_id>.mp4`，0 填充到 5 位。
- 分卷 zip 拼接：`video_part_aa + ab + ac` 顺序 `cat` 后才是完整 zip（已解包，无需再做）。
- 测试集 10 个 split 内部各有子目录（`split_0/00923.mp4`），解包时**只取 basename**。

## 3. 时间分布（影响帧数）

- `start-time/s` 分布：train 0–308.75 s；test 需实测（见 `work/stats/frames_plan.csv`）。
- 帧协议：`n = clamp(ceil(t), 8, 64)`，等间隔取帧中心。t > 64 s 时等效帧率 < 1 fps，报告需标注。

## 4. 推理提示词（官方 blind-specific prompt，逐字复制自 `third_party/EgoBlind/finetune/convert.py`）

```
I will provide you with a video each time and one question; These questions are all questions raised by the blind person in the video from his own first-person perspective in the current scene. Your task is to answer the blind person's question which was posed in the last frame of the video. The answer needs to be based on the content of the picture and the objective characteristics that the blind person cannot see. If the question cannot be answered, you can say I don't know. Do not include Chinese characters in your response. The question is: {question}
```

- `{question}` 原样替换，不做改写。
- 视频占位符：Qwen 系用 `<video>`，LLaVA/VidCom² 系用 `<image>`（按模型决定，见各自实现）。
- 系统提示：无（与官方 finetune 一致，只有一轮 user）。

## 5. judge 提示词

逐字复制自 `$EGOBLIND_ANN/eval.py` 的 `content_system` + `content_list`，只把 `requests.post` 换成

    # 模型：Qwen/Qwen3.6-35B-A3B（@345d467b），bf16，temperature=0
    transformers.generate(messages=[system, user], temperature=0, max_new_tokens=64)

解析：`{'pred': 'yes'|'no', 'score': 0..5}`；文件另存原始输出以备复核。
