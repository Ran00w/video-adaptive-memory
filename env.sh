#!/usr/bin/env bash
# env.sh — 唯一的路径事实源。GPU 端挂载点不同时，只改这个文件（或直接 export 覆盖）。
#   source env.sh
#   python3 scripts/verify.py --strict

# ---------------------------------------------------------------- 共享存储根
# 本机（CPU 备料机）：/apdcephfs/ryyanli
# GPU 端若不是这个前缀，改成 GPU 上的实际前缀即可，其余变量会跟着变。
# 默认根目录按机器自动选择（两侧挂载前缀不同）：GPU 端 /apdcephfs/private_ryyanli，备料机 /apdcephfs/ryyanli。
# 两侧共享同一套存储；显式 export SHARED_ROOT=... 可覆盖。
if [ -z "${SHARED_ROOT:-}" ]; then
  if [ -d /apdcephfs/private_ryyanli/models ]; then export SHARED_ROOT=/apdcephfs/private_ryyanli
  else export SHARED_ROOT=/apdcephfs/ryyanli; fi
fi

export SHARED_MODELS="${SHARED_MODELS:-$SHARED_ROOT/models}"
export SHARED_DATA="${SHARED_DATA:-$SHARED_ROOT/data}"
export SHARED_CACHE="${SHARED_CACHE:-$SHARED_ROOT/cache}"

# ---------------------------------------------------------------- 项目
export PROJECT="${PROJECT:-$SHARED_ROOT/video-adaptive-infer}"
export THIRD_PARTY="$PROJECT/third_party"
export WORK="${WORK:-$PROJECT/work}"
export REFS="$PROJECT/refs"

# ---------------------------------------------------------------- 模型
export BACKBONE_MODEL="${BACKBONE_MODEL:-$SHARED_MODELS/Qwen__Qwen3-VL-4B-Instruct}"
export BACKBONE_REVISION="ebb281ec70b05090aa6165b016eac8ec08e71b17"
export VISTA_BLIP2="${VISTA_BLIP2:-$SHARED_MODELS/zy125885__Vista-LLM-BLIP2}"
export VISTA_BLIP2_REVISION="b82e5b270c96a3e77aa38bfd04a7dbf20892f693"
export JUDGE_MODEL="${JUDGE_MODEL:-$SHARED_MODELS/Qwen__Qwen3.6-35B-A3B}"
export JUDGE_MODEL_REVISION="345d467b117d1fd5eda9b879a5988de9ae5f47a7"

# ---------------------------------------------------------------- 数据
export EGOBLIND="${EGOBLIND:-$SHARED_DATA/EgoBlind}"
export EGOBLIND_ANN="$EGOBLIND/annotations"
export EGOBLIND_TRAIN_VIDEOS="$EGOBLIND/videos"
export EGOBLIND_TEST_ZIPS="$EGOBLIND/test_raw/Videos"
export EGOBLIND_TEST_VIDEOS="$EGOBLIND/test_videos"
export EGOBLIND_FRAMES="${EGOBLIND_FRAMES:-$SHARED_CACHE/egoblind_frames}"

# ---------------------------------------------------------------- 第二基准 MVBench（可选）
export MVBENCH="${MVBENCH:-$SHARED_DATA/MVBench}"
export MVBENCH_ANN="$MVBENCH/json"            # 20 个 task json，每个 200 条
export MVBENCH_ZIPS="$MVBENCH/video"          # 官方分卷 zip（解包后可删）
export MVBENCH_VIDEOS="$MVBENCH/videos"       # 解包后的扁平目录，按 task→子目录映射

# ---------------------------------------------------------------- 运行
export PYTHON="${PYTHON:-python3}"
export HF_HOME="${HF_HOME:-$SHARED_CACHE/hf}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

# ---------------------------------------------------------------- 自检
if [ "${BASH_SOURCE[0]}" != "$0" ]; then
  echo "env: SHARED_ROOT=$SHARED_ROOT"
  echo "env: PROJECT=$PROJECT"
  for v in BACKBONE_MODEL VISTA_BLIP2 JUDGE_MODEL EGOBLIND_ANN EGOBLIND_TRAIN_VIDEOS EGOBLIND_TEST_ZIPS MVBENCH_ANN MVBENCH_VIDEOS; do
    p="${!v}"
    if [ -e "$p" ]; then echo "  ok   $v"; else echo "  MISS $v -> $p"; fi
  done
fi
