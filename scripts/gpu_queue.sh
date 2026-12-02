#!/usr/bin/env bash
# Run a list of method:budget configs over the GPUs, one per card, refilling as slots free.
#   bash scripts/gpu_queue.sh "scissor:R50 vista:R50 dense:-"
set -u
cd "$(dirname "$0")/.."
source ./env.sh
test -n "${EGOBLIND_FRAMES:-}" || export EGOBLIND_FRAMES=/tmp/egoblind_frames

JOBS="$*"
mapfile -t GPU_ARR < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d " ")
N=${#GPU_ARR[@]}
declare -a BUSY

free_gpu() {
  for i in "${!GPU_ARR[@]}"; do
    pid="${BUSY[$i]:-}"
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$i"; return; fi
  done
  echo ""
}

for cfg in $JOBS; do
  while :; do
    slot=$(free_gpu)
    [ -n "$slot" ] && break
    wait -n || true
  done
  gpu=${GPU_ARR[$slot]}
  m="${cfg%%:*}" b="${cfg##*:}"
  if [ "$b" = "-" ]; then
    out="work/runs/${m}"; extra="--budget R100"
  else
    out="work/runs/${m}_${b}"; extra="--budget ${b}"
  fi
  echo "[gpu$gpu] start $cfg -> $out"
  python3 scripts/run_method.py --method "$m" $extra --device "cuda:$gpu" --out "$out" \
    >> "logs/run_${m}_${b}.log" 2>&1 &
  BUSY[$slot]=$!
done
wait
echo "all configs finished"
