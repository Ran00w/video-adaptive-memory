#!/usr/bin/env bash
# Run the test-set matrix: 6 methods x {R50,R25} + dense, one config per GPU.
#   bash scripts/run_all.sh [--methods "twostage vista"] [--budgets R50] [--no-dense]
set -u
cd "$(dirname "$0")/.."
source ./env.sh

METHODS="pruemerge scissor eadaprune twostage vidcom2 vista"
BUDGETS="R50 R25"
EXTRA="dense"
while [ $# -gt 0 ]; do
  case "$1" in
    --methods) METHODS="$2"; shift 2;;
    --budgets) BUDGETS="$2"; shift 2;;
    --no-dense) EXTRA=""; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

QUEUE=()
for m in $METHODS; do for b in $BUDGETS; do QUEUE+=("$m:$b"); done; done
for d in $EXTRA; do QUEUE+=("$d:-"); done

mapfile -t GPU_ARR < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d " ")
N=${#GPU_ARR[@]}
echo "queue: ${#QUEUE[@]} configs over $N GPUs"

run_one() {
  local cfg="$1" gpu="$2"
  local m="${cfg%%:*}" b="${cfg##*:}"
  local out="work/runs/${m}_${b}" extra=""
  [ "$b" = "-" ] && out="work/runs/${m}"
  [ "$b" != "-" ] && extra="--budget $b"
  echo "[gpu$gpu] start $cfg -> $out"
  python3 scripts/run_method.py --method "$m" $extra --device "cuda:$gpu" --out "$out" \
    >> "logs/run_${m}_${b}.log" 2>&1
}

i=0
for cfg in "${QUEUE[@]}"; do
  run_one "$cfg" "${GPU_ARR[$((i % N))]}" &
  i=$((i+1))
  if [ $((i % N)) -eq 0 ]; then wait; fi
done
wait
echo "all configs finished"
