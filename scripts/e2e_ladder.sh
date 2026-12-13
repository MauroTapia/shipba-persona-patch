#!/usr/bin/env bash
# End-to-end ladder for the resource-pull flow, smallest to largest. Stops at the first step that fails.
#
#   split-lora nodes <mac>.local https://<kaggle-1>.trycloudflare.com https://<kaggle-2>.trycloudflare.com   # once: saves the pool
#   scripts/e2e_ladder.sh          # all steps
#   scripts/e2e_ladder.sh 3        # resume from step 3
#
# Steps: 0 pool · 1 dry run (plans, nothing requested) · 2 toy · 3 qwen3.5-2b · 4 qwen3.5-4b · 5 qwen3.8-27b
# Knobs (env): MY_MEM=11  STEPS=5  ACCUM=2  LAST=5 (stop after this step)
#              CUTS_4B / CUTS_27B: forced cuts, e.g. to reuse slices already in ~/.cache/split-lora ("" = let the planner cut)
set -euo pipefail
cd "$(dirname "$0")/.."

FROM=${1:-0}
LAST=${LAST:-5}
MEM=${MY_MEM:-11}
OUT="e2e-results/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
TRAIN=(--my-mem "$MEM" --train-data examples/json_task_train.jsonl --eval-data examples/json_task_heldout.jsonl --steps "${STEPS:-5}" --grad-accum "${ACCUM:-2}")

PEERS=$(split-lora nodes --json | python3 -c 'import json,sys; print(",".join(n["url"] for n in json.load(sys.stdin)["nodes"] if n["url"]))')
NPEERS=$(echo "$PEERS" | tr ',' '\n' | grep -c . || true)
if [ "$NPEERS" = 3 ]; then  # Smoke + Mac + 2 GPUs: cuts that reuse Smoke's cached slices (0:11 of the 4B, 0:24 of the 27B)
  CUTS_4B=${CUTS_4B-11,17,25}
  CUTS_27B=${CUTS_27B-24,36,50}
fi
cuts() { [ -n "${1:-}" ] && echo "--cuts $1" || true; }

step() {
  local n=$1 title=$2; shift 2
  if [ "$n" -lt "$FROM" ] || [ "$n" -gt "$LAST" ]; then return 0; fi
  printf '\n\033[1m=== paso %s · %s ===\033[0m\n' "$n" "$title"
  local t0=$SECONDS
  "$@"
  printf '\033[32m=== paso %s OK (%ss) ===\033[0m\n' "$n" "$((SECONDS - t0))"
}

plans() {
  for m in qwen3.5-2b qwen3.5-4b qwen3.8-27b; do
    case $m in qwen3.5-4b) c=$(cuts "${CUTS_4B:-}");; qwen3.8-27b) c=$(cuts "${CUTS_27B:-}");; *) c="";; esac
    # shellcheck disable=SC2086
    split-lora plan --model "$m" --peers "$PEERS" --my-mem "$MEM" $c
  done
}

echo "pool: $NPEERS peers · resultados en $OUT"
step 0 "pool: quién está conectado" split-lora nodes
step 1 "dry run: el corte de cada modelo, sin pedir memoria" plans
step 2 "toy por toda la cadena" split-lora pull --toy --steps 10 --prompt hola --json-out "$OUT/2-toy.json"
step 3 "Qwen3.5-2B" split-lora pull --model qwen3.5-2b "${TRAIN[@]}" --json-out "$OUT/3-qwen3.5-2b.json"
# shellcheck disable=SC2046
step 4 "Qwen3.5-4B" split-lora pull --model qwen3.5-4b "${TRAIN[@]}" $(cuts "${CUTS_4B:-}") --json-out "$OUT/4-qwen3.5-4b.json"
# shellcheck disable=SC2046
step 5 "Qwen3.8-27B" split-lora pull --model qwen3.8-27b "${TRAIN[@]}" $(cuts "${CUTS_27B:-}") --json-out "$OUT/5-qwen3.8-27b.json"
printf '\n\033[1mEscalera completa.\033[0m Resultados (planes, losses) en %s\n' "$OUT"
