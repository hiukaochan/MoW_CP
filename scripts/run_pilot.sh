#!/usr/bin/env bash
# Pilot experiment: 8 tasks (CIFAR-10 skipped: no fine-tuned checkpoint), CLIP ViT-B/32,
# MoW-Merging with layer-wise AdaMerging++ fitted on D_fit only, m = 5, tau = 2, eps = 0.3,
# alpha in {0.05, ..., 0.50}, R = 5 seeds (each seed redraws the split and refits gate and AdaMerging++).
#
#   bash scripts/run_pilot.sh            # from the MoW_CP root
#   SEEDS="0 1" bash scripts/run_pilot.sh
#   GATE_ALGO=A2 bash scripts/run_pilot.sh   # gate trained with Alg. A2 (runs pilot_a2_s<seed>)
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=${SEEDS:-"0 1 2 3 4"}
ALPHAS="0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50"
TAU=2
GATE_ALGO=${GATE_ALGO:-A}
PREFIX=pilot; [ "$GATE_ALGO" = A2 ] && PREFIX=pilot_a2
RUNS=()
stage() { echo "[$(date +%T)] $*"; }
for s in $SEEDS; do
  run=${PREFIX}_s$s
  RUNS+=("$run")
  stage "seed $s: fit (gate, dynamic layers, AdaMerging++)"
  python src/main_fit.py --model ViT-B-32 --static adamergingpp --m 5 --eps 0.3 --cal-rule half \
    --gate-algo "$GATE_ALGO" --tau $TAU --merge-device cuda --seed "$s" --run "$run"
  stage "seed $s: forward"
  python src/main_forward.py --run "$run"
  stage "seed $s: conformal"
  python src/main_conformal.py --run "$run" --tau $TAU --alpha $ALPHAS --seed "$s"
done
stage "report over ${RUNS[*]}"
python src/report.py --runs "${RUNS[@]}" --tau $TAU --out outputs/${PREFIX}_report
stage "done"
