#!/usr/bin/env bash
# Comparison table: static and dynamic merging baselines, MoW (m = 5, 10) and Ours (m = 10, A2 gate),
# per-task accuracy (head of the gate's top task), Avg and Fairness, mean ± sd over seeds.
#
#   bash scripts/run_table.sh                              # ViT-B-32, seeds 0-4, every method
#   MODEL=ViT-L-14 bash scripts/run_table.sh
#   SEEDS="0" METHODS="task_arithmetic smile" bash scripts/run_table.sh
#   SEEDS="0" METHODS="" MOW=ours bash scripts/run_table.sh     # empty METHODS / MOW: none (unset: all)
#   LIMIT=200 SEEDS=0 OUT=outputs_smoke bash scripts/run_table.sh   # quick end-to-end check
#
# Every step is skipped when its output exists, so the script can be re-run after an interruption.
# Results: $OUT/$MODEL/table.{md,tex,png,csv}.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${MODEL:-ViT-B-32}
SEEDS=${SEEDS:-"0 1 2 3 4"}
OUT=${OUT:-outputs}
METHODS=${METHODS-"individual weight_average task_arithmetic ties fisher regmean adamerging adamergingpp smile wemoe ewemoe mingle free mtl"}
MOW=${MOW-"mow_m5 mow_m10 ours"}
DEVICE=${DEVICE:-cuda:0}
MERGE_DEVICE=${MERGE_DEVICE:-cuda}
LIMIT_ARG=(); [ -n "${LIMIT:-}" ] && LIMIT_ARG=(--limit-per-task "$LIMIT")
FIT_WORKERS_ARG=(); [ -n "${FIT_WORKERS:-}" ] && FIT_WORKERS_ARG=(--fit-workers "$FIT_WORKERS")  # 0 for ViT-L-14
SMOKE_FIT=(); SMOKE_BASE=()
if [ -n "${LIMIT:-}" ]; then  # a few optimisation steps only: checks the plumbing, not the numbers
  SMOKE_FIT=(--adamerging-steps 5 --gating-epochs 1)
  SMOKE_BASE=(--adamerging-steps 5 --wemoe-steps 5 --mtl-steps 5 --mtl-warmup 1 --mingle-steps 2)
fi
EPS=0.3; TAU=2
stage() { echo "[$(date +%T)] $*"; }
common=(--model "$MODEL" --out-root "$OUT" --device "$DEVICE" --cal-rule half ${LIMIT_ARG[@]+"${LIMIT_ARG[@]}"}
        ${FIT_WORKERS_ARG[@]+"${FIT_WORKERS_ARG[@]}"})

for s in $SEEDS; do
  gates=$OUT/$MODEL/gates
  for algo in A A2; do
    ckpt=$gates/s${s}_${algo}.pt
    if [ ! -f "$ckpt" ]; then
      stage "$MODEL seed $s: gate $algo"
      python src/main_fit.py "${common[@]}" --seed "$s" --run "$MODEL/gates/log_s${s}_${algo}" --eps $EPS \
        --gate-algo $algo --tau $TAU --gate-ckpt "$ckpt" --gate-only ${SMOKE_FIT[@]+"${SMOKE_FIT[@]}"}
    fi
  done

  for run in $MOW; do
    dir=$OUT/$MODEL/${run}_s$s
    [ -f "$dir/cache.npz" ] && continue
    case $run in
      mow_m5)  m=5;  algo=A ;;
      mow_m10) m=10; algo=A ;;
      ours)    m=10; algo=A2 ;;
    esac
    stage "$MODEL seed $s: $run (m = $m, gate $algo)"
    python src/main_fit.py "${common[@]}" --seed "$s" --run "$MODEL/${run}_s$s" --m $m --eps $EPS --tau $TAU \
      --gate-algo $algo --gate-ckpt "$gates/s${s}_${algo}.pt" --static adamergingpp --merge-device "$MERGE_DEVICE" \
      --static-from "$OUT/$MODEL/mow_m5_s$s/predictor.pt" ${SMOKE_FIT[@]+"${SMOKE_FIT[@]}"}
    python src/main_forward.py --out-root "$OUT" --device "$DEVICE" --run "$MODEL/${run}_s$s"
  done

  for method in $METHODS; do
    [ -f "$OUT/$MODEL/$method/s$s/metrics.json" ] && continue
    stage "$MODEL seed $s: $method"
    python src/main_baseline.py "${common[@]}" --seed "$s" --method "$method" --merge-device "$MERGE_DEVICE" \
      ${SMOKE_BASE[@]+"${SMOKE_BASE[@]}"}
  done
done

stage "$MODEL: table"
python src/main_table.py --model "$MODEL" --out-root "$OUT" --seeds $SEEDS
stage "done"
