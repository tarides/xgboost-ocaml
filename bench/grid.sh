#!/bin/sh
# Runs the W1-W9 grid on every layer that has the workload, ROUNDS times,
# with OMP_NUM_THREADS=$THREADS pinned to cores 0..THREADS-1.
#
# Usage, from the source root:
#   make -C bin/c_reference && opam exec -- dune build bench
#   sh bench/grid.sh                       # writes bench/results/grid-<date>.csv
#
# Environment: OUT (CSV path), THREADS (default 4), ROUNDS (default 3),
# PYTHON (default bench/python/.venv/bin/python, else python3; it needs
# xgboost==3.0.* and numpy, plus scipy for W6).
#
# Report the lowest min_ms per (layer, workload) across rounds; see
# bench/README.md for the ground rules.
set -eu

THREADS=${THREADS:-4}
ROUNDS=${ROUNDS:-3}
OUT=${OUT:-bench/results/grid-$(date +%Y%m%d-%H%M%S).csv}
if [ -z "${PYTHON:-}" ]; then
  if [ -x bench/python/.venv/bin/python ]; then
    PYTHON=bench/python/.venv/bin/python
  else
    PYTHON=python3
  fi
fi

export OMP_NUM_THREADS="$THREADS" NO_HEADER=1
PIN="taskset -c 0-$((THREADS - 1))"
COMMON="--repeat 5 --warmup 2"

flags() {
  case $1 in
    W2 | W3 | W9) echo "--rows 100000 --cols 50 --iters 30" ;;
    W4) echo "--rows 10000 --cols 50 --iters 30" ;;
    W7) echo "--rows 100000 --cols 50 --iters 10" ;;
    *) echo "" ;; # W1, W5, W6: harness defaults
  esac
}

layer_cmd() {
  case $1 in
    c) echo "./bin/c_reference/perf" ;;
    bindings) echo "./_build/default/bench/bindings/perf.exe" ;;
    ocaml) echo "./_build/default/bench/xgboost/perf.exe" ;;
    python) echo "$PYTHON -I bench/python/perf.py" ;;
  esac
}

mkdir -p "$(dirname "$OUT")"
echo "round,layer,workload,rows,cols,iters,density,repeat,min_ms,mean_ms,max_ms" >"$OUT"
round=1
while [ "$round" -le "$ROUNDS" ]; do
  for w in W1 W2 W3 W4 W5 W6 W7 W9; do
    case $w in
      W7 | W9) layers="ocaml" ;;
      *) layers="c bindings ocaml python" ;;
    esac
    for l in $layers; do
      # shellcheck disable=SC2046 # word splitting of the command and flags is intended
      line=$($PIN $(layer_cmd "$l") --workload "$w" $(flags "$w") $COMMON | grep "^$w,")
      echo "$round,$l,$line" | tee -a "$OUT"
    done
  done
  round=$((round + 1))
done
echo "wrote $OUT"
