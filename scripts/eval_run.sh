#!/bin/sh
# Usage: scripts/eval_run.sh RUN_ID TAG OBS FRAMES COLOR WORKER
# Copies the final policy of a finished run to models/ and runs the full evaluation:
# main comparison (200 episodes, 4 robots, with probe data), then the density sweep (2/4/8/12 robots).
RUN=$1; TAG=$2; OBS=$3; FRAMES=$4; COLOR=$5; W=$6
cd "$(dirname "$0")/.."
PY=.venv-ml/Scripts/python.exe
cp runs/results/$RUN/WarehouseNav.onnx models/$RUN.onnx || exit 1
$PY scripts/evaluate.py --model models/$RUN.onnx --obs $OBS --frames $FRAMES --color $COLOR --robots 4 --episodes 200 \
  --tag $TAG --out runs/eval/main_$TAG.csv --worker $W --probe-out runs/eval/probe_$TAG.npz --save-frames 60 2>&1 | tail -1
for n in 2 4 8 12; do
  $PY scripts/evaluate.py --model models/$RUN.onnx --obs $OBS --frames $FRAMES --color $COLOR --robots $n --episodes 100 \
    --tag ${TAG}_r$n --out runs/eval/density_${TAG}_r$n.csv --worker $W 2>&1 | tail -1
done
echo "evaluated $RUN"
