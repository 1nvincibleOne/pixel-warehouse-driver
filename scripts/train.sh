#!/bin/sh
# Usage: scripts/train.sh RUN_ID CONFIG OBS FRAMES SEED BASE_PORT [MAX_STEPS]
# Trains one variant with ML-Agents PPO against the built Unity environment.
RUN=$1; CFG=$2; OBS=$3; FRAMES=$4; SEED=$5; PORT=$6; STEPS=${7:-1000000}
cd "$(dirname "$0")/.."
[ -n "$RESUME" ] || sed "s/max_steps: .*/max_steps: $STEPS/" configs/$CFG.yaml > runs/logs/$RUN.yaml
NOGFX=""; [ "$OBS" = "rays" ] && NOGFX="--no-graphics"
.venv-ml/Scripts/python.exe -m mlagents.trainers.learn runs/logs/$RUN.yaml --env=${BUILD:-Build}/WarehouseNav.exe \
  --num-envs=4 --run-id=$RUN --results-dir=runs/results --base-port=$PORT --seed=$SEED \
  --torch-device=cuda ${RESUME:+--resume} $([ -n "$RESUME" ] || echo --force) $NOGFX \
  --env-args --obs $OBS --frames $FRAMES --areas 8 --seed $SEED >> runs/logs/$RUN.txt 2>&1
echo "finished $RUN exit $?" >> runs/logs/$RUN.txt
