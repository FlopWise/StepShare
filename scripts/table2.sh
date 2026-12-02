#!/bin/bash
# Trains and evaluates the arms of Table 2 and prints the table. Runs are independent; on a cluster, submit each
# scripts/train.sh call as its own job instead of running this loop.
#   DATA=... RUNS=... bash scripts/table2.sh
set -euo pipefail
: "${DATA:?set DATA}" "${RUNS:?set RUNS}"
cd "$(dirname "$0")/.."
FIVE="gen und joint joint_w003 task task_w003 ssadam"
THREE="joint_w01 joint_w001 task_w01 per_loss per_task_norm per_task_adam modal depth_1_003 depth_03_003 depth_003_1"
for s in 0 1 2 3 4; do
  arms=$FIVE
  [ "$s" -le 2 ] && arms="$arms $THREE"
  runs=()
  for a in $arms; do
    [ -f "$RUNS/main/${a}_s$s/final.pt" ] || bash scripts/train.sh "$a" "$s"
    runs+=("$RUNS/main/${a}_s$s")
  done
  bash scripts/evaluate.sh "main_s$s" "${runs[@]}"
done
args=()
for a in joint_w01 joint_w003 joint_w001 task task_w01 task_w003 per_loss per_task_norm per_task_adam modal \
         depth_1_003 depth_03_003 depth_003_1 ssadam; do
  args+=(--arm "$a=main/${a}_s{s}")
done
python stepshare/report.py --runs_root "$RUNS" --sample "$RUNS"/sample/main_s*.json --probe "$RUNS"/probe/main_s*.json \
  --seeds 0 1 2 3 4 --gen 'main/gen_s{s}' --dense 'main/joint_s{s}' --und 'main/und_s{s}' "${args[@]}"
