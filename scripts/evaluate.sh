#!/bin/bash
# FID at guidance scales 1 and 4 and the layer-wise COCO and ImageNet-100 probes for a set of runs:
#   DATA=... RUNS=... bash scripts/evaluate.sh TAG RUN_DIR [RUN_DIR ...]
# writes $RUNS/sample/TAG.json and $RUNS/probe/TAG.json. Understanding-only runs cannot sample and are only probed.
set -euo pipefail
: "${DATA:?set DATA}" "${RUNS:?set RUNS}"
tag=$1
shift
CODE="$(cd "$(dirname "$0")/.." && pwd)/stepshare"
mkdir -p "$RUNS/sample" "$RUNS/probe"
gen_runs=()
for r in "$@"; do
  [ "$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['arm'])" "$r/args.json")" = und ] || gen_runs+=("$r")
done
if [ ${#gen_runs[@]} -gt 0 ]; then
  python "$CODE/sample.py" --runs "${gen_runs[@]}" --data "$DATA/coco256_100k_5cap" \
    --ref "$DATA/probe/coco/train_x.npy" "$DATA/probe/coco/test_x.npy" --cfg 1 4 --out "$RUNS/sample/$tag.json"
fi
python "$CODE/probe.py" --runs "$@" --data "$DATA/probe" --out "$RUNS/probe/$tag.json"
