#!/bin/bash
# Trains one arm for one seed and writes $RUNS/main/NAME_sSEED:
#   DATA=... RUNS=... bash scripts/train.sh NAME SEED [extra train.py flags]
# NAME is an arm below; the prefix xl_ switches to Qwen3-1.7B, long_ to the 90000-step runs with EMA.
set -euo pipefail
: "${DATA:?set DATA}" "${RUNS:?set RUNS}"
name=$1 seed=$2
shift 2
CODE="$(cd "$(dirname "$0")/.." && pwd)/stepshare"

# settings shared by all arms (Suppl. Table S1)
COMMON=(--data "$DATA/coco256_100k_5cap" --steps 9000 --eval_every 1000 --n_val 512 --eval_bs 64 --grad_ckpt
        --t_dist logit_normal --t_mu 0.8 --t_sigma 0.8 --pred x --cap_drop 0.1)
SPLIT=(--adam_probe 50)  # StepShare: split the AdamW step every 50 steps
EXTRA=()
base=$name
case $base in
  xl_*) base=${base#xl_}; EXTRA+=(--lm Qwen/Qwen3-1.7B); SPLIT=() ;;  # the split's extra moments do not fit at 1.7B
  long_*) base=${base#long_}; EXTRA+=(--steps 90000 --eval_every 3000 --save_every 30000); SPLIT=() ;;
esac
case $base in
  gen)                 F=(--arm gen) ;;
  und)                 F=(--arm und); SPLIT=() ;;
  joint)               F=(--arm joint) ;;
  joint_w01)           F=(--arm joint --und_weight 0.1) ;;
  joint_w003)          F=(--arm joint --und_weight 0.03) ;;
  joint_w001)          F=(--arm joint --und_weight 0.01) ;;
  task)                F=(--arm joint --route task) ;;
  task_w01)            F=(--arm joint --route task --und_weight 0.1) ;;
  task_w003)           F=(--arm joint --route task --und_weight 0.03) ;;
  per_loss)            F=(--arm joint --clip_mode per_loss) ;;
  per_task_norm)       F=(--arm joint --clip_mode normalize) ;;
  per_task_adam)       F=(--arm joint --split_adam) ;;
  per_task_adam_lr05)  F=(--arm joint --split_adam --lr 5e-5) ;;
  modal)               F=(--arm joint --route modal --route_parts all --route_init scratch) ;;
  depth_1_003)         F=(--arm joint --und_weight 0.03 --und_weight_shallow 1.0) ;;
  depth_03_003)        F=(--arm joint --und_weight 0.03 --und_weight_shallow 0.3) ;;
  depth_003_1)         F=(--arm joint --und_weight 1.0 --und_weight_shallow 0.03) ;;
  ssadam)              F=(--arm joint --split_adam --gen_lr_shallow 0.3) ;;   # StepShare-Adam
  ssadam_b01)          F=(--arm joint --split_adam --gen_lr_shallow 0.1) ;;
  ratio_c3)            F=(--arm joint --clip_mode depth_ratio --rho_shallow 3 --rho_deep 1) ;;
  ratio_c10)           F=(--arm joint --clip_mode depth_ratio --rho_shallow 10 --rho_deep 1) ;;
  task_per_task_adam)  F=(--arm joint --route task --split_adam) ;;
  gen_lr3e5)           F=(--arm gen --lr 3e-5) ;;
  gen_lr1e5)           F=(--arm gen --lr 1e-5) ;;
  gen_lr5e6)           F=(--arm gen --lr 5e-6) ;;
  *) echo "unknown arm: $name" >&2; exit 1 ;;
esac
# the 90000-step generation and joint runs keep an EMA of the weights (loaded as RUN_DIR@ema)
if [[ $name == long_* && ${F[1]} != und ]]; then EXTRA+=(--ema 0.9999); fi

python "$CODE/train.py" "${COMMON[@]}" "${F[@]}" ${SPLIT[@]+"${SPLIT[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} \
  --seed "$seed" --out "$RUNS/main/${name}_s${seed}" "$@"
