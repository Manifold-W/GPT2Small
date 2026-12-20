#!/usr/bin/env bash
# From nanoGPT root: bash dcu_trial/launch_owt_dcu.sh [resume]
set -eu
code=$(cd "$(dirname "$0")" && pwd -P)
test -f configurator.py && test -s data/openwebtext/train.bin && test -s data/openwebtext/val.bin || exit 1
test -s "$code/causal_softmax.so" && test -s "$code/libdcu_ce.so" || exit 1
export HOME="$(cd .. && pwd -P)"
export TMPDIR="$PWD/.seq_tmp" OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$TMPDIR/cache" WANDB_MODE=offline
export WANDB_CACHE_DIR="$TMPDIR/wandb-cache" WANDB_CONFIG_DIR="$TMPDIR/wandb-config"
export WANDB_DATA_DIR="$TMPDIR/wandb-data"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:1024
mkdir -p "$TMPDIR"
set +u
source /opt/dtk/env.sh
set -u
d=runs/owt-z100-b24
args=(--out_dir="$d" --wandb_run_name=gpt2-z100-b24 --batch_size=24
      --gradient_accumulation_steps=20 --query_tile=256 --recompute_attention=True
      --eval_iters=50 --rolling_interval=50)
case "${1:-scratch}" in
    scratch) mkdir "$d" ;;
    resume)
        test -s "$d/ckpt.pt" || exit 1
        if test -f "$d/train.pid" && kill -0 "$(cat "$d/train.pid")" 2>/dev/null; then
            echo 'Previous PID is still running'; exit 1
        fi
        args+=(--init_from=resume) ;;
    *) exit 2 ;;
esac
date -Is >> "$d/start.txt"
printf '%q ' python -u "$code/train_sequential.py" "$code/dcu_prefix.py" "${args[@]}" >> "$d/command.txt"
echo >> "$d/command.txt"
nohup python -u "$code/train_sequential.py" "$code/dcu_prefix.py" "${args[@]}" >>"$d/train.log" 2>&1 </dev/null &
echo $! | tee "$d/train.pid"
HIP_VISIBLE_DEVICES=-1 nohup python -u "$code/watch_best.py" "$d" >>"$d/watch_best.log" 2>&1 </dev/null &
