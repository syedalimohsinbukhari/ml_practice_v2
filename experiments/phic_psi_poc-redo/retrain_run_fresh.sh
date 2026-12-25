#!/usr/bin/env bash
# Exploratory fresh-noise queue (exploratory_fresh_noise.md). One process per GPU; finished runs are skipped,
# so the same command resumes after an interruption.
#   setsid nohup bash experiments/phic_psi_poc-redo/retrain_run_fresh.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
D=experiments/phic_psi_poc-redo; L=$D/retrain_output/logs_fresh; mkdir -p "$L"
export TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true
jobs_file=$L/queue.txt; : > "$jobs_file"
for trunk in cnn_attention tcn; do for seed in 101 202 303; do for arm in H M R; do echo "$arm $trunk $seed --fresh" >> "$jobs_file"; done; done; done
worker() {
  while true; do
    job=$(flock "$jobs_file" bash -c 'head -1 "$0"; sed -i 1d "$0"' "$jobs_file"); [ -z "$job" ] && break
    set -- $job; name=$1_$2_s$3${4:+_fresh}
    ls runs/phic_psi_retrain_fresh/$name/*/final.weights.h5 > /dev/null 2>&1 && { echo "$(date -Is) skip $name" >> "$L/queue.log"; continue; }
    echo "$(date -Is) gpu$GPU start $name" >> "$L/queue.log"
    CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python $D/retrain_train.py --arm $1 --trunk $2 --seed $3 $4 > "$L/$name.txt" 2>&1
    echo "$(date -Is) gpu$GPU exit $? $name" >> "$L/queue.log"
  done
}
for GPU in 0 1; do worker & done; wait
echo "$(date -Is) queue finished" >> "$L/queue.log"
