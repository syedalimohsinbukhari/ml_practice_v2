#!/usr/bin/env bash
# Pre-registered retrain queue (preregistration_retrain.md). One process per GPU; finished runs are skipped,
# so the same command resumes after an interruption.
#   setsid nohup bash experiments/phic_psi_poc-redo/retrain_run_all.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
D=experiments/phic_psi_poc-redo; L=$D/retrain_output/logs; mkdir -p "$L"
export TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true
jobs_file=$L/queue.txt; : > "$jobs_file"
for seed in 101 202 303; do for arm in H P R M; do for trunk in cnn_attention tcn; do echo "$arm $trunk $seed" >> "$jobs_file"; done; done
  [ $seed = 101 ] && for arm in H R M; do for trunk in cnn_attention tcn; do echo "$arm $trunk $seed --clean" >> "$jobs_file"; done; done
done
worker() {
  while true; do
    job=$(flock "$jobs_file" bash -c 'head -1 "$0"; sed -i 1d "$0"' "$jobs_file"); [ -z "$job" ] && break
    set -- $job; name=$1_$2_s$3${4:+_clean}
    ls runs/phic_psi_retrain/$name/*/final.weights.h5 > /dev/null 2>&1 && { echo "$(date -Is) skip $name" >> "$L/queue.log"; continue; }
    echo "$(date -Is) gpu$GPU start $name" >> "$L/queue.log"
    CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python $D/retrain_train.py --arm $1 --trunk $2 --seed $3 $4 > "$L/$name.txt" 2>&1
    echo "$(date -Is) gpu$GPU exit $? $name" >> "$L/queue.log"
  done
}
for GPU in 0 1; do worker & done; wait
echo "$(date -Is) queue finished" >> "$L/queue.log"
