#!/bin/bash
# Queue the must-have runs: seed 0 of every model first (so a full set of results arrives early),
# then seeds 1 and 2. Each job trains, then evaluates on the test set.
#     bash talc/submit_must_have.sh                         # A, B, C, C_noview x seeds 0 1 2 = 12 jobs
#     MODELS="B C" SEEDS="1 2" bash talc/submit_must_have.sh  # a subset (e.g. split between teammates)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/slurm
for seed in ${SEEDS:-0 1 2}; do
    for model in ${MODELS:-A B C C_noview}; do
        sbatch --job-name="${model}_s${seed}" talc/train.sbatch "$model" "$seed"
    done
done
squeue -u "$USER"
