#!/bin/bash
# Pilot: models A and B on about 20,000 training images (seed 0), to measure the time per epoch and check
# the learning rates before the full runs. Results go to outputs/runs/{A,B}_s0_sub20000/.
#     bash talc/submit_pilot.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/slurm
for model in A B; do
    sbatch --job-name="${model}_pilot" talc/train.sbatch "$model" 0 --train-subset 20000
done
squeue -u "$USER"
