#!/bin/bash
#SBATCH --job-name=cxr
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm/%x-%j.out
#
# Train one model, then evaluate it on the full test set. Submit from the repo folder:
#     sbatch --job-name=B_s0 talc/train.sbatch B 0
#     sbatch --job-name=A_pilot talc/train.sbatch A 0 --train-subset 20000
# Extra arguments go to `python -m cxr.train`. If a job hits the time limit, submit the same command
# again: it resumes from the last finished epoch (and only re-evaluates if training was already done).
set -euo pipefail
MODEL=${1:?usage: sbatch talc/train.sbatch MODEL SEED [train arguments]}
SEED=${2:?usage: sbatch talc/train.sbatch MODEL SEED [train arguments]}
shift 2

cd "${SLURM_SUBMIT_DIR:-.}"
module load python/3.14.6
module load cuda/12.6.2
source .venv/bin/activate
export PYTHONUNBUFFERED=1

echo "Job ${SLURM_JOB_ID:-local} on $(hostname): model ${MODEL}, seed ${SEED}, extra arguments: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

python -m cxr.train --model "$MODEL" --seed "$SEED" --resume --evaluate "$@"
