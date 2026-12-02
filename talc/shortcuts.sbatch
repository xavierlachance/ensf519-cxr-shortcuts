#!/bin/bash
#SBATCH --job-name=shortcuts
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm/%x-%j.out
#
# Shortcut tests that need no retraining (T2a border masking, T3b view probe on frozen features, T4 box vs
# random masking, Grad-CAM vs radiologist boxes) for one trained run; results go into its run folder.
# 2 CPUs: TALC's GPU QOS allows each user at most 2 CPUs and 1 GPU at a time. Submit from the repo folder:
#     sbatch --job-name=shortcuts_B_s0 talc/shortcuts.sbatch B_s0
# Extra arguments go to `python -m cxr.shortcuts all`. Needs data/nih/processed/bbox.csv for T4 and Grad-CAM.
set -euo pipefail
RUN=${1:?usage: sbatch talc/shortcuts.sbatch RUN [shortcuts arguments]}
shift

cd "${SLURM_SUBMIT_DIR:-.}"
module load python/3.14.6
module load cuda/12.6.2
source .venv/bin/activate
export PYTHONUNBUFFERED=1

echo "Job ${SLURM_JOB_ID:-local} on $(hostname): shortcut tests for ${RUN}, extra arguments: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

python -m cxr.shortcuts all --run "outputs/runs/${RUN}" "$@"
