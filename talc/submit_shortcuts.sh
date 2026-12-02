#!/bin/bash
# Queue the no-retraining shortcut tests for trained runs (one GPU job each; SLURM runs a user's GPU jobs one
# after another, so all can be submitted at once). Runs without best.pt yet are skipped.
#     bash talc/submit_shortcuts.sh                       # A_s0 A_s1 A_s2 B_s0 B_s1 B_s2
#     RUNS="B_s0 B_s1" bash talc/submit_shortcuts.sh      # a subset
# Afterwards, wherever all runs are gathered: python -m cxr.summarize && python -m cxr.shortcuts report
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/slurm
for run in ${RUNS:-A_s0 A_s1 A_s2 B_s0 B_s1 B_s2}; do
    if [ ! -f "outputs/runs/${run}/best.pt" ]; then
        echo "Skipping ${run}: outputs/runs/${run}/best.pt not found (not trained yet?)"
        continue
    fi
    sbatch --job-name="shortcuts_${run}" talc/shortcuts.sbatch "$run"
done
squeue -u "$USER"
