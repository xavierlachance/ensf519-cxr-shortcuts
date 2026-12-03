#!/bin/bash
# Queue the shortcut tests that retrain model B, 3 seeds each:
#   T1      B on a view-balanced training set (sick AP images dropped until AP and PA have the same rate of
#           any finding)                                             -> outputs/runs/B_T1_s<seed>/
#   T1rand  B with as many images with a finding dropped at random from both views (control for T1)
#                                                                     -> outputs/runs/B_T1rand_s<seed>/
#   T5      B with strong zoom and contrast augmentation              -> outputs/runs/B_T5_s<seed>/
# Each job trains, then evaluates on the test set. After each T1 and T5 training job, the no-retraining
# shortcut tests (talc/shortcuts.sbatch) run on it once it has finished successfully; if training fails,
# SLURM cancels that shortcut job (--kill-on-invalid-dep=yes).
#     bash talc/submit_retrain.sh                          # 9 training jobs + 6 shortcut jobs, about 8 h
#     SEEDS="0" TESTS="T1 T1rand" bash talc/submit_retrain.sh   # a subset
# Afterwards, wherever all runs are gathered: python -m cxr.summarize && python -m cxr.shortcuts report
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/slurm
train_args() {
    case "$1" in
        T1) echo "--balance-view balanced" ;;
        T5) echo "--augment strong" ;;
        T1rand) echo "--balance-view random" ;;
        *) return 1 ;;
    esac
}
for test in ${TESTS:-T1 T5 T1rand}; do  # check every name before submitting anything
    train_args "$test" >/dev/null || { echo "Unknown test ${test}: choose from T1 T5 T1rand" >&2; exit 1; }
done
for seed in ${SEEDS:-0 1 2}; do
    for test in ${TESTS:-T1 T5 T1rand}; do
        read -r -a args <<< "$(train_args "$test")"
        run="B_${test}_s${seed}"
        jid=$(sbatch --parsable --job-name="$run" talc/train.sbatch B "$seed" --run-name "$run" "${args[@]}")
        jid=${jid%%;*}  # --parsable prints "id" or "id;cluster"
        echo "Submitted ${run} as job ${jid}"
        if [ "$test" != "T1rand" ]; then
            sbatch --dependency="afterok:${jid}" --kill-on-invalid-dep=yes --job-name="shortcuts_${run}"                 talc/shortcuts.sbatch "$run"
        fi
    done
done
squeue -u "$USER"
