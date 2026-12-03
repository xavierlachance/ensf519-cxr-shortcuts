"""Train one model on the preprocessed data.

    python -m cxr.train --model B --seed 0
    python -m cxr.train --model A --seed 0 --train-subset 20000          # pilot on about 20k images
    python -m cxr.train --model B --seed 0 --resume                      # continue after a time limit
    python -m cxr.train --model baseline --seed 0 --evaluate             # needs only metadata.csv
    python -m cxr.train --model B --seed 0 --run-name B_T1_s0 --balance-view balanced   # shortcut test T1
    python -m cxr.train --model B --seed 0 --run-name B_T5_s0 --augment strong          # shortcut test T5

Runs are saved in outputs/runs/<model>[_<balance>][_<augment>]_s<seed>[_sub<N>]/ (or $CXR_RUNS_DIR). --evaluate runs cxr.evaluate
on the full test set when training ends. Give runs that change a setting their own --run-name (B_T1_s0, not
B_s0), so cxr.summarize groups them as their own experiment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cxr.augment import PRESETS
from cxr.config import runs_dir
from cxr.data import BALANCE_VIEW_MODES, load_processed
from cxr.engine import TrainConfig, fit
from cxr.evaluate import evaluate_run, print_metrics
from cxr.models import MODEL_NAMES, USES_IMAGES
from cxr.utils import get_device


def default_run_name(cfg: TrainConfig) -> str:
    """<model>[_<balance>][_<augment>]_s<seed>[_sub<N>]: settings that differ from the model's defaults (T1
    balancing, another augmentation) go into the name, so such runs never pass as seeds of the plain model."""
    tags = [cfg.balance_view] if cfg.balance_view != "none" else []
    if cfg.augment != TrainConfig.for_model(cfg.model).augment:
        tags.append(cfg.augment)
    name = "_".join([cfg.model, *tags, f"s{cfg.seed}"])
    if cfg.train_subset:
        name += f"_sub{cfg.train_subset}"
    return name


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=None, help="processed data folder (default: data/nih/processed)")
    parser.add_argument("--runs-dir", type=Path, default=None, help="where runs are saved (default: outputs/runs)")
    parser.add_argument("--run-name", default=None, help="default: <model>[_<balance>][_<augment>]_s<seed>[_sub<N>]")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt in the run folder")
    parser.add_argument("--evaluate", action="store_true", help="evaluate on the test set after training")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, help="peak learning rate")
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--augment", choices=sorted(PRESETS))
    parser.add_argument("--train-subset", type=int, help="about this many training images (whole patients)")
    parser.add_argument(
        "--balance-view", choices=BALANCE_VIEW_MODES,
        help="shortcut test T1: balanced drops sick AP training images until AP and PA have the same rate of any "
        "finding; random drops as many images with a finding from both views (control: same size and number of "
        "sick images, view hint kept). Default: none",
    )
    parser.add_argument("--val-subset", type=int)
    parser.add_argument("--max-steps-per-epoch", type=int, help="for quick smoke tests")
    parser.add_argument("--image-size", type=int, help="use images_<size>.npy")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", default=None, help="cuda, cpu or mps (default: best available)")
    parser.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision")
    parser.add_argument("--no-pretrained", action="store_true", help="random init for the DenseNet models")
    args = parser.parse_args(argv)

    cfg = TrainConfig.for_model(
        args.model,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        augment=args.augment,
        train_subset=args.train_subset,
        balance_view=args.balance_view,
        val_subset=args.val_subset,
        max_steps_per_epoch=args.max_steps_per_epoch,
        image_size=args.image_size,
        num_workers=args.num_workers,
        amp=False if args.no_amp else None,
        pretrained=False if args.no_pretrained else None,
    )
    data = load_processed(args.data, image_size=args.image_size, require_images=USES_IMAGES[args.model])
    run_dir = (args.runs_dir or runs_dir()) / (args.run_name or default_run_name(cfg))
    if (run_dir / "last.pt").exists() and not args.resume:
        parser.error(f"{run_dir} already has a checkpoint: add --resume to continue it, or choose another --run-name")
    device = get_device(args.device)
    summary = fit(cfg, data, run_dir, resume=args.resume, device=device)
    print(json.dumps({k: v for k, v in summary.items() if k != "balance_view"}, indent=2))  # balancing: logged above
    if args.evaluate:
        metrics = evaluate_run(run_dir, data_dir=data.directory, device=device, num_workers=args.num_workers)
        print_metrics(metrics)


if __name__ == "__main__":
    main()
