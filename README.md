# Reading the Lungs or Reading Hints? Shortcut Learning in Chest X-Ray Classification

ENSF 519.53 final project, group 34: Xavier Lachance, Ferran Villarta, Mehrnaz Zafari. Proposal: [`docs/proposal.pdf`](docs/proposal.pdf).

A chest X-ray classifier can learn easy clues that are correlated with the label instead of reading the lungs. Very sick patients are often imaged in bed (AP view) and others standing (PA view), so "AP" can stand in for "sick". On NIH ChestX-ray14 we train five models on the same 14-finding task and ask:

- **RQ1:** do age, sex and view improve a classifier?
- **RQ2:** does it rely on shortcuts such as the view?

The Indiana second-hospital test (RQ3) is a nice-to-have and is out of scope for now.

## Status

| | |
|---|---|
| Done | Data download and preprocessing, the 5 models, training with checkpoints and resume, evaluation (AUROC overall and inside AP and PA images, patient-level bootstrap CIs), results tables, TALC and Colab scripts, tests |
| First result | Metadata-only baseline: test mean AUROC **0.603** [95% CI 0.592–0.614] over 3 seeds; Baltruschat et al. report 0.61 |
| Data | Images downloaded and preprocessed on Xavier's PC (`data/nih/processed/`, 5.6 GB); not yet on TALC |
| Next | Copy the preprocessed data to TALC, run a TALC pilot, then the must-have runs (A, B, C, C without view × 3 seeds) |
| If time | Should-haves: shortcut tests T1–T5, heatmaps vs radiologist boxes |

## Repository layout

```
cxr/                     the project package; commands run as `python -m cxr.<command>`
  config.py              labels, paths, NIH download manifest
  download.py            command: download NIH ChestX-ray14
  preprocess.py          command: build metadata.csv, bbox.csv and images_224.npy
  synthetic.py           command: small fake dataset in the same format (tests, smoke runs)
  train.py               command: train one model (optionally evaluate it too)
  evaluate.py            command: test-set predictions and AUROC with bootstrap CIs
  summarize.py           command: results tables and figure across models and seeds
  metadata.py, data.py   labels, splits, datasets and loaders
  models.py              models A, B, C, C_noview and baseline
  engine.py              training loop, prediction, checkpoints
  augment.py             GPU augmentation (no horizontal flips)
  metrics.py             AUROC, bootstrap, paired comparisons
talc/                    TALC setup and SLURM scripts
colab/train_colab.ipynb  backup: train one model on Google Colab
tests/                   pytest suite (runs on CPU in about 15 s)
00_data_exploration.ipynb  dataset checks vs the proposal, AP vs PA differences
01_results.ipynb           RQ1 / RQ2 tables and plots from the evaluated runs
assets/                  figures for the report
data/, outputs/          datasets and runs (not in git)
```

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the repo folder:

```bash
uv sync --extra cpu      # or --extra cuda on a machine with an NVIDIA GPU (PyTorch for CUDA 12.6)
uv run pytest            # 32 tests
```

Run commands with `uv run python -m cxr.<command>`, or activate `.venv` first. On TALC, see [TALC](#talc) below.

## Data

NIH ChestX-ray14 comes from NIH's official Box folder (https://nihcc.app.box.com/v/ChestXray-NIHCC).

```bash
python -m cxr.download --metadata-only   # 4 metadata files, about 11 MB (enough for the baseline)
python -m cxr.download                   # + images_001…012.tar.gz, about 45 GB; resumes if interrupted
python -m cxr.preprocess                 # -> data/nih/processed/: metadata.csv, bbox.csv, images_224.npy (5.6 GB)
```

Preprocessing reads the PNGs straight out of the archives, converts them to grayscale and resizes them to 224×224 (antialiased) into one uint8 array. Nothing in the archives is extracted to disk or run. Entries that are not regular files named like `00000001_000.png` are skipped and reported in `preprocess_info.json`. On an 8-core desktop the download took about 7 minutes (3 parallel `--archives` runs) and preprocessing 2.7 minutes. Every archive entry was an expected X-ray PNG. That array plus `metadata.csv` is all training needs, so after preprocessing only those files (5.6 GB) have to be copied to TALC or Google Drive. If NIH's Box is slow, the Kaggle mirror `nih-chest-xrays/data` works too: put its extracted folders in `data/nih/raw/`.

Checked against the proposal's Table 1: 112,120 images from 30,805 patients, 60.0% PA / 40.0% AP. Splits:

| split | images | patients | AP share | how |
|---|---:|---:|---:|---|
| train | 77,859 | 25,207 | 35% | official train_val list minus validation |
| val | 8,665 | 2,801 | 36% | 10% of the train_val *patients* (seed 0) |
| test | 25,596 | 2,797 | 57% | official test list |

No patient is in two splits. The official test set is much more often AP, and sicker (38% "No Finding" vs 59% in train), than the training set.

## Experiments

| Model | What | Defaults |
|---|---|---|
| `A` | Small residual CNN from scratch (5 blocks, 2.5 M parameters) | 25 epochs, peak LR 3e-3, weight decay 0.05, patience 5 |
| `B` | DenseNet-121, ImageNet weights, all layers fine-tuned (CheXNet-style) | 10 epochs, peak LR 3e-4, patience 3 |
| `C` | B plus an MLP on age, sex and view (32 values) before the last layer | as B |
| `C_noview` | C without the view | as B |
| `baseline` | MLP on age, sex and view only | 30 epochs, CPU, seconds |

All models use the following:
- **Loss and optimiser:** class-weighted BCE (weights capped at 100) and AdamW with a one-cycle learning-rate schedule.
- **Precision and batch:** fp16 mixed precision on GPU, batch size 64.
- **Augmentation:** small rotation, scale, shift, brightness and contrast changes, done on the GPU. No horizontal flips, because the heart is on the left.
- **Early stopping:** on validation mean AUROC. Each run keeps `best.pt` and `last.pt`.

```bash
python -m cxr.train --model baseline --seed 0 --evaluate           # metadata only, any CPU
python -m cxr.train --model B --seed 0 --train-subset 20000         # pilot on about 20k images
python -m cxr.train --model B --seed 0 --resume --evaluate          # full run (resumes if interrupted)
python -m cxr.summarize                                             # tables in outputs/results/, figure in assets/
```

Each run folder `outputs/runs/<model>_s<seed>/` holds:
- `config.json`, `history.json` and the checkpoints
- `test_preds.npz`: probabilities, labels, patient ids and views
- `test_metrics.json`

Every analysis after that runs from the saved predictions on any CPU.

`cxr.summarize` groups runs into experiments by folder name without the seed: `B_s0`, `B_s1` and `B_s2` form experiment B. Give variants their own name, for example `--run-name B_T5_s0`. The summary stops with an error if two runs in one experiment have different settings or the same seed.

**Evaluation**
- **Scores:** AUROC per finding and the mean over the 14 findings, on all test images and separately inside AP and PA images.
- **Confidence intervals:** 95% patient-level bootstrap (1,000 resamples). The same resamples are used for every model, so model differences are paired. A difference counts only if its CI excludes zero.
- **Seeds:** AUROC is averaged over the 3 seeds.
- **View-only reference:** the AUROC of the view alone, for each finding.

## TALC

TALC has RTX A4000 GPUs (16 GB) shared by the whole course, so queue jobs early. A 4-hour time limit is set per job; resubmitting the same job resumes it. TALC's GPU queue allows each user only **1 GPU and 2 CPUs at a time**. Your jobs therefore run one after another, and asking for more CPUs leaves a job pending forever (`QOSMaxCpuPerUserLimit`). To run more at once, teammates submit from their own accounts.

```bash
ssh <it_account>@talc.ucalgary.ca
git clone https://github.com/xavierlachance/ensf519-cxr-shortcuts.git ENSF519_FinalProject   # private repo: use a GitHub token or SSH key
cd ENSF519_FinalProject
bash talc/setup_env.sh               # once, on the login node: .venv with CUDA PyTorch, DenseNet weights
```

Copy the preprocessed data from the machine that ran `cxr.preprocess`:

```bash
scp data/nih/processed/{metadata.csv,bbox.csv,images_224.npy} <it_account>@talc.ucalgary.ca:ENSF519_FinalProject/data/nih/processed/
```

Alternatively, run `cxr.download` and `cxr.preprocess` on TALC itself, in a CPU job such as `salloc --partition=cpu16 --cpus-per-task=8 --mem=16G --time=03:00:00`. That needs about 51 GB of free space.

```bash
bash talc/submit_pilot.sh            # A and B on 20k images: check time per epoch and learning rates
bash talc/submit_must_have.sh        # A, B, C, C_noview x seeds 0, 1, 2 (seed 0 of each first)
squeue -u $USER                      # job status; logs in outputs/slurm/<job>-<id>.out
```

Teammates can split the runs across their own TALC accounts, for example `MODELS="C C_noview" bash talc/submit_must_have.sh`. Then copy every run folder into one `outputs/runs/` before running `cxr.summarize`.

## Colab (backup)

[`colab/train_colab.ipynb`](colab/train_colab.ipynb) trains and evaluates one model on a Colab T4:
- the data comes from Google Drive,
- the repo is cloned with a GitHub token stored in Colab Secrets,
- checkpoints are saved to Drive, so it resumes after a disconnect.

The setup steps are in the notebook.

## Notes for the report

- **Ages:** the v2020 metadata has no ages above 100, so the proposal's age filter removes nothing. Age 0 means infants, who appear again at ages 1–5, so those images are kept.
- **View vs findings:**
  - AP images have more findings (53% vs 42% with any finding), and Edema is 11 times more common in AP.
  - The view alone ranks Edema with AUROC 0.75 and Hernia with 0.70 (PA direction). See `00_data_exploration.ipynb`.
- **Baseline:** about 0.60 mean AUROC overall, but only about 0.55 inside AP-only or PA-only images. Much of what patient information "predicts" comes from the view itself.
- **Boxes:** all 984 radiologist boxes are on test images.
- **Near-blank images:** two images are almost blank already in NIH's original files: `00007160_002.png` (train) and `00010007_121.png` (test). They are kept so the official test set stays as published.
- **Text markers:** many AP images carry burned-in "PORTABLE" / "AP" text markers, one of the possible shortcuts.
- **AI use:** Claude Code helped write this code scaffold (for the course's AI-use declaration).
