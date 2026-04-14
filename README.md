# HW9 — Transformers, Attention, and Fine-tuning

BME646 / ECE60146, Spring 2026.

## Compute setup

- Training runs on an NVIDIA RTX 6000 Pro (CUDA). Code is device-agnostic and
  also runs on Apple Silicon (MPS) or CPU for smoke tests.
- Python 3.10+.
- Approximate wall-clock on the target GPU:
  - Task 1:  ~10-15 min  (4 epochs, TransformerFG)
  - Task 2:  ~30-45 min  (40 epochs, visTransformer on CIFAR-10)
  - Task 3:  ~15-25 min  (20 epochs, visTransformer on Food-101/20 + attention viz)
  - Task 4:  ~15-20 min  (5 epochs, ViT-Base fine-tune on Food-101/20)

## Setup (remote box)

    ./setup.sh
    # setup.sh starts a ~5 GB Food-101 download in the background. Wait for it:
    while kill -0 $(cat data/food101.pid) 2>/dev/null; do sleep 30; done

`setup.sh` is idempotent and safe to re-run. It:
- installs Python dependencies from `requirements.txt`
- editable-installs the bundled `DLStudio-2.5.6/`
- downloads `en_es_xformer_8_90000.tar.gz` into `data/` (NOT extracted — DLStudio
  opens it directly as a gzip-compressed serialized blob)
- pre-downloads CIFAR-10 into `data/CIFAR-10/`
- pre-downloads Food-101 (~5 GB) into `data/food-101/` in the background
- verifies every archive with `gzip -t` and every import (`torch`, `timm`, `DLStudio`)

To check data readiness at any time:

    ./verify_data.sh

which reports per-dataset status and exits 0 iff everything is ready.

## Running

    ./run_all.sh
    # Or individually:
    python3 task1_run.py           # Task 1
    python3 task2_run.py           # Task 2
    python3 attention_viz.py       # Task 3 (also exports autograder interface)
    python3 finetune_vit.py        # Task 4

All artifacts land under `results/taskN/`. `run_all.sh` also tars them into
`results.tar.gz` for transfer back.

Each script also supports `--smoke` for a 1-epoch subsampled verification
(useful on MPS or CPU).

## Model weights

`timm` downloads ViT-Base pretrained weights (~330 MB) automatically on first
use of `finetune_vit.py`, cached to `~/.cache/torch/hub/checkpoints/`.

## Tests

    python3 tests.py

Runs the autograder mirror test from PDF §4.3.3 plus helper sanity checks.

## Required files (per PDF §4.2)

- `attention_viz.py` — Task 3 model + attention extraction
- `finetune_vit.py`  — Task 4 fine-tuning
- `requirements.txt`
- `README.md` (this file)

## Additional files in this submission

- `task1_run.py`, `task2_run.py` — Task 1 & 2 runners around DLStudio
- `hw9_utils.py`                  — shared helpers
- `tests.py`                      — autograder mirror + unit tests
- `setup.sh`, `run_all.sh`        — bootstrap and orchestrator
- `results/`                       — all generated artifacts
- `DLStudio-2.5.6/`               — bundled, editable-installed source

## Attribution

DLStudio 2.5.6 by Avi Kak — https://engineering.purdue.edu/kak/distDLS/

The Transformer-related classes in `attention_viz.py` are adapted from
DLStudio's `Transformers.py` (class `visTransformer`). See the header of
`attention_viz.py` for the full list of modifications.
