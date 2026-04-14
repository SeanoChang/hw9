#!/usr/bin/env bash
# run_all.sh — run all four HW9 tasks sequentially, tee stdout per task,
# then tarball results/ for transfer back.

set -euo pipefail
cd "$(dirname "$0")"

# Gate: refuse to start if datasets or environment aren't ready.
if [[ -x ./verify_data.sh ]]; then
  if ! ./verify_data.sh; then
    echo ""
    echo "[run_all] Datasets not ready. Fix the issues above (usually: wait for"
    echo "[run_all] Food-101 background download, or re-run ./setup.sh) and retry."
    exit 1
  fi
fi

mkdir -p results/task1 results/task2 results/task3 results/task4

echo "[run_all] task1: TransformerFG (seq2seq)"
python3 task1_run.py           2>&1 | tee results/task1/stdout.log

echo "[run_all] task2: visTransformer on CIFAR-10"
python3 task2_run.py           2>&1 | tee results/task2/stdout.log

echo "[run_all] task3: visTransformer on Food-101/20 + attention viz"
python3 attention_viz.py       2>&1 | tee results/task3/stdout.log

echo "[run_all] task4: ViT-Base fine-tune on Food-101/20"
python3 finetune_vit.py        2>&1 | tee results/task4/stdout.log

echo "[run_all] tarballing results"
tar czf results.tar.gz results/
echo "[run_all] done. results.tar.gz ready for transfer."
