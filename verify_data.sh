#!/usr/bin/env bash
# verify_data.sh — check that all datasets are ready for HW9 training.
# Exits 0 if everything is ready, non-zero otherwise.

set -uo pipefail
cd "$(dirname "$0")"

ok()   { printf "  [OK]   %s\n" "$*"; }
warn() { printf "  [WARN] %s\n" "$*"; }
fail() { printf "  [FAIL] %s\n" "$*"; ERRORS=$((ERRORS+1)); }

ERRORS=0

echo "[verify] HW9 data readiness check"
echo ""

# 1. en-es archive (gzip-compressed serialized data; NOT a tar)
EN_ES="data/en_es_xformer_8_90000.tar.gz"
if [[ -f "${EN_ES}" ]]; then
  if gzip -t "${EN_ES}" 2>/dev/null; then
    size=$(du -h "${EN_ES}" | cut -f1)
    ok "en-es archive: ${EN_ES} (${size})"
    EN_ES="${EN_ES}" python3 - <<'PY' || fail "en-es archive fails sanity check"
import gzip, os
with gzip.open(os.environ['EN_ES'], 'rb') as f:
    blob = f.read()
assert len(blob) > 1024, f"decompressed too small: {len(blob)} bytes"
print(f"    decompressed size: {len(blob)/1e6:.1f} MB")
PY
  else
    fail "en-es archive exists but is not a valid gzip file: ${EN_ES}"
  fi
else
  fail "en-es archive missing: ${EN_ES}  (run setup.sh)"
fi

# 2. CIFAR-10
if [[ -d data/CIFAR-10/cifar-10-batches-py ]]; then
  n=$(ls data/CIFAR-10/cifar-10-batches-py/ 2>/dev/null | wc -l | tr -d ' ')
  if [[ "${n}" -ge 7 ]]; then
    ok "CIFAR-10 present (${n} files in data/CIFAR-10/cifar-10-batches-py/)"
  else
    fail "CIFAR-10 dir exists but only ${n} files; expected >= 7"
  fi
else
  fail "CIFAR-10 missing: data/CIFAR-10/cifar-10-batches-py/  (run setup.sh)"
fi

# 3. Food-101
if [[ -f data/food-101/meta/classes.txt ]]; then
  n_classes=$(wc -l < data/food-101/meta/classes.txt | tr -d ' ')
  if [[ "${n_classes}" -eq 101 ]]; then
    n_images=$(find data/food-101/images -name '*.jpg' 2>/dev/null | wc -l | tr -d ' ')
    ok "Food-101 present (${n_classes} classes, ${n_images} images)"
  else
    fail "Food-101 meta/classes.txt has ${n_classes} classes; expected 101"
  fi
elif [[ -f data/food101.pid ]] && kill -0 "$(cat data/food101.pid)" 2>/dev/null; then
  warn "Food-101 is still downloading (PID $(cat data/food101.pid))."
  warn "Tail: tail -f data/food101_download.log"
  ERRORS=$((ERRORS+1))
else
  fail "Food-101 missing and no active download: data/food-101/  (run setup.sh)"
fi

# 4. Python env
python3 - <<'PY' 2>/dev/null || fail "Python env incomplete (missing torch/timm/DLStudio)"
import torch, timm, DLStudio  # noqa: F401
print(f"    torch {torch.__version__}, cuda={torch.cuda.is_available()}, timm {timm.__version__}")
PY

echo ""
if [[ "${ERRORS}" -eq 0 ]]; then
  echo "[verify] All checks passed. Ready to run ./run_all.sh"
  exit 0
else
  echo "[verify] ${ERRORS} issue(s) above. Run ./setup.sh (or wait for Food-101)."
  exit 1
fi
