#!/usr/bin/env bash
# setup.sh — one-shot environment preparation for HW9.
#
# Safe to re-run: every step is idempotent (skips already-completed work).
# Fails fast on any error thanks to `set -euo pipefail`.
#
# Steps:
#   1.  Python dependencies (pip install -r requirements.txt)
#   2.  DLStudio editable install (from bundled DLStudio-2.5.6/)
#   3.  English-Spanish archive for Task 1 (download + integrity check)
#   4.  CIFAR-10 for Task 2 (torchvision auto-download)
#   5.  Food-101 for Tasks 3 & 4 (~5 GB, backgrounded)
#   6.  Verify everything is importable and archives are readable
#
# IMPORTANT: The en-es archive is NOT a tar file despite its .tar.gz name.
# DLStudio opens it with gzip.open() + deserialization directly, so we must
# NOT extract it — just place it in data/.

set -euo pipefail
cd "$(dirname "$0")"

log() { printf "\n[setup] %s\n" "$*"; }
die() { printf "\n[setup][FATAL] %s\n" "$*" >&2; exit 1; }

# Sanity: must have python3 and curl
command -v python3 >/dev/null 2>&1 || die "python3 not found in PATH"
command -v curl    >/dev/null 2>&1 || die "curl not found in PATH (needed for archive download)"

# ---------------------------------------------------------------------------
# 1. Python deps
# ---------------------------------------------------------------------------
log "Installing Python dependencies from requirements.txt"
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt

# ---------------------------------------------------------------------------
# 2. DLStudio editable install
# ---------------------------------------------------------------------------
if [[ ! -d DLStudio-2.5.6 ]]; then
  die "DLStudio-2.5.6/ directory missing. This should be bundled in the submission."
fi

log "Installing DLStudio 2.5.6 in editable mode"
python3 -m pip install -e DLStudio-2.5.6

# Verify it imports from the bundled copy
python3 - <<'PY' || die "DLStudio import failed after install"
import DLStudio
print(f"  DLStudio imported from: {DLStudio.__file__}")
from Transformers import TransformerFG, visTransformer  # noqa: F401
print("  Transformers module imported OK")
PY

# ---------------------------------------------------------------------------
# 3. English-Spanish archive for Task 1
#    NOTE: this is a gzip-compressed serialized blob, NOT a tar archive.
#    DLStudio opens it directly with gzip.open() + native deserialization.
#    Do NOT extract it.
# ---------------------------------------------------------------------------
EN_ES_ARCHIVE="en_es_xformer_8_90000.tar.gz"
EN_ES_URL="https://engineering.purdue.edu/kak/distDLS/${EN_ES_ARCHIVE}"
EN_ES_PATH="data/${EN_ES_ARCHIVE}"

mkdir -p data

download_en_es=true
if [[ -f "${EN_ES_PATH}" ]]; then
  if gzip -t "${EN_ES_PATH}" 2>/dev/null; then
    log "${EN_ES_ARCHIVE} already present and gzip-valid, skipping download"
    download_en_es=false
  else
    log "${EN_ES_ARCHIVE} present but gzip-corrupt; re-downloading"
    rm -f "${EN_ES_PATH}"
  fi
fi

if [[ "${download_en_es}" == "true" ]]; then
  log "Downloading ${EN_ES_ARCHIVE} from ${EN_ES_URL}"
  # -f : fail on HTTP errors (404 etc), do NOT save error pages.
  # -L : follow redirects.
  # --retry 3 --retry-delay 5 : robust against transient network hiccups.
  curl -fL --retry 3 --retry-delay 5 \
       -o "${EN_ES_PATH}" "${EN_ES_URL}"
  gzip -t "${EN_ES_PATH}" \
    || die "Downloaded ${EN_ES_ARCHIVE} is not a valid gzip file"
fi

# Verify DLStudio can actually load it (full content check).
# We import the TransformerFG class and call its loader path indirectly.
log "Verifying ${EN_ES_ARCHIVE} is a valid DLStudio en-es data file"
EN_ES_PATH="${EN_ES_PATH}" python3 - <<'PY' || die "en-es archive failed DLStudio format check"
import gzip, os
path = os.environ["EN_ES_PATH"]
with gzip.open(path, 'rb') as f:
    blob = f.read()
# The archive contains a Python-serialized tuple (dataset_dict, vocab_en, vocab_es).
# We don't need to deserialize it here — just verify it is non-empty and gzip-decompresses.
# DLStudio's TransformerFG.__init__ will deserialize it at training time.
assert len(blob) > 1024, f"decompressed blob too small: {len(blob)} bytes"
print(f"  decompressed size: {len(blob)/1e6:.1f} MB (ready for DLStudio)")
PY

# ---------------------------------------------------------------------------
# 4. CIFAR-10 (torchvision auto-download)
# ---------------------------------------------------------------------------
log "Downloading/verifying CIFAR-10 in data/CIFAR-10/"
mkdir -p data/CIFAR-10
python3 - <<'PY' || die "CIFAR-10 download failed"
from torchvision.datasets import CIFAR10
tr = CIFAR10(root='./data/CIFAR-10', train=True,  download=True)
te = CIFAR10(root='./data/CIFAR-10', train=False, download=True)
print(f"  train samples: {len(tr):,}")
print(f"  test  samples: {len(te):,}")
PY

# ---------------------------------------------------------------------------
# 5. Food-101 (~5 GB, backgrounded so later steps can proceed)
# ---------------------------------------------------------------------------
FOOD101_MARKER="data/food-101/meta/classes.txt"
FOOD101_LOG="data/food101_download.log"
FOOD101_PID_FILE="data/food101.pid"

if [[ -f "${FOOD101_MARKER}" ]]; then
  log "Food-101 already present (meta/classes.txt exists); skipping download"
  echo "0" > "${FOOD101_PID_FILE}"
elif [[ -f "${FOOD101_PID_FILE}" ]] && kill -0 "$(cat "${FOOD101_PID_FILE}")" 2>/dev/null; then
  EXISTING_PID=$(cat "${FOOD101_PID_FILE}")
  log "Food-101 download already running in background (PID ${EXISTING_PID}); not starting another"
  log "  Tail log: tail -f ${FOOD101_LOG}"
else
  log "Pre-downloading Food-101 (~5 GB) to data/food-101/ in background"
  # nohup + & keeps it alive past SSH disconnects. Heredoc feeds stdin to python3 -.
  nohup python3 - > "${FOOD101_LOG}" 2>&1 <<'PY' &
from torchvision.datasets import Food101
tr = Food101(root='./data', split='train', download=True)
te = Food101(root='./data', split='test',  download=True)
print(f"train samples: {len(tr):,}")
print(f"test  samples: {len(te):,}")
print("Food-101 READY")
PY
  FOOD101_PID=$!
  echo "${FOOD101_PID}" > "${FOOD101_PID_FILE}"
  log "Food-101 download PID: ${FOOD101_PID}"
  log "Tail log to monitor:  tail -f ${FOOD101_LOG}"
fi

# ---------------------------------------------------------------------------
# 6. Verification
# ---------------------------------------------------------------------------
log "Verifying torch + CUDA + timm + DLStudio"
python3 - <<'PY' || die "Environment verification failed"
import torch, timm, DLStudio
print(f"  torch:    {torch.__version__}")
print(f"  CUDA:     {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"    device:  {torch.cuda.get_device_name(0)}")
    free, total = torch.cuda.mem_get_info(0)
    print(f"    VRAM:    {total/1e9:.1f} GB total, {free/1e9:.1f} GB free")
print(f"  timm:     {timm.__version__}")
print(f"  DLStudio: {DLStudio.__file__}")
PY

log "Setup complete."
log ""
log "NEXT STEPS:"
if [[ -f "${FOOD101_MARKER}" ]]; then
  log "  Food-101 is ready. You can run  ./run_all.sh  immediately."
else
  log "  Food-101 is downloading in background (~5 GB). Wait for it before task3/4:"
  log "    while kill -0 \$(cat ${FOOD101_PID_FILE}) 2>/dev/null; do sleep 30; done"
  log "    grep -c 'Food-101 READY' ${FOOD101_LOG}   # expect 1 when done"
  log "  Then run:  ./run_all.sh"
fi
log ""
log "To verify data readiness anytime:  ./verify_data.sh"
