#!/usr/bin/env bash
# setup_venv.sh
#
# Creates a Python virtual environment and installs all dependencies
# required to run snr_zarr.py.
#
# Usage:
#   ./setup_venv.sh
#
# Optional environment variables:
#   VENV_DIR=venv        # default
#   PY_BIN=python3      # default auto-detected

set -euo pipefail

VENV_DIR="${VENV_DIR:-venv}"
PY_BIN="${PY_BIN:-}"

# Pick Python interpreter
if [[ -z "${PY_BIN}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PY_BIN="python3"
  elif command -v python >/dev/null 2>&1; then
    PY_BIN="python"
  else
    echo "ERROR: Python not found. Please install Python 3." >&2
    exit 1
  fi
fi

echo "[*] Using Python interpreter: ${PY_BIN}"

# Create virtual environment if it does not exist
if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[*] Creating virtual environment at ./${VENV_DIR}"
  "${PY_BIN}" -m venv "${VENV_DIR}"
else
  echo "[*] Virtual environment already exists at ./${VENV_DIR}"
fi

# Activate venv
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

echo "[*] Upgrading pip..."
python -m pip install --upgrade pip

# Install dependencies
if [[ -f "requirements.txt" ]]; then
  echo "[*] Installing dependencies from requirements.txt"
  pip install -r requirements.txt
else
  echo "[*] Installing dependencies (numpy, zarr, matplotlib, tqdm)"
  pip install numpy zarr matplotlib tqdm
fi

echo
echo "[✓] Python environment ready."
echo
echo "Next steps:"
echo "  source ${VENV_DIR}/bin/activate"
echo "  python snr_zarr.py --help"
