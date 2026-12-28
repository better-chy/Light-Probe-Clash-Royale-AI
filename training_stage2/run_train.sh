#!/bin/bash
# usage: run_train.sh <config.json> <run name> [train.py options]   (inside WSL)
# Single RTX 4090. train.py starts actors on the same CUDA device.
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${STAGE2_PYTHON:-$HOME/cr_train/venv/bin/python}" -I "${STAGE2_TRAINER_ROOT:-$(dirname "$0")}/train.py" "$@"
