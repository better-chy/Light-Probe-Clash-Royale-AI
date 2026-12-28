#!/bin/bash
# usage: run_exam.sh <exam.py arguments> (inside WSL; single RTX 4090)
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${STAGE2_PYTHON:-$HOME/cr_train/venv/bin/python}" -I -B "${STAGE2_TRAINER_ROOT:-$(dirname "$0")}/exam.py" "$@"
