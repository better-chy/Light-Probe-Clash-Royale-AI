# Stage 2 ? Milestone 1

The trainer is adapted from `kylmaroclash/kylmaro-ai/training` (see
`LICENSE.kylmaro`). It reads the accepted Gate 0 adapter, snapshots the
required code into the run directory and shares CUDA device 0 between
the learner and two actors. The smoke launcher accepts 1?5 updates from
u280. Use a fresh run name each time.

## Environment

From this directory in WSL, use Python 3.12, torch 2.5.1+cu124, numpy,
pyyaml and the local CRForge Python package (`crforge_env`). The Java
environment distribution must be built at
`~/cr_train/crforge/env/build/install/env`. The public CDN tables for
17.456.261213 belong in `~/.crforge/tables/17.456.261213`. No model,
game tables, replay database or training outputs are distributed here.

The defaults in `runtime.py` can be overridden with `LIGHT_PROBE`,
`CRFORGE_ROOT`, `CR_TABLES`, `PLANC_MODEL` and `CR_RUNS`. The launchers
use `~/cr_train/venv/bin/python` unless `STAGE2_PYTHON` is set.

## Reproduce the measurements

Run in Bash. Use an empty output directory on E for new measurements.
The frozen losses file contains explicit games with both seats. The general
file contains entries played twice and indexes the byte-verified original
`deck_pool_planc.json`. Both exams use frozen u280 as the opponent.
Use the same seed, rule, worker count and batch size for comparisons.

```bash
source ~/cr_train/venv/bin/activate
cfg=config_stage2_milestone1.json
model=../Light_probev1/modele/Kylmaro-PlanC-u280.pt
out=/mnt/e/cr_train_runs/m1
mkdir -p "$out"
for rule in sample argmax live; do
  bash run_exam.sh "$cfg" "$model" "$out/$rule.json" --rule "$rule" \
    --set data/exam_my_losses_v1.json --limit 20 --workers 1 --battles 20
done
bash run_exam.sh "$cfg" "$model" "$out/base_losses.json" \
  --set data/exam_my_losses_v1.json --workers 2 --battles 30
bash run_exam.sh "$cfg" "$model" "$out/base_general.json" \
  --set data/exam_set_v1.json --workers 6 --battles 28
```

For PPO, only `data/deck_pool_stage2_v1.json` is sampled. Base weights
are 55% general, 30% losses and 15% snapshot decks before PFSP (0.35).
Self-play versus frozen policy selection is independent of deck selection.
The losses exam reuses opponent decks present in the training pool. It
measures performance on those matchups, not held-out generalization.

```bash
run=smoke_test
python monitor_smoke.py "$out/$run.csv" bash run_train.sh "$cfg" "$run" --max-updates 5
final=/mnt/e/cr_train_runs/$run/models/planc_crforge_u00005_final.pt
bash run_exam.sh "$cfg" "$final" "$out/final_losses.json" \
  --set data/exam_my_losses_v1.json --workers 2 --battles 30
python -I compare_exams.py "$out/base_losses.json" "$out/final_losses.json"
```

`train_log.jsonl` counts valid recorded decisions, including the second
seat in self-play. An update consumes complete segments and can exceed
32,768 decisions. `update_seconds` measures the interval between learner
records. The first interval includes actor startup and the first-batch
consistency check. The monitor samples total device usage and temperature
via nvidia-smi and WSL memory via MemTotal minus MemAvailable. The sampled
maxima can miss short spikes and include other processes.

`harvest_losses.py` is only needed to build datasets from local replays.
Use a separate output directory and a new version for a new harvest.
See `feature_audit_v1.md` for the skill probability measurements.
