# Stage 2 Milestone 1

The trainer is adapted from `kylmaroclash/kylmaro-ai/training` (see
`LICENSE.kylmaro`). It reads the accepted Gate 0 adapter, snapshots the
required code into the run directory and shares CUDA device 0 between
the learner and two actors. The smoke launcher accepts 1 to 5 updates from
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

PPO uses `data/deck_pool_stage2_v1.json` with 55% general, 30% losses
and 15% snapshot decks. PFSP (0.35) adjusts probabilities within each tier.
Each exact deck has at most 4% probability per draw. The snapshot tier uses
a frozen opponent. The other two tiers draw 80% self-play and 20% frozen.
The losses exam measures performance on familiar matchups. Use the separate
general exam to monitor forgetting.

The recorded five-update smoke used the sampler at `2f90a55`. It applied
PFSP globally and chose frozen opponents independently. Replaying its 98
completed episode records gave a maximum deck probability of 3.4411%
including the final league state. Eight of 16 snapshot-tier games used the
current policy. The revised sampler passed offline tests and a frozen
forward/backward batch. No further optimizer steps were taken.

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

The original CSV omitted power. The separate frozen profile measured
power over 98.208 seconds, including startup. It performed no optimizer
steps and verified every model tensor against the starting state. The
178 samples averaged 62.11 W with P95 79.03 W and a maximum of 81.58 W.
These readings cannot establish the original five-update power peak.

```bash
python -B -m unittest -v test_stage2
python monitor_smoke.py "$out/power_frozen.csv" bash run_train.sh "$cfg" m1_power_frozen --profile-only
```

`harvest_losses.py` is only needed to build datasets from local replays.
Use a separate output directory and a new version for a new harvest.
See `feature_audit_v1.md` for the skill probability measurements.

## Pilot v3 preparation

The 100-game replay database must be idle before harvesting. After the user
confirms that the real matches have finished, run one command from WSL.

```bash
python -B harvest_losses.py --version 2 --out-dir data
```

This creates `exam_my_losses_v2.json`, `deck_pool_stage2_v2.json`, and the
matching report. It refuses to overwrite an existing version and leaves v1
untouched. Mirror decks are excluded from the v2 training pool. The prepared
v3 config uses the external EntityV2 checkpoint as the permanent opponent,
u280 as the KL reference and anchor opponent, and writes a future run under
`/mnt/e/cr_train_runs/pilot_v3`.
