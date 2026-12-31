# Furnace Specialist v3 Spec (Derived from Real HoF Losses + T3 Benchmark)

This document converts the 2026-12-30 `replays.db` audit (53 clean `FURNACE` matches `#347..#402`, 42W–11L) and the `exp_1_3` 3,016-game benchmark into concrete changes for **`v3`**. It does **not** alter the currently running `v2` job.

## 1. Gate & Acceptance Protocol (Ready Now)
- Keep `mm_exam.py` default `quick=260` / `full=1184` unchanged for apples-to-apples comparison with `v2`.
- Before promoting any `v2` or `v3` checkpoint to live play, run the full paired exam with the new real HoF loss slice enabled:
  ```bash
  python training_mastermind/mm_exam.py --config ... --run <run> --candidate <ckpt> --mode full --examiner orig --include-mm-losses
  ```
- This adds `mm_losses` (22 paired games from `training_stage2/data/exam_mastermind_losses_v1.json`, total `1,206` games) and reports `paired["mm_losses"]` separately.
- **Data hygiene note**: `#397` has an `8.85s` frame read gap (`33.75s -> 42.6s`) during which tower HP dropped heavily; treat `#397` as a deck-level stress fixture in simulation, not as a clean policy-idle example.

## 2. Training Opponent Mix Upgrade (`v3`)
Currently `mm_env.py` `League.pain` uses only `exam_my_losses_v2.json` (42 matches from the older `u280` era). For `v3`:
- Add optional `league.mm_losses_mix` (proposed initial value **`0.10`**, keeping `losses_mix` at `0.05`–`0.08`, `mirror_mix` at `0.15`, `base` pool at `0.67`–`0.70`).
- Target matchup families surfaced by both real HoF losses (11 clean) and T3 worst-card diagnostics (`results_track3.json`):
  1. **`Bowler` decks**: 4/11 clean HoF losses (`#362` Giant GY Bowler, `#387` Balloon Freeze Bowler, `#397` GS Ram Bowler, `#402` MK Pekka Bowler); T3 `FURNACE` vs `Bowler` = `25.0%` (`2-6`).
  2. **Freeze / E-Dragon Balloon**: 2/11 clean HoF losses (`#387`, `#393`). In `#393`, we led `+2,136 HP` at 240s and lost in the last 15s after spending 4 elixir on `FirespiritHut` right before bridge `Balloon + Freeze`.
  3. **Cycle control (`Hog_26`, `AQ_Hogs_EQ`, fast bait)**: `#350` (2.75), `#365` (2.88, opp 6 AQ abilities vs our 0/3), `#380` (2.62, elixir diff `-0.94`).
  4. **Beatdown / Pump**: T3 `FURNACE` vs `Elixir Collector` = `20.0%` (`2-8`), `ElectroGiant` = `20.0%` (`2-8`), `Giant` = `25.0%` (`3-9`), `GoblinHut` = `25.0%` (`3-9`); HoF `#386` (Golem DarkWitch E-Barbs).
- Keep **default live sampling** (`gate=1.0, cand=0.25, tile=0.25, top_p=0.9`); `results_confirm.json` proved greedy/low-temp drops `-18pp..-23pp` on `mm_losses`.

## 3. Reward & Policy Guardrails (What NOT to Change)
- **Do NOT add hard opening-damage penalties or forced ability-cast rewards**:
  - Elixir leak `>=9.8` is identical in live wins (`1.50%`) and clean losses (`1.50%`).
  - Hero E-Wiz ability usage in clean losses (`1.55/g`) is already slightly higher than in wins (`1.17/g`), though 4/11 losses had `0` casts; the real gap is opponent hero value (`2.00/g` in losses vs `0.79/g` in wins) and passive OT elixir holding (`+0.48` vs `-1.39` in wins).
  - Let increased exposure to `mm_losses_v1` + `Bowler`/Freeze/Pump/Cycle matchups teach timing naturally under existing `kl_ref=0.02`.

## 4. Live-Side Data Integrity Follow-Ups (Separate from Training)
These were discovered strictly during the `replays.db` audit and should be fixed in the recorder/bridge after the current ladder session (do **not** touch live files mid-session):
1. **Unrecorded plays in `replays.db`**: In `#347` (`53.9s–87.8s`) and `#380` (`72.1s–105.3s`), `players.elixir` dropped by `2.9–3.9` elixir with zero corresponding rows in `plays`, while frame gaps stayed `<=0.9s`. Therefore, `plays`-table gaps must **never** be used alone to infer AI idleness or card-usage rates.
2. **Intermittent ~8s frame gaps**: Observed in `#385` (`8.1s`) and `#397` (`8.85s`). Investigate reader/ADB stall logging when next updating the live exe.

## 5. Throughput Upgrade (Prerequisite for Fast `v3` & Phase 2 `AQ_XBow`)
- Current measured throughput: `~70 steps/s` (4090, `battles=20`, `torch_peak=1.55 GiB`) and `~81.6 steps/s` (A5000, `battles=36`).
- Primary bottlenecks spotted in code:
  1. `mm_env.py`: `count` separate `VectorBattle(1, 1)` instances stepped serially in Python.
  2. `mm_seq.py` / `mm_learner.py`: `seq_forward` runs `B=1` chunk-by-chunk gradient accumulation instead of batched `(B, T)`.
- Plan after A5000 `v2` completes (or on a separate branch when GPU is free): profile rollout vs learner ms/update, check C++ binding batch support, target `3-5x` speedup before launching `v3`.
