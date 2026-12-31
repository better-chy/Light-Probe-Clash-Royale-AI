"""Synchronous paired gate. Publish the report only after pinning the matching state."""

import shutil

from mm_exam import compare, examine
from mm_model import read, write


def assess(best, trial):
    if best["mode"] != "quick":
        raise ValueError("gate requires the 260-game paper")
    paired = compare(best, trial)
    score = paired["all"]
    action = (
        "rollback"
        if score["ci95_pp"][1] < 0
        else ("promote" if score["delta_pp"] > 0 else "keep")
    )
    return {
        "action": action,
        "paired": paired,
        "baseline": best["candidate"],
        "candidate": trial["candidate"],
    }


def gate(root, cfg, state, update):
    folder = root / "gate"
    folder.mkdir(exist_ok=True)
    pin = root / "checkpoints/best.pt"
    name = folder / "best.json"
    prefix = cfg.get("model_prefix", "mm_furnace")
    model = root / "models" / f"{prefix}_u{update:04d}.pt"
    if update == 0:
        if name.exists():
            raise FileExistsError(name)
        # Delay the original exam until the first checkpoint after warmup.
        shutil.copyfile(state, pin)
        return
    if not pin.exists():
        raise RuntimeError("missing baseline state")
    if not name.exists():
        baseline = examine(cfg, cfg["orig"], "quick")
        compare(baseline, baseline)
        write(name, baseline)
    best = read(name)
    trial = examine(cfg, model, "quick")
    write(folder / f"u{update:04d}.json", trial)
    decision = assess(best, trial)
    decision["update"] = update
    write(folder / f"decision_u{update:04d}.json", decision)
    if decision["action"] == "promote":
        tmp = pin.with_suffix(".tmp")
        shutil.copyfile(state, tmp)
        tmp.replace(pin)
        write(name, trial)
    elif decision["action"] == "rollback":
        write(root / "control.json", decision)
    print("paired gate", decision, flush=True)
