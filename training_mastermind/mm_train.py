"""Single GPU PPO. Use -B, and only a fresh output directory unless resuming."""

import argparse
import copy
import json
import random
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from mm_gate import gate
from mm_learner import Learner, prepare
from mm_model import (
    DEFAULT,
    HERE,
    MastermindCritic,
    export_actor_checkpoint,
    fingerprint,
    load_actor,
    read,
    run_dir,
    save,
    setup,
    write,
)
from mm_rollout import Collector


class Monitor:
    def __init__(self, root, interval=2.0):
        self.root = root
        self.interval = interval
        self.stop = threading.Event()
        self.peak = 0
        self.temp = 0
        self.failures = 0
        self.last_error = None
        self.sample(strict=True)
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def sample(self, strict=False):
        try:
            line = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,temperature.gpu",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                ],
                text=True,
                timeout=10,
            ).strip()
            mem, temp = (int(round(float(x))) for x in line.split(","))
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            self.failures += 1
            self.last_error = str(exc)
            if strict:
                raise
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                self.peak = max(self.peak, int(torch.cuda.memory_reserved() // 2**20))
            return
        self.peak = max(self.peak, mem)
        self.temp = max(self.temp, temp)
        try:
            with (self.root / "gpu.csv").open("a") as f:
                f.write(f"{time.time()},{mem},{temp}\n")
        except OSError as exc:
            self.failures += 1
            self.last_error = str(exc)
            if strict:
                raise

    def loop(self):
        while not self.stop.wait(self.interval):
            self.sample(strict=False)

    def close(self):
        self.stop.set()
        self.thread.join()


def restore(learner, league, recent, path, rollback=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("actor", "ema", "critic", "opt"):
        getattr(learner, k).load_state_dict(state[k])
    if rollback:
        learner.lr_scale *= 0.5
        recent.clear()
        return
    learner.update = state["update"]
    learner.steps = state["steps"]
    learner.lr_scale = state["lr_scale"]
    league.number, league.order = state["rotation"]
    recent.extend(state["recent"])
    random.setstate(state["random"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])


def save_update(root, l, league, recent, final, *, rollback=False):
    tag = f"u{l.update:04d}" + ("_final" if final else "")
    if rollback:
        tag += "_rollback"
    prefix = l.cfg.get("model_prefix", "mm_furnace")
    for name, net in [(prefix, l.actor), ("ema", l.ema)]:
        export_actor_checkpoint(net, root / "models" / f"{name}_{tag}.pt")
    state = {k: getattr(l, k).state_dict() for k in ("actor", "ema", "critic", "opt")}
    path = root / "checkpoints" / f"train_state_{tag}.pt"
    save(
        path,
        dict(
            state,
            update=l.update,
            steps=l.steps,
            lr_scale=l.lr_scale,
            rotation=(league.number, league.order),
            recent=list(recent),
            random=random.getstate(),
            cpu_rng=torch.get_rng_state(),
            gpu_rng=torch.cuda.get_rng_state(),
        ),
    )
    # The gate pins its own best state independently of last-N retention.
    olds = sorted(
        path.parent.glob("train_state_u*.pt"), key=lambda p: p.stat().st_mtime_ns
    )
    for old in olds[: -max(1, l.cfg["keep_states"])]:
        old.unlink()
    return path


def apply_control(root, l, league, recent):
    p = root / "control.json"
    if not p.exists():
        return
    msg = read(p)
    if msg["action"] != "rollback":
        raise ValueError("bad control")
    state = root / "checkpoints/best.pt"
    if msg.get("baseline") != read(root / "gate/best.json")["candidate"]:
        raise ValueError("stale control")
    restore(l, league, recent, state, rollback=True)
    # Do not resume from a rejected policy after a restart. Keep that policy
    # and its report for diagnosis but persist a newer, distinct recovery state.
    save_update(root, l, league, recent, False, rollback=True)
    p.replace(root / f"rollback_after_{l.update}.json")
    print("rolled back", l.update, l.lr_scale, flush=True)


def check_stop(row, cfg):
    stop = cfg["stop"]
    for k in ("approx_kl", "clipfrac", "faults", "refused", "illegal"):
        if row[k] > stop.get(k, 0):
            raise RuntimeError(f"{k} exceeded: {row[k]}")
    if (
        row["orig_games"] >= stop["orig_min_games"]
        and row["wr_orig_recent"] < stop["wr_orig_recent"]
    ):
        raise RuntimeError("wr_orig_recent below limit")


def train(args, cfg, root, monitor):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 required")
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    actor = load_actor(cfg["orig"], "cuda")
    critic = MastermindCritic().to("cuda")
    l = Learner(cfg, actor, critic, copy.deepcopy(actor).requires_grad_(False))
    recent = deque(maxlen=cfg["stop"]["window"])
    collector = Collector(cfg, actor, critic)
    start = time.monotonic()
    try:
        if args.resume:
            restore(l, collector.league, recent, args.resume)
        first = True
        every = cfg["gate_every"]
        if every and not args.resume and not cfg["critic_warmup_steps"]:
            gate(root, cfg, save_update(root, l, collector.league, recent, False), 0)
        while True:
            apply_control(root, l, collector.league, recent)
            t = time.monotonic()
            before = fingerprint(actor)
            cb = fingerprint(critic)
            episodes, games, stats = collector.collect()
            rollout = time.monotonic() - t
            for g in games:
                if g["controller"] == "orig":
                    recent.append((g["result"] + 1) / 2)
            chunks = prepare(episodes, cfg)
            if first:
                print("first_batch_check", l.check(chunks, root), flush=True)
                first = False
            warm = l.steps < cfg["critic_warmup_steps"] and not args.profile_only
            details = l.train(chunks, warm, args.profile_only)
            torch.cuda.synchronize()
            after = fingerprint(actor)
            cc = fingerprint(critic)
            if (before == after) != (warm or args.profile_only) or (
                cb == cc
            ) != args.profile_only:
                raise RuntimeError("actor/critic mutation contract failed")
            monitor.sample(strict=args.profile_only)
            row = dict(
                stats,
                **details,
                update=l.update,
                steps=l.steps,
                actor_before=before,
                actor_after=after,
                critic_before=cb,
                critic_after=cc,
                lr_scale=l.lr_scale,
                profile_only=args.profile_only,
                wr_orig_recent=float(np.mean(recent)) if recent else None,
                orig_games=len(recent),
                steps_per_sec=stats["rows"] / (time.monotonic() - t),
                rollout_s=rollout,
                gpu_peak_mib=monitor.peak,
                temp_peak_c=monitor.temp,
                smi_failures=monitor.failures,
                torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            print(json.dumps(row, allow_nan=False), flush=True)
            with (root / "train_log.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            write(root / f"games_u{l.update:04d}.json", games)
            check_stop(row, cfg)
            if args.profile_only:
                if monitor.peak * 2**20 >= cfg["profile_limit_gb"] * 1e9:
                    raise RuntimeError("profile GPU limit exceeded")
                break
            final = (
                args.max_updates and l.update >= args.max_updates
            ) or time.monotonic() - start >= cfg["max_hours"] * 3600
            del episodes, chunks
            warmed = warm and l.steps >= cfg["critic_warmup_steps"]
            # Always checkpoint at the end of warmup for a safe original fallback.
            evaluate = every and not warm and not final and l.update % every == 0
            if (
                final
                or evaluate
                or (every and warmed)
                or l.update % cfg["save_every"] == 0
            ):
                state = save_update(root, l, collector.league, recent, final)
                if every and (warmed or evaluate):
                    gate(root, cfg, state, 0 if warmed else l.update)
                    apply_control(root, l, collector.league, recent)
            if final:
                break
    finally:
        collector.arena.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT)
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-updates", type=int)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--max-hours", type=float)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--profile-only", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = setup(args.config)
    if args.smoke or args.profile_only:
        cfg.update(
            gate_every=0,
            battles=4 if args.smoke else cfg["battles"],
            games_per_update=4 if args.smoke else cfg["battles"],
            minibatches=2,
            critic_warmup_steps=1,
            save_every=1,
        )
        args.max_updates = 3 if args.smoke else 1
    if args.resume and (args.smoke or args.profile_only):
        raise ValueError("fresh run required")
    if args.max_hours:
        cfg["max_hours"] = args.max_hours
    root = run_dir(cfg, args.run)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "train_log.jsonl").exists() and not args.resume:
        raise FileExistsError(root)
    if args.resume and (root / "STOPPED.txt").exists():
        (root / "STOPPED.txt").replace(
            root / f"STOPPED_before_resume_{int(time.time())}.txt"
        )
    code = root / ("code" if not args.resume else f"code_resume_{time.time_ns()}")
    code.mkdir()
    for f in HERE.glob("*.py"):
        shutil.copy2(f, code / f.name)
    write(code / "config.json", cfg)
    monitor = Monitor(root)
    try:
        train(args, cfg, root, monitor)
    except BaseException as exc:
        (root / "STOPPED.txt").write_text(str(exc) + "\n", encoding="utf-8")
        raise
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
