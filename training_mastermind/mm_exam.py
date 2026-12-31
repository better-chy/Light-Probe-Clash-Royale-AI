"""Frozen, paired exams. Calls the original MastermindBot.act on the restricted view."""

import argparse
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from mm_env import FURNACE, Arena, resolve_deck
from mm_model import DATA, DEFAULT, read, run_dir, setup, sha, write


def fixtures(mode, include_mm_losses=False, deck=None, include_furnace_losses=None):
    if mode not in ("quick", "full", "smoke"):
        raise ValueError(mode)
    hero_deck = deck or FURNACE
    use_furnace_losses = (
        hero_deck == FURNACE
        if include_furnace_losses is None
        else bool(include_furnace_losses)
    )
    result = []
    if use_furnace_losses and mode != "smoke":
        for g in read(DATA / "exam_my_losses_v2.json")["games"]:
            q = g["model_side"]
            result.append(
                {
                    "source": "losses",
                    "seat": q,
                    "seed": g["seed"],
                    "candidate": g[f"deck{q}"],
                    "deck": g[f"deck{1 - q}"],
                }
            )
    if use_furnace_losses and include_mm_losses and mode != "smoke":
        for g in read(DATA / "exam_mastermind_losses_v1.json")["games"]:
            q = g["model_side"]
            result.append(
                {
                    "source": "mm_losses",
                    "seat": q,
                    "seed": g["seed"],
                    "candidate": g[f"deck{q}"],
                    "deck": g[f"deck{1 - q}"],
                }
            )
    pool = DATA / "deck_pool_planc.json"
    paper = read(DATA / "exam_set_v1.json")
    if paper["pool_sha"] != sha(pool):
        raise ValueError("wrong frozen pool")
    decks = read(pool)["decks"]
    counts = (
        {"smoke": (0, 1), "quick": (58, 30), "full": (500, 50)}
        if use_furnace_losses
        else {"smoke": (0, 1), "quick": (100, 30), "full": (500, 50)}
    )
    for source, n in zip(("general", "mirror"), counts[mode]):
        for e in paper["entries"][:n]:
            for q in (0, 1):
                result.append(
                    {
                        "source": source,
                        "seat": q,
                        "seed": e["seed"],
                        "deck": hero_deck if source == "mirror" else decks[e["deck"]],
                        **({"candidate": hero_deck} if not use_furnace_losses else {}),
                    }
                )
    expected = (
        {"quick": 260, "full": 1184, "smoke": 2}[mode]
        if use_furnace_losses
        else {"quick": 260, "full": 1100, "smoke": 2}[mode]
    )
    if use_furnace_losses and include_mm_losses and mode != "smoke":
        expected += len(read(DATA / "exam_mastermind_losses_v1.json")["games"])
    if len(result) != expected:
        raise ValueError("incomplete fixtures")
    return result


class PlanExaminer:
    """Read-only use of the existing Plan C encoder and live action policy."""

    def __init__(self, arena, checkpoint):
        stage = DATA.parent
        sys.path[:0] = [str(stage.parent / "Light_probev1/agent"), str(stage)]
        import planc_model as pm
        from frames import (
            Seat,
            SimPlanCSession,
            ability_costs,
            skip_unused_raster,
            unit_aliases,
        )
        from rollout import live_rule_card

        skip_unused_raster()
        self.pm, self.pick, self.arena = pm, live_rule_card, arena
        self.loaded, self.net = pm.load(str(checkpoint), "cuda")
        self.session, self.seat = SimPlanCSession, Seat
        self.cost = ability_costs(arena.tables)
        SimPlanCSession.aliases = unit_aliases(
            arena.tables, SimPlanCSession(self.loaded, owner=0).uvoc
        )
        self.sessions = {}
        self.seats = {}
        self.h, self.c = torch.zeros(2, arena.count, self.net.H, device="cuda")
        self.rng = {}

    def begin(self, i, q, g):
        sess = self.session(self.loaded, owner=int(q))
        sess.start_episode(SimpleNamespace(tick=0))
        self.sessions[i] = sess
        self.seats[i] = self.seat(self.arena.vectors[i], int(q), self.cost, sess.uvoc)
        self.h[i].zero_()
        self.c[i].zero_()
        self.rng[i] = g.rng

    def act(self, ix, qs):
        v = self.arena
        ctx = [
            self.sessions[i].encode(
                self.seats[i].frame(v.observations[i, q], v.masks[i, q])
            )
            for i, q in zip(ix, qs)
        ]
        o = self.pm.stack_obs([x.obs_np for x in ctx])
        real = o["ent_num"][..., 0] > 0
        widths = np.where(real.any(1), real.shape[1] - real[:, ::-1].argmax(1), 0)
        keep = max(8, -(-int(widths.max()) // 8) * 8)
        packed = self.pm.to_inputs_packed(
            {
                k: x[:, :keep] if k in ("ent_num", "ent_ext", "ent_id") else x
                for k, x in o.items()
            },
            "cuda",
        )
        out, lp, _, self.h[ix], self.c[ix] = self.pm.act_forward_grouped(
            self.net, packed, self.h[ix], self.c[ix], widths
        )
        draw = torch.tensor([self.rng[i].random() for i in ix], device="cuda")
        sel = self.pick(lp, draw=draw, native=True)
        s = sel.cpu().numpy()
        cell = np.full(len(s), -1)
        play = np.flatnonzero((s >= 1) & (s <= 4))
        if len(play):
            mask = np.stack(
                [
                    np.asarray(
                        self.sessions[ix[j]].legal_cells(ctx[j], int(s[j])), bool
                    ).reshape(576)
                    for j in play
                ]
            )
            j = torch.as_tensor(play, device="cuda")
            cell[play] = (
                self.pm.place_logprobs(
                    self.net, out, j, sel[j], torch.as_tensor(mask, device="cuda")
                )
                .argmax(1)
                .cpu()
                .numpy()
            )
        return [
            self.seats[i].action(self.sessions[i].commit(x, int(c), int(t))[0])
            for i, x, c, t in zip(ix, ctx, s, cell)
        ]


@torch.inference_mode()
def examine(
    cfg, path, mode="quick", opponent="orig", battles=16, include_mm_losses=False
):
    from bot import MastermindBot

    hero_deck = resolve_deck(cfg)
    use_furnace_losses = hero_deck == FURNACE
    games = fixtures(
        mode,
        include_mm_losses=include_mm_losses,
        deck=hero_deck,
        include_furnace_losses=use_furnace_losses,
    )
    rows = []
    bot = MastermindBot(checkpoint=path, device="cuda", dtype="bf16")
    examiner = (
        cfg["orig"]
        if opponent == "orig"
        else cfg.get(
            "u280", DATA.parent.parent / "Light_probev1/modele/Kylmaro-PlanC-u280.pt"
        )
    )
    errors = Counter(faults=0, illegal=0, refused=0)
    a = Arena(cfg, min(len(games), battles))
    try:
        bot.bind(a)
        if opponent == "orig":
            opp = MastermindBot(checkpoint=examiner, device="cuda", dtype="bf16")
            opp.bind(a)
        else:
            opp = PlanExaminer(a, examiner)
        # Common starts avoid splitting the original bot into one forward per distinct age.
        for start in range(0, len(games), a.count):
            batch = games[start : start + a.count]
            active_len = len(batch)
            if active_len < a.count:
                batch = batch + [games[0]] * (a.count - active_len)
            live = set(range(active_len))
            uses = Counter()
            for i, g in enumerate(batch):
                q = g["seat"]
                if i == 0:
                    players = a.reset_wave(batch)
                bot.begin(i, q, players[i][q])
                opp.begin(i, 1 - q, players[i][1 - q])
            for _ in range(1500):
                if not live:
                    break
                ix = np.array(sorted(live))
                qs = np.array([batch[i]["seat"] for i in ix])
                a.observe(ix)
                moves = bot.act(ix, qs)
                replies = opp.act(ix, 1 - qs)
                action_matrix = np.zeros((a.count, 2), dtype=np.int32)
                for i, q, x, y in zip(ix, qs, moves, replies):
                    uses[i] += int(x >= a.schema.first_ability)
                    action_matrix[i] = [x, y] if q == 0 else [y, x]
                outcomes = a.step_batch(action_matrix, errors, ix)
                for i, q, x, y in zip(ix, qs, moves, replies):
                    r = outcomes[int(i)]
                    if r == "fault":
                        raise RuntimeError("exam fault")
                    if r is not None:
                        live.remove(i)
                        rows.append(
                            dict(
                                batch[i],
                                index=int(start + i),
                                result=r,
                                abilities=len(a.casts[i]),
                                submitted=uses[i],
                            )
                        )
            if live:
                raise RuntimeError("exam timeout")
            print("exam", opponent, len(rows), "/", len(games), flush=True)
    finally:
        a.close()
    rows.sort(key=lambda r: r["index"])
    report = {
        "candidate": sha(path),
        "examiner": sha(examiner),
        "mode": mode,
        "include_mm_losses": bool(include_mm_losses),
        "deck": hero_deck,
        "include_furnace_losses": use_furnace_losses,
        "seed": 77,
        "live_queue": True,
        "rule": bot.describe(),
        "errors": dict(errors),
        "games": rows,
        "summary": {},
    }
    for source in ["all", "losses", "mm_losses", "general", "mirror"]:
        selected = [r for r in rows if source == "all" or r["source"] == source]
        if selected:
            report["summary"][source] = {
                "games": len(selected),
                "win_rate": float(np.mean([(1 + r["result"]) / 2 for r in selected])),
                "abilities_per_game": float(
                    np.mean([r["abilities"] for r in selected])
                ),
            }
    return report


def compare(a, b):
    for k in ("examiner", "seed", "live_queue", "mode"):
        if a[k] != b[k]:
            raise ValueError(k)
    inc = bool(a.get("include_mm_losses", False))
    if inc != bool(b.get("include_mm_losses", False)):
        raise ValueError("include_mm_losses")
    deck_a = a.get("deck", FURNACE)
    deck_b = b.get("deck", FURNACE)
    if deck_a != deck_b:
        raise ValueError("deck")
    furnace_a = bool(a.get("include_furnace_losses", deck_a == FURNACE))
    furnace_b = bool(b.get("include_furnace_losses", deck_b == FURNACE))
    if furnace_a != furnace_b:
        raise ValueError("include_furnace_losses")
    if any(r["errors"][k] for r in (a, b) for k in ("faults", "illegal", "refused")):
        raise ValueError("faulted exam")
    fixtures_a = fixtures(
        a["mode"],
        include_mm_losses=inc,
        deck=deck_a,
        include_furnace_losses=furnace_a,
    )
    slices = {"all": []}
    for x, y, g in zip(a["games"], b["games"], fixtures_a, strict=True):
        if any(x[k] != v or y[k] != v for k, v in g.items()):
            raise ValueError("unpaired fixture")
        delta = (y["result"] - x["result"]) * 50.0
        slices.setdefault(g["source"], []).append(delta)
        slices["all"].append(delta)
    out = {}
    for name, deltas in slices.items():
        per = np.array(deltas).reshape(-1, 2).mean(1)
        rng = np.random.default_rng(0)
        boot = per[rng.integers(0, len(per), (5000, len(per)))].mean(1)
        out[name] = {
            "delta_pp": float(per.mean()),
            "ci95_pp": np.percentile(boot, [2.5, 97.5]).tolist(),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT)
    ap.add_argument("--run", required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--mode", choices=["quick", "full", "smoke"], default="quick")
    ap.add_argument("--examiner", choices=["orig", "u280", "both"], default="orig")
    ap.add_argument("--battles", type=int, default=16)
    ap.add_argument(
        "--include-mm-losses",
        action="store_true",
        help="Also include exam_mastermind_losses_v1.json (22 paired real HoF losses).",
    )
    args = ap.parse_args()
    cfg = setup(args.config)
    root = run_dir(cfg, args.run) / "exams"
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for opp in ["orig", "u280"] if args.examiner == "both" else [args.examiner]:
        report = examine(
            cfg,
            args.candidate,
            args.mode,
            opp,
            args.battles,
            include_mm_losses=args.include_mm_losses,
        )
        suffix = "_mmloss" if args.include_mm_losses else ""
        name = f"{args.mode}{suffix}_{opp}_{args.candidate.stem}"
        if args.baseline or args.mode == "full":
            base = examine(
                cfg,
                args.baseline or cfg["orig"],
                args.mode,
                opp,
                args.battles,
                include_mm_losses=args.include_mm_losses,
            )
            report["paired"] = compare(base, report)
            write(root / (name + "_baseline.json"), base)
        write(root / (name + ".json"), report)
        print(report["summary"], report["errors"], report.get("paired"))


if __name__ == "__main__":
    main()
