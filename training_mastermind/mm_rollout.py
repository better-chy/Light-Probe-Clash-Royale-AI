"""Synchronous policy versions, asynchronous battle resets. Only own seats enter PPO."""

from collections import Counter

import numpy as np
import torch

from mm_env import Arena, League, commit, encode
from mm_learner import factorized, masked_lp
from mm_model import TrainingPolicy
from mm_seq import FIELDS, compact, snapshot


def sample(lp, legal):
    # Categorical over all legal choices, without temperature, top-p, or probability clipping.
    logits = lp.float().masked_fill(~legal, -torch.inf)
    logits[~legal.any(1), 0] = 0
    return torch.distributions.Categorical(logits=logits).sample()


def tiles(hist, ctx, j, c):
    if not len(j):
        return ctx["d"].new_empty((0, 576))
    return hist.tile_logits(
        ctx["d"][j],
        ctx["cands"][j, c],
        *(ctx[k][j] for k in ("board", "h_short", "sp_xy", "sp_radius", "key_mask")),
    )


def subset(enc, ids):
    return {k: enc[k][ids] for k in FIELDS}


def trained(ctx, ref, hist, reference, critic, enc, masks, n):
    dev = ctx["d"].device
    tensor = lambda x: torch.as_tensor(x, device=dev)
    legal = tensor(enc["legal_cand"][:n])
    out = {k: ctx[k][:n] for k in ("gate_logits", "cand_logits")}
    can = legal.any(1)
    gate = sample(out["gate_logits"], torch.stack((torch.ones_like(can), can), 1))
    cand = sample(out["cand_logits"], legal).masked_fill(gate == 0, -1)
    j = torch.where((cand >= 0) & (cand < 4))[0]
    cm = cand[j]
    mask = tensor(masks[:n, 1:2305].reshape(n, 4, 576))[j, cm].bool()
    out["tile_logits"] = tiles(hist, ctx, j, cm)
    target = (
        masked_lp(tiles(reference, ref, j, cm), mask)
        .masked_fill(~mask, -30.0)
        .half()
        .cpu()
        .numpy()
    )
    tile = sample(out["tile_logits"], mask) if len(j) else j
    lp, _ = factorized(out, legal, cand, tile, mask)
    val = critic(ctx["d"][:n])
    ab = (
        out["gate_logits"].float().softmax(1)[:, 1]
        * out["cand_logits"].float().softmax(1)[:, 4:].sum(1)
        * legal[:, 4:].any(1)
    )
    info = (
        torch.cat(
            (
                lp[:, None],
                val[:, None],
                ab[:, None],
                ref["gate_logits"][:n].float(),
                ref["cand_logits"][:n].float(),
            ),
            1,
        )
        .cpu()
        .numpy()
    )
    candidates = cand.cpu().tolist()
    played = {
        int(i): (int(t), m, l)
        for i, t, m, l in zip(
            j.cpu().tolist(), tile.cpu().tolist(), mask.cpu().numpy(), target
        )
    }
    records = []
    for i, c in enumerate(candidates):
        head = enc["headers"][i]
        full = head["own_bank_bps"] >= 99999 or head["own_elixir_bps"] >= 100000
        t, m, l = played.get(i, (-1, None, None))
        x = info[i]
        records.append(
            {
                "obs": compact(enc, i),
                "cand": c,
                "tile": t,
                "tile_mask": m,
                "logp": float(x[0]),
                "value": float(x[1]),
                "ab_prob": float(x[2]),
                "ref_gate_logits": x[3:5].copy(),
                "ref_cand_logits": x[5:].copy(),
                "ref_tile_logp": l,
                "reward": -0.0005 if full else 0.0,
            }
        )
    return records


def opponents(bot, enc, masks, slots, n, indices, hist, ctx, offset, diverse):
    from bot import _draw_masked

    acts = {}
    g = ctx["gate_logits"][offset:].float().cpu().numpy()
    c = ctx["cand_logits"][offset:].float().cpu().numpy()
    played = []
    for j, i in enumerate(indices):
        rng = bot.rngs[slots[n + i]]
        temp, p = (0.50, 0.95) if diverse[i] else (0.25, 0.9)
        legal = enc["legal_cand"][n + i]
        choice = -1
        if legal.any() and _draw_masked(g[j], None, 1.0, 1.0, rng) == 1:
            choice = _draw_masked(c[j], legal, temp, p, rng)
        acts[i] = (choice, -1)
        if 0 <= choice < 4:
            played.append((i, j + offset, choice))
    if played:
        ids, rows, choices = zip(*played)
        logits = tiles(hist, ctx, list(rows), list(choices)).float().cpu().numpy()
        for i, c, x in zip(ids, choices, logits):
            temp, p = (0.50, 0.95) if diverse[i] else (0.25, 0.9)
            mask = masks[n + i, 1 + c * 576 : 1 + (c + 1) * 576].astype(bool)
            acts[i] = (c, _draw_masked(x, mask, temp, p, bot.rngs[slots[n + i]]))
    return acts


class Collector:
    def __init__(self, cfg, actor, critic):
        from bot import MastermindBot
        from mastermind.history import StreamingHistory

        self.cfg, self.critic = cfg, critic
        self.league = League(cfg)
        self.arena = Arena(cfg, cfg["battles"])
        self.orig = MastermindBot(checkpoint=cfg["orig"], device="cuda", dtype="bf16")
        self.orig.bind(self.arena)
        self.orig.hist.policy = TrainingPolicy(self.orig.policy)
        self.hist = StreamingHistory(
            TrainingPolicy(actor),
            2 * cfg["battles"],
            torch.device("cuda"),
            dtype=torch.bfloat16,
        )

    @torch.inference_mode()
    def collect(self):
        a, bot, hist = self.arena, self.orig, self.hist
        count = Counter(
            faults=0,
            illegal=0,
            refused=0,
            last_ability_run_refusal=0,
            last_run_refusal=0,
        )
        episodes, results = [], []
        target = int(self.cfg["games_per_update"])
        completed = 0
        while completed < target:
            # A wave starts all JVM slots together.  If the final wave is
            # partial, unused slots still receive valid games but are ignored
            # so VectorBattle.reset remains a single native call.
            specs = [self.league.draw() for _ in range(a.count)]
            players = a.reset_wave(specs)
            for i in range(a.count):
                for q in (0, 1):
                    bot.begin(i, q, players[i][q])
            hist.reset_seats(np.arange(2 * a.count))
            active_count = min(a.count, target - completed)
            live = {i: [] for i in range(active_count)}
            frame = 0
            while live:
                ids = np.array(sorted(live), dtype=np.int64)
                n = len(ids)
                a.observe(ids)
                specs = [a.specs[i] for i in ids]
                own = np.array([s["seat"] for s in specs])
                slots = np.r_[2 * ids + own, 2 * ids + 1 - own]
                enc, masks, raw = encode(bot, a, slots, frame)
                pref = {
                    i: snapshot(hist, slots[j])
                    for j, i in enumerate(ids)
                    if len(live[i]) % self.cfg["seq_len"] == 0
                }
                contexts = {}
                enemy = {}
                for key, h in [("self", hist), ("orig", bot.hist)]:
                    opp = [j for j, s in enumerate(specs) if s["controller"] == key]
                    rows = list(range(n)) + [j + n for j in opp]
                    ctx = contexts[key] = h.step(subset(enc, rows), slots[rows])
                    if opp:
                        enemy.update(opponents(
                            bot, enc, masks, slots, n, opp, h, ctx, n,
                            [s["diverse"] for s in specs],
                        ))
                recs = trained(
                    contexts["self"], contexts["orig"], hist, bot.hist,
                    self.critic, enc, masks, n,
                )
                action_matrix = np.zeros((a.count, 2), dtype=np.int32)
                for j, i in enumerate(ids):
                    r = recs[j]
                    if len(live[i]) % self.cfg["seq_len"] == 0:
                        r["prefix"] = pref.get(i, snapshot(hist, slots[j]))
                    live[i].append(r)
                    q = own[j]
                    action_matrix[i, q] = commit(
                        bot, enc, raw, frame, j, slots[j], r["cand"], r["tile"]
                    )
                    action_matrix[i, 1 - q] = commit(
                        bot, enc, raw, frame, n + j, slots[n + j], *enemy[j]
                    )
                outcomes = a.step_batch(action_matrix, count, ids)
                for i, outcome in outcomes.items():
                    if outcome is None:
                        if len(live[i]) > 1500:
                            raise RuntimeError("battle stalled")
                        continue
                    episode = live.pop(i)
                    if outcome == "fault":
                        if count["faults"] > self.cfg["stop"]["faults"]:
                            raise RuntimeError(f"faults={count['faults']}")
                        continue
                    episode[-1]["reward"] += outcome
                    episodes.append(episode)
                    results.append(dict(
                        a.specs[i], result=outcome, steps=len(episode),
                        confirmed_casts=len(a.casts[i]),
                        abilities=sum(x["cand"] >= 4 for x in episode),
                    ))
                frame += 1
            completed = len(results)
        steps = sum(map(len, episodes))
        legal = sum(
            r["obs"]["legal_cand"][4:].any().item() for ep in episodes for r in ep
        )
        uses = sum(g["abilities"] for g in results)
        stats = dict(
            count,
            games=len(results),
            rows=steps,
            ability_uses=uses,
            submitted_per_game=uses / len(results),
            abilities_per_game=sum(g["confirmed_casts"] for g in results)
            / len(results),
            ab_legal_rate=legal / steps,
            ab_prob_mean=sum(r["ab_prob"] for ep in episodes for r in ep)
            / max(1, legal),
            sources=dict(Counter(g["source"] for g in results)),
            controllers=dict(Counter(g["controller"] for g in results)),
        )
        return episodes, results, stats
