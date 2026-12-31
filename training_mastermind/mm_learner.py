"""Factorized on-policy PPO on whole episodes, gradients accumulated by chunk."""

import math
import random

import numpy as np
import torch

from mm_model import TrainingPolicy, write
from mm_seq import pack, pack_chunks, seq_forward, seq_forward_batch


def masked_lp(x, legal):
    # Empty rows have no distribution. Return finite zeros outside support.
    safe = legal.clone()
    safe[:, 0] |= ~legal.any(-1)
    return (
        x.float()
        .masked_fill(~safe, -torch.inf)
        .log_softmax(-1)
        .masked_fill(~legal, 0.0)
    )


def factorized(out, legal, cand, tile, tmask, ref=None):
    act = cand >= 0
    play = act & (cand < 4)
    can = legal.any(-1)
    gm = torch.stack((torch.ones_like(can), can), 1)
    gl = masked_lp(out["gate_logits"], gm)
    cl = masked_lp(out["cand_logits"], legal)
    tl = masked_lp(out["tile_logits"], tmask)

    def picked(lp, choice):
        return lp.gather(1, choice.long().reshape(-1, 1)).squeeze(1)

    logp = picked(gl, act) + act * picked(cl, cand.clamp_min(0))
    logp = logp.index_add(0, torch.where(play)[0], picked(tl, tile))

    def entropy(lp):
        return -(lp.exp() * lp).sum(-1)

    components = {
        "ent_gate": entropy(gl),
        "ent_cand": entropy(cl) * can,
        "ent_tile": torch.zeros_like(logp).masked_scatter(play, entropy(tl)),
    }
    if ref is not None:

        def kl(lp, target, mask):
            diff = lp - masked_lp(target, mask)
            return (lp.exp() * diff).sum(-1)

        kg = kl(gl, ref["gate_logits"], gm)
        kc = kl(cl, ref["cand_logits"], legal)
        kt = kl(tl, ref["tile_logp"], tmask)
        components["kl_ref"] = ((kg + gl[:, 1].exp() * kc) * can).index_add(
            0, torch.where(play)[0], kt
        )
    return logp, components


def prepare(episodes, cfg):
    chunks = []
    for ep in episodes:
        value = adv = adv_v = 0.0
        for r in reversed(ep):
            delta = r["reward"] + cfg["gamma"] * value - r["value"]
            value = r["value"]
            adv = delta + cfg["gamma"] * cfg["policy_lambda"] * adv
            adv_v = delta + cfg["gamma"] * cfg["gae_lambda"] * adv_v
            r.update(adv=adv, target=value + adv_v)
        size = cfg["seq_len"]
        chunks.extend(ep[i : i + size] for i in range(0, len(ep), size))
    a = np.asarray([r["adv"] for ch in chunks for r in ch])
    mean, sd = a.mean(), max(a.std(), 1e-8)
    for ch in chunks:
        for r in ch:
            r["adv"] = float((r["adv"] - mean) / sd)
    return chunks


class Learner:
    def __init__(self, cfg, actor, critic, ema):
        self.cfg, self.actor, self.critic, self.ema = cfg, actor, critic, ema
        self.device = next(actor.parameters()).device
        self.opt = torch.optim.AdamW(
            [{"params": actor.parameters()}, {"params": critic.parameters()}],
            weight_decay=0.0,
            eps=1e-5,
        )
        self.steps = self.update = 0
        self.lr_scale = 1.0

    def recompute(self, ch):
        return self.recompute_batch([ch])

    def recompute_batch(self, chunks):
        """Recompute one or more chunks in a single batched sequence forward."""
        if not chunks:
            raise ValueError("empty chunk batch")
        all_rows = [r for ch in chunks for r in ch]
        def column(key, rows=all_rows, shape=(), dtype=torch.float32):
            return torch.as_tensor(
                np.asarray([r[key] for r in rows]), device=self.device, dtype=dtype
            ).reshape(len(rows), *shape)

        plays = [r for r in all_rows if 0 <= r["cand"] < 4]
        obs, widths, valid = pack_chunks(chunks, self.device)
        batch, length = valid.shape
        cand_np = np.full((batch, length), -1, dtype=np.int64)
        prefixes = []
        for b, ch in enumerate(chunks):
            cand_np[b, : len(ch)] = [r["cand"] for r in ch]
            prefixes.append(ch[0]["prefix"])
        cand = torch.as_tensor(cand_np, device=self.device, dtype=torch.long)
        out = seq_forward_batch(
            TrainingPolicy(self.actor), self.critic, obs, widths, prefixes, cand,
            torch.bfloat16, valid=valid,
        )
        valid_flat = valid.reshape(-1)
        play_all = (cand.reshape(-1) >= 0) & (cand.reshape(-1) < 4)
        out = dict(out)
        out["tile_logits"] = out["tile_logits"][valid_flat[play_all]]
        out["d"] = out["d"].reshape(-1, out["d"].shape[-1])[valid_flat]
        out["gate_logits"] = out["gate_logits"].reshape(-1, 2)[valid_flat]
        out["cand_logits"] = out["cand_logits"].reshape(-1, 6)[valid_flat]
        out["value"] = out["value"].reshape(-1)[valid_flat]
        cand = cand.reshape(-1)[valid_flat]
        ref = {
            "gate_logits": column("ref_gate_logits", shape=(2,)),
            "cand_logits": column("ref_cand_logits", shape=(6,)),
            "tile_logp": column("ref_tile_logp", plays, (576,)),
        }
        lp, parts = factorized(
            out,
            obs["legal_cand"].reshape(-1, obs["legal_cand"].shape[-1])[valid_flat],
            cand,
            column("tile", plays, dtype=torch.long),
            column("tile_mask", plays, (576,), torch.bool),
            ref,
        )
        return lp, out["value"], parts, column

    @torch.no_grad()
    def check(self, chunks, root):
        diffs = []
        for ch in chunks:
            lp, val, _, col = self.recompute(ch)
            diffs.append(
                torch.stack(((lp - col("logp")).abs(), (val - col("value")).abs()), 1)
            )
        d = torch.cat(diffs)
        stats = {
            "rows": len(d),
            "chunks": len(chunks),
            "logp_mean_diff": d[:, 0].mean().item(),
            "logp_max_diff": d[:, 0].max().item(),
            "value_max_diff": d[:, 1].max().item(),
        }
        ok = stats["logp_mean_diff"] < 0.005 and stats["value_max_diff"] < 0.02
        write(root / "first_batch_check.json", dict(stats, passed=ok))
        if not ok:
            raise RuntimeError(str(stats))
        return stats

    def train(self, chunks, warm, profile=False):
        cfg = self.cfg
        self.actor.requires_grad_(not warm)
        progress = min(self.steps / cfg["lr_decay_steps"], 1.0)
        lr = self.lr_scale * cfg["lr"] * (1 - progress * (1 - cfg["lr_floor"]))
        self.opt.param_groups[0]["lr"] = 0.0 if warm else lr
        self.opt.param_groups[1]["lr"] = cfg["critic_warmup_lr"] if warm else lr
        random.shuffle(chunks)
        metrics = []
        n = sum(map(len, chunks))
        for b in range(min(cfg["minibatches"], len(chunks))):
            group = chunks[b :: cfg["minibatches"]]
            count = sum(map(len, group))
            self.opt.zero_grad(set_to_none=True)
            batch_size = max(1, int(cfg.get("seq_batch_size", 1)))
            for first in range(0, len(group), batch_size):
                lp, v, parts, col = self.recompute_batch(group[first : first + batch_size])
                ratio_log = lp - col("logp")
                ratio = ratio_log.exp()
                adv = col("adv")
                clip = cfg["clip"]
                policy = -torch.minimum(
                    ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv
                )
                value = (v - col("target")).square()
                loss = cfg["vf_coef"] * value
                if not warm:
                    loss = loss + policy + cfg["kl_ref"] * parts["kl_ref"]
                    for key in ("ent_gate", "ent_cand", "ent_tile"):
                        loss = loss - cfg[key] * parts[key]
                parts.update(
                    loss=loss,
                    vf_loss=value,
                    approx_kl=ratio - 1 - ratio_log,
                    clipfrac=((ratio - 1).abs() > clip).float(),
                )
                metrics.append(torch.stack([x.detach().sum() for x in parts.values()]))
                (loss.sum() / count).backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in self.opt.param_groups for p in g["params"]],
                cfg["grad_clip"],
                error_if_nonfinite=True,
            )
            if not profile:
                self.opt.step()
        result = dict(zip(parts, (torch.stack(metrics).sum(0) / n).tolist()))
        if not all(math.isfinite(x) for x in result.values()):
            raise FloatingPointError(result)
        if not profile:
            self.steps += n
            self.update += 1
            if not warm:
                with torch.no_grad():
                    for dst, src in zip(
                        self.ema.parameters(), self.actor.parameters(), strict=True
                    ):
                        dst.lerp_(src, 1 - cfg["ema_decay"])
        return dict(
            result,
            warmup=warm,
            actor_lr=self.opt.param_groups[0]["lr"],
            critic_lr=self.opt.param_groups[1]["lr"],
        )
