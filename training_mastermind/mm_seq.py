"""Differentiable truncated BPTT. A chunk never spans a seat reset."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

FIELDS = (
    "role",
    "identity",
    "buff_ids",
    "nums",
    "prev",
    "ability_card",
    "legal_cand",
    "ability_unit_slot",
)


@dataclass
class Prefix:
    start: int
    rings: tuple


def snapshot(hist, seat):
    """Copy already rotated keys and unrotated values, oldest first, before writing t."""
    start = int(hist.step_cpu[seat])
    rings = []
    for k, v in hist._rings:
        w = k.size(2)
        slots = torch.arange(max(0, start - w + 1), start, device=k.device) % w
        rings.append(
            tuple(x[seat].index_select(1, slots).flatten(1, -2).cpu() for x in (k, v))
        )
    return Prefix(start, tuple(rings))


def compact(enc, i):
    n = max(29, int(np.flatnonzero(enc["role"][i])[-1]) + 1)
    return {k: (enc[k][i, :n] if k in FIELDS[:4] else enc[k][i]).copy() for k in FIELDS}


def pack(frames, device):
    widths = np.array([len(x["role"]) for x in frames])
    width = (widths + 15) // 16 * 16
    arrays = {}
    for key in FIELDS:
        if key in FIELDS[:4]:
            x = frames[0][key]
            a = np.zeros((len(frames), int(width.max()), *x.shape[1:]), x.dtype)
            for i, f in enumerate(frames):
                a[i, : widths[i]] = f[key]
        else:
            a = np.stack([f[key] for f in frames])
        arrays[key] = torch.as_tensor(a, device=device)
    return arrays, width


def spatial(actor, obs, widths):
    """Bucket expensive geometry and scene attention, then restore temporal order."""
    ids = []
    pieces = []
    width = int(widths.max())
    for w in np.unique(widths):
        idx = torch.as_tensor(np.flatnonzero(widths == w), device=obs["role"].device)
        ids.append(idx)
        board, mask, xy, radius = actor.encode_board(
            *(obs[k][idx, :w] for k in FIELDS[:4])
        )
        scene = actor.extract_scene_tokens(board, mask)
        cond = actor.conditioning_embed(len(idx), board.dtype)
        macro = actor.make_long_token(
            board[:, 0], actor.short_pool_proj(scene), obs["prev"][idx], cond
        )
        pad = width - int(w)
        pieces.append(
            (
                F.pad(board, (0, 0, 0, pad)),
                F.pad(mask, (0, pad)),
                F.pad(xy, (0, 0, 0, pad)),
                F.pad(radius, (0, pad)),
                scene,
                cond,
                macro,
            )
        )
    restore = torch.cat(ids).argsort()
    return tuple(torch.cat(x)[restore] for x in zip(*pieces))


def temporal(block, x, past, start, window, tokens, dtype):
    """One SDPA per layer. All scene queries at a given time can see each other."""
    from mastermind.model import rope_cos_sin

    dev = x.device
    t = start + torch.arange(x.shape[1], device=dev) // tokens
    cos, sin = rope_cos_sin(t, block.head_dim, dev, dtype)
    q, k, v = block.project_qkv_step(x, cos, sin)
    p = past[0].size(1)
    if p != min(start, window - 1) * tokens:
        raise ValueError("incomplete temporal prefix")
    k, v = (
        torch.cat((old.to(device=dev, dtype=new.dtype).unsqueeze(0), new), dim=2)
        for old, new in zip(past, (k, v))
    )
    tau = start - p // tokens + torch.arange(k.size(2), device=dev) // tokens
    age = t[:, None] - tau
    mask = (age >= 0) & (age < window)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x = x + block.out(y.transpose(1, 2).reshape_as(x))
    return x + block.ffn(block.norm2(x))


def seq_forward(actor, critic, obs, widths, prefix, cand, dtype):
    """cand=-1 denotes wait. tile_logits is sparse in chronological order."""
    cfg = actor.config
    len(widths)
    dev = cand.device
    with torch.autocast(
        dev.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
    ):
        board, mask, xy, radius, scene, cond, h = spatial(actor, obs, widths)
        h = h.to(dtype)[None]
        for i, block in enumerate(actor.long_blocks):
            h = temporal(
                block, h, prefix.rings[i], prefix.start, cfg.long_window, 1, dtype
            )
        long = actor.long_norm(h[0])
        short = scene.to(dtype) + actor.scene_slot_emb.to(dtype)
        short = temporal(
            actor.short_blocks[0],
            short.reshape(1, -1, cfg.d_model),
            prefix.rings[2],
            prefix.start,
            cfg.short_window,
            cfg.scene_tokens,
            dtype,
        )
        short = actor.short_norm(short.reshape_as(scene))
        d = actor.fuse_decision(long, actor.short_pool_proj(short), cond, board, mask)
        heroes = actor.gather_heroes(board, obs["role"], obs["ability_unit_slot"])
        cs = actor.build_candidates(
            board, obs["identity"], obs["ability_card"], *heroes
        )
        gate = actor.gate_logits(d, cs, obs["legal_cand"])
        scores = actor.cand_logits(d, cs, obs["legal_cand"])
        j = torch.where((cand >= 0) & (cand < 4))[0]
        tiles = (
            actor.tile_head(
                d[j], cs[j, cand[j]], board[j], short[j], xy[j], radius[j], mask[j]
            )
            if len(j)
            else d.new_empty((0, 576))
        )
    return {
        "d": d,
        "gate_logits": gate,
        "cand_logits": scores,
        "tile_logits": tiles,
        "value": critic(d),
    }
