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


def pack_chunks(chunks, device):
    """Pack variable-length chunks as ``(B, T, ...)`` tensors.

    Padding is deliberately filled with the last real row of each chunk.  The
    returned ``valid`` mask makes those rows invisible to the learner, while
    keeping the spatial encoder's shape contract intact for a single batched
    CUDA launch.
    """
    if not chunks:
        raise ValueError("pack_chunks requires at least one chunk")
    batch = len(chunks)
    lengths = np.asarray([len(ch) for ch in chunks], dtype=np.int64)
    if np.any(lengths <= 0):
        raise ValueError("empty chunk")
    tmax = int(lengths.max())
    def frame_of(row):
        return row["obs"] if isinstance(row, dict) and "obs" in row else row

    frames = []
    valid = np.zeros((batch, tmax), dtype=bool)
    for b, ch in enumerate(chunks):
        frames.extend([frame_of(r) for r in ch])
        valid[b, : len(ch)] = True
        if len(ch) < tmax:
            frames.extend([frame_of(ch[-1])] * (tmax - len(ch)))
    flat, widths = pack(frames, device)
    obs = {k: v.reshape(batch, tmax, *v.shape[1:]) for k, v in flat.items()}
    return obs, widths.reshape(batch, tmax), torch.as_tensor(valid, device=device)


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


def temporal_batch(block, x, past, starts, window, tokens, dtype):
    """Batched form of :func:`temporal` with independently sized prefixes.

    Prefixes are right-padded and masked per row.  The position and causal
    masks are built from each row's absolute stream step, so this is identical
    to running ``temporal`` once per chunk while allowing SDPA to process the
    batch in one call.
    """
    from mastermind.model import rope_cos_sin

    dev = x.device
    batch, length = x.shape[:2]
    step = torch.arange(length, device=dev, dtype=torch.long) // tokens
    starts = starts.to(device=dev, dtype=torch.long).reshape(batch)
    positions = starts[:, None] + step[None, :]
    cos, sin = rope_cos_sin(
        positions.reshape(-1), block.head_dim, dev, x.dtype
    )
    cos = cos.reshape(batch, length, -1)
    sin = sin.reshape(batch, length, -1)
    q, k, v = block.project_qkv_step(x, cos, sin)

    prefix_lengths = torch.as_tensor(
        [min(int(s), window - 1) * tokens for s in starts.detach().cpu().tolist()],
        device=dev,
        dtype=torch.long,
    )
    pmax = int(prefix_lengths.max().item()) if batch else 0
    heads, head_dim = k.shape[1], k.shape[-1]
    old_k = k.new_zeros((batch, heads, pmax, head_dim))
    old_v = v.new_zeros((batch, heads, pmax, head_dim))
    for b, plen in enumerate(prefix_lengths.tolist()):
        if plen:
            old_k[b, :, :plen] = past[b][0].to(device=dev, dtype=k.dtype)
            old_v[b, :, :plen] = past[b][1].to(device=dev, dtype=v.dtype)
    keys = torch.cat((old_k, k), dim=2)
    values = torch.cat((old_v, v), dim=2)

    prefix_pos = starts[:, None] - (prefix_lengths // tokens)[:, None] + (
        torch.arange(pmax, device=dev)[None, :] // tokens
    )
    key_pos = torch.cat((prefix_pos, positions), dim=1)
    age = positions[:, :, None] - key_pos[:, None, :]
    mask = (age >= 0) & (age < window)
    if pmax:
        mask[:, :, :pmax] &= (
            torch.arange(pmax, device=dev)[None, None, :] < prefix_lengths[:, None, None]
        )
    y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask[:, None])
    x = x + block.out(y.transpose(1, 2).reshape_as(x))
    return x + block.ffn(block.norm2(x))


def seq_forward(actor, critic, obs, widths, prefix, cand, dtype):
    """Single-chunk compatibility wrapper around :func:`seq_forward_batch`."""
    out = seq_forward_batch(
        actor,
        critic,
        {k: v.unsqueeze(0) for k, v in obs.items()},
        widths.reshape(1, -1),
        [prefix],
        cand.reshape(1, -1),
        dtype,
        valid=torch.ones((1, cand.numel()), device=cand.device, dtype=torch.bool),
    )
    return {
        k: (v[0] if k in ("d", "gate_logits", "cand_logits", "value") else v)
        for k, v in out.items()
        if k not in ("valid", "tile_rows")
    }


def seq_forward_batch(actor, critic, obs, widths, prefixes, cand, dtype, valid=None):
    """Batched causal sequence forward for ``cand`` shaped ``(B, T)``.

    ``prefixes`` contains one snapshot per row.  Outputs retain the padded
    ``(B, T, ...)`` shape and include ``valid`` so callers can flatten only
    real trajectory rows before calculating PPO losses.
    """
    cfg = actor.config
    dev = cand.device
    if cand.ndim != 2 or len(prefixes) != cand.shape[0]:
        raise ValueError("cand must be (B,T) and prefixes must have length B")
    batch, length = cand.shape
    if valid is None:
        valid = torch.ones((batch, length), device=dev, dtype=torch.bool)
    flat_obs = {k: v.reshape(batch * length, *v.shape[2:]) for k, v in obs.items()}
    flat_widths = widths.reshape(-1)
    with torch.autocast(
        dev.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
    ):
        board, mask, xy, radius, scene, cond, h = spatial(actor, flat_obs, flat_widths)
        board = board.reshape(batch, length, *board.shape[1:])
        mask = mask.reshape(batch, length, *mask.shape[1:])
        xy = xy.reshape(batch, length, *xy.shape[1:])
        radius = radius.reshape(batch, length, *radius.shape[1:])
        scene = scene.reshape(batch, length, *scene.shape[1:])
        cond = cond.reshape(batch, length, *cond.shape[1:])
        h = h.reshape(batch, length, *h.shape[1:]).to(dtype)
        long = h
        for i, block in enumerate(actor.long_blocks):
            long = temporal_batch(
                block,
                long,
                [p.rings[i] for p in prefixes],
                torch.as_tensor([p.start for p in prefixes], device=dev),
                cfg.long_window,
                1,
                dtype,
            )
        long = actor.long_norm(long)
        short = scene.to(dtype) + actor.scene_slot_emb.to(dtype)
        short = short.reshape(batch, length * cfg.scene_tokens, -1)
        short = temporal_batch(
            actor.short_blocks[0],
            short,
            [p.rings[2] for p in prefixes],
            torch.as_tensor([p.start for p in prefixes], device=dev),
            cfg.short_window,
            cfg.scene_tokens,
            dtype,
        )
        short = actor.short_norm(short.reshape_as(scene))
        board_f = board.reshape(batch * length, *board.shape[2:])
        mask_f = mask.reshape(batch * length, *mask.shape[2:])
        cond_f = cond.reshape(batch * length, *cond.shape[2:])
        short_f = short.reshape(batch * length, *short.shape[2:])
        d_f = actor.fuse_decision(
            long.reshape(batch * length, -1),
            actor.short_pool_proj(short_f),
            cond_f,
            board_f,
            mask_f,
        )
        d = d_f.reshape(batch, length, -1)
        role_f = flat_obs["role"]
        identity_f = flat_obs["identity"]
        ability_card_f = flat_obs["ability_card"]
        ability_unit_slot_f = flat_obs["ability_unit_slot"]
        heroes = actor.gather_heroes(board_f, role_f, ability_unit_slot_f)
        cs = actor.build_candidates(
            board_f, identity_f, ability_card_f, *heroes
        )
        legal_f = flat_obs["legal_cand"]
        gate = actor.gate_logits(d_f, cs, legal_f).reshape(batch, length, -1)
        scores = actor.cand_logits(d_f, cs, legal_f).reshape(batch, length, -1)
        cand_f = cand.reshape(-1)
        j = torch.where((cand_f >= 0) & (cand_f < 4))[0]
        tiles = (
            actor.tile_head(
                d_f[j],
                cs[j, cand_f[j]],
                board_f[j],
                short.reshape(batch * length, *short.shape[2:])[j],
                xy.reshape(batch * length, *xy.shape[2:])[j],
                radius.reshape(batch * length, *radius.shape[2:])[j],
                mask_f[j],
            )
            if len(j)
            else d.new_empty((0, 576))
        )
        # Tile rows are sparse in chronological order, matching the legacy API.
        valid_flat = valid.reshape(-1)
        tile_rows = j[valid_flat[j]]
    return {
        "d": d,
        "gate_logits": gate,
        "cand_logits": scores,
        "tile_logits": tiles,
        "value": critic(d),
        "tile_rows": tile_rows,
        "valid": valid,
    }
