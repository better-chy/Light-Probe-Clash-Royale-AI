"""Plan C (Superbaaaaber, Entity V2) and Kylmaro-PlanC (the same network, trained further).

Network code: agent/planc_net, the author's interface
package under its MIT licence (agent/planc_net/LICENSE), unchanged.
The model file is loaded with torch.load(weights_only=True): it can only hold tensors, never code.
Observation: the encoders of the older cr-rl model (cr_rl_adapter.CrRlSession). What Plan C reads and Light does not give:
  ent_combat [128, 30]  all zero: "unknown, use the unit's normal stats", as in its first training data.
  opp_cycle [8, 5]      all zero: "no cycle information".
Decisions: one every 0.25 s, the LSTM state is kept during the match. Whether to play is drawn with the model's own
probability (its timing); when it plays, it takes its best card or ability and its best legal tile.
"""
from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cr_rl_adapter import CrRlSession
from cr_ai.config import _wrap
from cr_ai.env import masks as M_cr


PLANC_KEYS = ("scal", "hand_id", "hand_form", "hand_num", "deck_id", "deck_form", "opp_id", "opp_form", "opp_num",
              "ab_id", "ab_num", "pend_id", "pend_num", "last_id", "last_num", "card_mask", "tstate",
              "ent_id", "ent_num", "ab_ext", "hand_ext", "opp_ext", "ent_ext")
N_CORE = 30
# Game rules the author's encoders need (cr_ai/configs/default.yaml, the values Plan C trained with).
ENV_DEFAULTS = dict(frame_skip=5, max_ticks=6000, min_deploy_tick=90, deploy_delay_ticks=20, grid_w=18, grid_h=32,
                    max_abilities=2, regulation_ticks=3600, double_elixir_tick=2400, triple_elixir_tick=4800,
                    elixir_per_tick=[0.0178, 0.0357, 0.0537], start_elixir=6.0, elixir_max=10.0)


@dataclass
class PlanCLoaded:
    model: Any
    cfg: Any
    place_flat: np.ndarray
    card_cls: np.ndarray
    device: str
    checkpoint_sha256: str
    step: int
    is_planc: bool = True


def _read(path) -> dict | None:
    try:
        d = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        return None
    return d if isinstance(d, dict) else None


def is_planc_checkpoint(checkpoint_path) -> bool:
    d = _read(checkpoint_path)
    if not d or not isinstance(d.get("model"), dict) or not isinstance(d.get("cfg"), dict):
        return False
    m = d["cfg"].get("model") or {}
    return m.get("arch") == "entity" and bool(m.get("dynamic_combat")) and "ent_uid.weight" in d["model"]


def load_planc(checkpoint_path, device: str = "cpu") -> PlanCLoaded:
    from planc_net.model.unit_net import UnitNet
    path = Path(checkpoint_path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    d = _read(path)
    if d is None:
        raise ValueError(f"{path.name}: not a Plan C checkpoint (strict tensor-only load failed)")
    cfg_raw = copy.deepcopy(d["cfg"])
    net = UnitNet(_wrap(cfg_raw), d["model"]).eval()
    net.load_state_dict(d["model"], strict=True)
    if int(net.card_emb.weight.shape[0]) != 148 or int(net.ent_uid.weight.shape[0]) != 569:
        raise ValueError("Plan C lists changed: expected 148 cards / 569 units")
    net.to(device)
    env = dict(ENV_DEFAULTS)
    env.update(cfg_raw.get("env") or {})
    cfg_raw["env"] = env
    place_flat, card_cls = M_cr.all_masks()
    return PlanCLoaded(model=net, cfg=_wrap(cfg_raw), place_flat=place_flat, card_cls=card_cls, device=device,
                       checkpoint_sha256=sha, step=int(d.get("step", 0)))


class _PlanCNet:
    """Gives Plan C's UnitNet the calls CrRlSession makes on the older Net."""

    def __init__(self, net) -> None:
        self.net = net
        self.H = net.H

    def __call__(self, o: dict, state):
        o = dict(o)
        eid = o["ent_id"]
        o["ent_id"] = eid[..., :1]                      # Plan C reads the unit id only (no cell column)
        B, N = eid.shape[0], eid.shape[1]
        o["ent_combat"] = torch.zeros(B, N, N_CORE, dtype=torch.float16, device=eid.device)
        o["opp_cycle"] = torch.zeros(B, 8, 5, dtype=torch.float32, device=eid.device)
        return self.net.forward_policy(o, state)

    def policy_logits(self, card_logits):
        return self.net.policy_logits(card_logits)

    def place_logits(self, out, sel):
        return self.net.place_logits(out, sel)


class PlanCSession(CrRlSession):
    def __init__(self, loaded: PlanCLoaded, owner: int, sample: bool = True, temperature: float = 1.0) -> None:
        # Keep the author's defaults while allowing callers to select the same
        # sampling mode as the base adapter.  The ability fallback below is
        # independent of this choice and remains enabled by default.
        super().__init__(loaded, owner=owner, sample=sample, temperature=temperature)
        self.net = _PlanCNet(loaded.model)
        self.keys = PLANC_KEYS
        self.act_draws = 0
        self.game_mask_used = 0
        # Plan C historically selected the best hand card after its play/no-op
        # draw. This switch restores the base adapter's native-probability
        # ability fallback without changing the 0.25 s decision cadence.
        self.planc_native_ability_draw = os.environ.get("LIGHT_PLANC_NATIVE_ABILITY_DRAW", "1") != "0"

    def _pick_card(self, pol_masked: torch.Tensor) -> int:
        """When: play with the model's own chance of playing (its timing, sampled every 0.25 s).
        What: then its best legal card, with the model's native ability draw preserved."""
        probs = torch.softmax(pol_masked.float(), dim=-1)[0]
        p_act = float(probs[1:].sum())
        draw = getattr(getattr(self, "_rng", None), "random", None)
        random_draw = draw if draw is not None else (lambda: float(torch.rand(()).item()))
        if p_act <= 0.0 or random_draw() >= p_act:
            return 0
        self.act_draws += 1
        sel = 1 + int(pol_masked[0, 1:].argmax().item())

        # Keep card selection deterministic as authored, but do not let that
        # argmax permanently suppress an otherwise legal hero ability. This is
        # the same native-probability fallback used by CrRlSession.decide.
        if getattr(self, "planc_native_ability_draw", True) and sel < 5 and probs.numel() > 5:
            # Keep the original policy-slot index alongside each probability.
            # Filtering first and then returning ``5 + list_index`` would shift
            # ability slots whenever an earlier ability is masked or absent.
            ab_slots = [(k, float(probs[k])) for k in range(5, probs.numel())
                        if float(probs[k]) > 0.0]
            ab_probs = [probability for _slot, probability in ab_slots]
            total = sum(ab_probs)
            if total > 0.0 and random_draw() < total:
                r = random_draw() * total
                chosen_slot = ab_slots[-1][0]
                for (slot, probability) in ab_slots:
                    r -= probability
                    if r <= 0.0:
                        chosen_slot = slot
                        break
                self.native_ability_draws = getattr(self, "native_ability_draws", 0) + 1
                return chosen_slot
        return sel

    def _legal_cells(self, obs: Any, hand_slot: int, author_mask: np.ndarray) -> np.ndarray:
        """The game's own legal tiles for this card (from the reader), turned into the model's view.
        The author's table is one row off behind the King on side 1 (tile (8, 30) = inside Null's King
        Tower): with the best tile always taken, the guard refused the same tile every step."""
        try:
            m = obs.action_mask.placement_masks.get(str(int(hand_slot)))
            rows = m.get("row_major") if m is not None else None
        except Exception:
            rows = None
        if not rows or len(rows) != 32 or any(len(r) != 18 for r in rows):
            return author_mask
        world = np.asarray(rows, dtype=bool)
        view = world if self.owner == 0 else world[::-1]
        flat = view.reshape(-1)
        if not flat.any():
            return author_mask
        self.game_mask_used += 1
        return flat

    def _pick_cell(self, place: torch.Tensor) -> int:
        """The model's best legal tile for the chosen card."""
        return int(place.argmax(dim=-1).item())

