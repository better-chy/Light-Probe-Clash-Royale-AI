"""Kylmaro encode/commit API for the simulation session (see LICENSE.kylmaro).

The accepted 1.5.1 bridge has only decide(). Keep the upstream training
encoder here so that evaluating a simulator never patches the live process.
"""
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from cr_rl_adapter import ABILITY_COOLDOWN_TICKS, F_cr, M_cr, R_cr, T_cr, _norm_form, _xy


class Encoder:
    def encode(self, obs: Any, force_act: bool = False) -> SimpleNamespace:
        """The model's input for this frame, and what commit() needs afterwards. No network call; only the
        trackers that follow the game (opponent plays, forms, King state) move. decide() = encode + network + commit;
        the trainer calls the same encode and commit around its own batched network."""
        t0 = time.monotonic()
        tick = int(obs.tick)
        ec = self.cfg.env
        oc = self.cfg.obs
        p = self.owner
        self.opp_tracker.advance(tick)
        K = int(ec.get("max_abilities", 2))

        me = next(pl for pl in obs.players if int(pl.owner) == p)
        own_elixir = float(getattr(me, "elixir_exact", None) or getattr(me, "elixir", 0.0) or 0.0)
        eff_elixir = float(obs.action_mask.reasons.get("effective_elixir", own_elixir))

        # Issue #2: hero/champion abilities of our own units
        legal_src = {int(s) for s in (getattr(obs.action_mask, "ability_sources", ()) or ())}
        abil: list[tuple[int, Any, bool, float]] = []
        for ab in getattr(me, "ability_runtime_states", ()) or ():
            src = getattr(ab, "source_entity", None)
            if src is None or any(a[0] == int(src) for a in abil):
                continue
            cost = float(getattr(ab, "elixir_cost", 0) or 0)
            uses = self.ab_uses.get(int(src))
            cooling = uses is not None and tick - uses[1] < ABILITY_COOLDOWN_TICKS
            ok = int(src) in legal_src and cost <= eff_elixir + 1e-6 and not cooling
            abil.append((int(src), ab, ok, cost))
        abil = abil[:K]
        abilities_by_src = {a[0]: (a[2], a[3]) for a in abil}

        units, statuses = self._build_units(obs, abilities_by_src)
        max_units = int(oc.get("max_units", 128))
        gi, gf = R_cr.rasterize(units, p)
        ent_id, ent_num = R_cr.entities(units, p, max_units)
        ent_ext = self._entity_status(units, statuses, max_units)

        # Tower HP ratios [King, Left, Right]
        def _tw_ratios(side: int) -> np.ndarray:
            out = np.zeros(3, np.float32)
            for t in obs.towers:
                if int(t.owner) != side:
                    continue
                hp = max(0.0, float(getattr(t, "hitpoints", 0) or 0))
                mhp = max(1.0, float(getattr(t, "max_hitpoints", 1) or 1))
                r = min(1.0, hp / mhp)
                tx, _ = _xy(getattr(t, "position", None))
                if getattr(t, "tower_kind", "") == "king":
                    out[0] = r
                elif tx < 9000.0:
                    out[1] = r
                else:
                    out[2] = r
            return out

        scal = F_cr.scalars(
            tick, own_elixir, _tw_ratios(p), _tw_ratios(1 - p),
            self.opp_tracker.elixir, ec,
            king_fired=(self.king_fired[p], self.king_fired[1 - p]),                      # issue #7.4
        )

        # Hand & deck (issue #6: forms persist for the whole match)
        hand_names: list[str | None] = [None, None, None, None]
        playable = [bool(x) for x in (obs.action_mask.hand_slots or (False, False, False, False))[:4]]
        hand_rt = (getattr(me, "metadata", None) or {}).get("hand_runtime_by_slot") or {}
        for idx, slot in enumerate(list(getattr(me, "hand", ()) or ())[:4]):
            cid = slot if isinstance(slot, int) else getattr(slot, "card_id", None)
            nm = self._resolve_card_name(cid)
            hand_names[idx] = nm or None
            if nm:
                fc = (hand_rt.get(str(idx)) or {}).get("form_code", 0)
                fm = "evo" if fc == 1 else ("hero" if fc == 2 else _norm_form(getattr(slot, "form", None)))
                if not self.forms.get(nm):
                    self.forms[nm] = fm
                if T_cr.card_cost(nm) > eff_elixir or tick < int(ec.min_deploy_tick):
                    playable[idx] = False
        forms = self.forms

        # Issue #7.3: pending plays from the bridge tracker (hand slot + target cell + time left)
        pend_id = np.zeros(F_cr.MAX_PEND, np.int16)
        pend_num = np.zeros((F_cr.MAX_PEND, 3), np.float32)
        pending_slots: set[int] = set()
        for i, pa in enumerate(list(getattr(obs, "pending_actions", ()) or ())[:F_cr.MAX_PEND]):
            act = getattr(pa, "action", None)
            hs = getattr(act, "hand_slot", None)
            nm = self._resolve_card_name(getattr(act, "card_id", None))
            if not nm and hs is not None and 0 <= int(hs) < 4:
                nm = hand_names[int(hs)] or ""
            if hs is not None:
                pending_slots.add(int(hs))
            pend_id[i] = T_cr.card_id(nm) if nm else 0
            grid = getattr(act, "target_grid", None)
            if grid is not None:
                gx, gy = int(grid[0]), int(grid[1])
                cy_view = gy if p == 0 else (31 - gy)
                x, y = F_cr.cell_xy(cy_view * 18 + gx)
            else:
                x, y = 0.0, 0.0
            dt = max(0, int(getattr(pa, "expected_execution_tick", tick) or tick) - tick)
            pend_num[i] = [x, y, dt / 20.0]
        for s in pending_slots:
            if 0 <= s < 4:
                playable[s] = False

        nxt_name = self._resolve_card_name(getattr(me, "next_card", None) or getattr(obs, "next_card", None))
        hand_id, hand_form, hand_num = F_cr.hand_features(
            hand_names, nxt_name or None, forms, eff_elixir, own_elixir,
            tick, ec, float(oc.get("wait_norm_s", 10.0)), playable,
        )
        h_ext = F_cr.hand_ext(hand_names, nxt_name or None, forms, self.own_plays)

        deck_raw = list(getattr(me, "deck", ()) or getattr(obs, "deck", ()) or ())[:8]
        deck_names = [self._resolve_card_name(c) for c in deck_raw]
        while len(deck_names) < 8:
            deck_names.append("")
        deck_id, deck_form = F_cr.deck_features(deck_names, forms)

        opp_id, opp_form, opp_num = self.opp_tracker.features(
            tick, T_cr.card_id, F_cr.form_id, float(oc.get("since_norm_s", 30.0)),
        )
        o_ext = self.opp_tracker.ext_features(lambda c, f, n: F_cr.form_charge(c, f, n))

        ab_id = np.zeros(K, np.int16)
        ab_num = np.zeros((K, 2), np.float32)
        ab_ext = np.zeros((K, F_cr.AB_EXT), np.float32)
        ab_ext[:, 2] = 1.0
        ent_by_oid = {int(getattr(e, "entity_id", 0) or 0): e for e in obs.entities}
        for k, (src, ab, ok, cost) in enumerate(abil):
            src_e = ent_by_oid.get(src)
            card = self._resolve_card_name(getattr(src_e, "card_id", None)) if src_e is not None else ""
            if not card:
                card = T_cr.ability_card(str(getattr(ab, "ability_id", "") or ""), deck_names) or ""
            ab_id[k] = T_cr.card_id(card) if card else T_cr.UNK
            ab_num[k] = (1.0 if ok else 0.0, cost / 10.0)
            uses, last = self.ab_uses.get(src, (0, -1))
            ab_ext[k] = F_cr.ability_ext(bool(getattr(ab, "available", False)), uses, last, tick)

        last_id = np.array([T_cr.card_id(self.last_card)], np.int16)
        lx, ly = F_cr.cell_xy(self.last_cell)
        last_num = np.array([lx, ly], np.float32)

        tstate = M_cr.tower_state(units, p)
        card_mask = np.zeros(5 + K, bool)
        card_mask[0] = True
        for i in range(4):
            if playable[i] and hand_id[i] > 0:
                if self.loaded.place_flat[self.loaded.card_cls[hand_id[i]], p, tstate].any():
                    card_mask[1 + i] = True
        for k, a in enumerate(abil):
            card_mask[5 + k] = bool(a[2])

        if force_act and card_mask[1:].any():
            card_mask[0] = False

        obs_np = {
            "gi": gi[None],
            "gf": gf[None],
            "scal": scal[None],
            "hand_id": hand_id[None],
            "hand_form": hand_form[None],
            "hand_num": hand_num[None],
            "deck_id": deck_id[None],
            "deck_form": deck_form[None],
            "opp_id": opp_id[None],
            "opp_form": opp_form[None],
            "opp_num": opp_num[None],
            "ab_id": ab_id[None],
            "ab_num": ab_num[None],
            "pend_id": pend_id[None],
            "pend_num": pend_num[None],
            "last_id": last_id[None],
            "last_num": last_num[None],
            "card_mask": card_mask[None],
            "tstate": np.array([tstate], np.int64),
            "ent_id": ent_id[None],
            "ent_num": ent_num[None],
            "ab_ext": ab_ext[None],
            "hand_ext": h_ext[None],
            "opp_ext": o_ext[None],
            "ent_ext": ent_ext[None],
        }
        return SimpleNamespace(t0=t0, tick=tick, p=p, abil=abil, legal_src=legal_src, hand_names=hand_names,
                               hand_id=hand_id, tstate=tstate, card_mask=card_mask, obs_np=obs_np, obs=obs)

    def legal_cells(self, ctx: SimpleNamespace, sel: int) -> np.ndarray:
        """Legal tiles [576] (view cells) for card-head option sel (1-4) of this frame."""
        hid = int(ctx.hand_id[sel - 1])
        return self._legal_cells(ctx.obs, sel - 1, self.loaded.place_flat[self.loaded.card_cls[hid], ctx.p, ctx.tstate])

    def commit(self, ctx: SimpleNamespace, sel: int, cell: int) -> list:
        """Record the chosen move (own plays, last card and tile, ability uses) and turn it into the action list."""
        from native_runner.contracts import ActionKind, ActionV1, TargetKind

        p, tick, abil, hand_names = ctx.p, ctx.tick, ctx.abil, ctx.hand_names
        actions: list[ActionV1] = []
        if 1 <= sel <= 4:
            cx, cy_view = cell % 18, cell // 18
            row_world = cy_view if p == 0 else (31 - cy_view)
            cname = hand_names[sel - 1]
            if cname:
                self.own_plays[cname] = self.own_plays.get(cname, 0) + 1
                self.last_card = cname
                self.last_cell = cell
            actions.append(
                ActionV1(
                    owner=p,
                    kind=ActionKind.PLAY_CARD,
                    hand_slot=sel - 1,
                    target_kind=TargetKind.GRID,
                    target_grid=(int(cx), int(row_world)),
                )
            )
        elif sel >= 5 and (sel - 5) < len(abil):
            src = abil[sel - 5][0]
            u = self.ab_uses.setdefault(src, [0, -1])
            u[0] += 1
            u[1] = tick
            actions.append(ActionV1(owner=p, kind=ActionKind.ACTIVATE_ABILITY, source_entity=int(src),
                                    metadata={"ability_slot": int(sel - 5) + 1}))
        else:
            actions.append(ActionV1(owner=p, kind=ActionKind.WAIT))
        return actions
