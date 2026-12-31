"""Schema-4 isolated simulator and the public observation boundary."""

import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mm_model import DATA, read

FURNACE = {
    "cards": [
        "FirespiritHut",
        "BattleRam",
        "ElectroWizard",
        "GiantSkeleton",
        "Assassin",
        "RageBarbarian",
        "Heal",
        "Arrows",
    ],
    "forms": {"FirespiritHut": "evo", "BattleRam": "evo", "ElectroWizard": "hero"},
}

MINER_BALLOON_29 = {
    "cards": [
        "Balloon",
        "BarbLog",
        "BombTower",
        "Snowball",
        "IceGolemite",
        "Miner",
        "Musketeer",
        "Skeletons",
    ],
    "forms": {"Balloon": "hero", "Musketeer": "evo", "Skeletons": "evo"},
    "tower": "King_PrincessTowers",
}


def resolve_deck(cfg):
    """Resolve and validate the trained deck without changing the FURNACE default."""
    deck = cfg.get("deck")
    if deck is None:
        return FURNACE
    if not isinstance(deck, dict) or not isinstance(deck.get("cards"), list):
        raise ValueError("deck must contain a cards list")
    cards = list(deck["cards"])
    if len(cards) != 8 or len(set(cards)) != 8 or not all(isinstance(c, str) and c for c in cards):
        raise ValueError("deck must contain eight distinct card names")
    forms = deck.get("forms", {})
    if not isinstance(forms, dict) or not set(forms).issubset(cards):
        raise ValueError("deck forms must refer to cards in the deck")
    if not all(v in ("evo", "hero") for v in forms.values()):
        raise ValueError("deck forms must be evo or hero")
    return {
        "cards": cards,
        "forms": dict(forms),
        "tower": deck.get("tower", "King_PrincessTowers"),
    }


def flags(schema, d):
    return [
        {"evo": schema.slot_evolution, "hero": schema.slot_hero}.get(
            d["forms"].get(c), 0
        )
        for c in d["cards"]
    ]


def mask_queue(obs, header, known):
    for col in (*header["hand_card"], header["next_card"][0]):
        if obs[col] >= 0:
            known.add(int(obs[col]))
    for col in header["queue"][1:]:
        if int(obs[col]) not in known:
            obs[col] = -1


class League:
    def __init__(self, cfg):
        c = cfg["league"]
        if not (c["deck_rotation"] and c["equal_decks"]) or c["deck_pfsp"] != 0:
            raise ValueError(c)
        self.mirror, self.losses = c["mirror_mix"], c["losses_mix"]
        if min(self.mirror, self.losses) < 0 or self.mirror + self.losses > 1:
            raise ValueError(c)
        self.deck = resolve_deck(cfg)
        self.pool = [
            d
            for d in read(DATA / "deck_pool_stage2_v2.json")["decks"]
            if d["src"] == "base"
        ]
        # Preserve all 42 source matches, including repeated decks, only when
        # the league actually samples the pain layer.
        if self.losses:
            pain_file = c.get("pain_file") or (DATA / "exam_my_losses_v2.json")
            self.pain = [
                g["deck" + str(1 - g["model_side"])]
                for g in read(Path(pain_file))["games"][::2]
            ]
        else:
            self.pain = []
        self.order = []
        self.number = 0

    def draw(self):
        x = random.random()
        if x < self.mirror:
            src, deck = "mirror", self.deck
        elif x < self.mirror + self.losses:
            src, deck = "losses", random.choice(self.pain)
        else:
            if not self.order:
                self.order = list(range(len(self.pool)))
                random.shuffle(self.order)
            src, deck = "base", self.pool[self.order.pop()]
        self.number += 1
        controller = "self" if src == "mirror" and random.random() < 0.5 else "orig"
        return {
            "seed": random.randrange(1, 2**31),
            "seat": self.number % 2,
            "deck": deck,
            "source": src,
            "controller": controller,
            "diverse": random.random() < 0.5,
        }


class Arena:
    """One multi-slot VectorBattle, with wave resets and contiguous batched views."""

    def __init__(self, cfg, count):
        from crforge_env import LadderConfig, VectorBattle

        root = Path(cfg["crforge_dir"])
        self.tables = root / "tables" / cfg["tables_version"]
        self.count = int(count)
        self.deck = resolve_deck(cfg)
        args = {k: cfg[k] for k in ("level", "tower_level", "mask_version", "decision_ticks")}
        if tuple(args.values()) != (16, 16, 2, 5):
            raise ValueError(args)
        threads = int(cfg.get("env_threads", min(8, max(1, (os.cpu_count() or 2) // 2))))
        self.vector = VectorBattle(
            self.count, threads, install=root / "env/build/install/env",
            tables=self.tables, config=LadderConfig(arena="Arena_L", **args),
        )
        # VectorEnv cannot advance another slot while a slot is done when
        # autoreset is disabled.  Autoreset keeps the native batch stepping
        # legal.  Arena consumes the one-step ``info["reset"]`` record and
        # discards the replacement episode until the next synchronized wave.
        self.vector.set_autoreset(True)
        v = self.vector
        self.vectors = [SimpleNamespace(schema=v.schema, vocabulary=v.vocabulary, buff_names=v.buff_names) for _ in range(self.count)]
        self.schema, self.metadata, self.card_id = v.schema, v.metadata, v.card_id
        if (v.schema.version != 4 or self.metadata["mask_version"] != 2
                or self.metadata["vocabulary"]["data_version"] != cfg["tables_version"]):
            raise ValueError("Expected isolated Schema 4 / mask 2")
        self.observations, self.masks = v.observations, v.masks
        self.known = [set() for _ in range(self.count * 2)]
        self.specs, self.casts = {}, {}

    def reset_wave(self, specs):
        from crforge_env import SideSetup

        if len(specs) != self.count:
            raise ValueError(f"reset_wave needs {self.count} specs, got {len(specs)}")
        decks0, decks1, slots0, slots1, setups0, setups1, seeds = [], [], [], [], [], [], []
        players = []
        for spec in specs:
            q = int(spec["seat"])
            ds = [spec.get("candidate", self.deck), spec["deck"]]
            if q:
                ds.reverse()
            fs = [flags(self.schema, d) for d in ds]
            seeds.append(spec["seed"])
            decks0.append(ds[0]["cards"])
            decks1.append(ds[1]["cards"])
            slots0.append(fs[0])
            slots1.append(fs[1])
            setups0.append(SideSetup(towers=ds[0].get("tower", "King_PrincessTowers")))
            setups1.append(SideSetup(towers=ds[1].get("tower", "King_PrincessTowers")))
            players.append([
                SimpleNamespace(deck=d["cards"], slots=f, card_level=16,
                                 rng=np.random.default_rng([spec.get("draw_seed", 77), spec["seed"], a]))
                for a, (d, f) in enumerate(zip(ds, fs))
            ])
        self.vector.reset(seeds, decks0, decks1, slots0, slots1, setups0, setups1)
        self.specs = {i: spec for i, spec in enumerate(specs)}
        self.casts = {i: set() for i in range(self.count)}
        for i in range(self.count):
            self.known[2 * i].clear()
            self.known[2 * i + 1].clear()
        return players

    def reset(self, i, spec):
        if self.count != 1 or int(i) != 0:
            raise RuntimeError("multi-slot Arena requires reset_wave")
        return self.reset_wave([spec])[0]

    def observe(self, indices):
        for i in indices:
            for q in (0, 1):
                mask_queue(self.observations[i, q], self.schema.header, self.known[2 * i + q])

    def step_batch(self, actions, counters, indices):
        active = [int(i) for i in indices]
        matrix = np.zeros((self.count, 2), dtype=np.int32)
        for i in active:
            for q, a in enumerate(actions[i]):
                if a < 0 or a >= self.masks.shape[-1] or not self.masks[i, q, a]:
                    counters["refused"] += 1
                    raise RuntimeError(f"off-mask action {i=} {q=} {a=}")
                matrix[i, q] = a
        self.vector.step(matrix)
        return {i: self._step_result(i, counters) for i in active}

    def _step_result(self, i, counters):
        v, info = self.vector, self.vector.info(i)
        counters["illegal"] += info["illegal_0"] + info["illegal_1"]
        if info["illegal_0"] or info["illegal_1"]:
            raise RuntimeError(str(info))
        q = self.specs[i]["seat"]
        obs = v.observations[i, q]
        s, h, e = self.schema, self.schema.header, self.schema.entity
        n = int(obs[h["entity_count"][0]])
        rows = obs[s.header_ints : s.header_ints + n * s.entity_ints].reshape(n, s.entity_ints)
        for row in rows[(rows[:, e["ability_ticks"]] >= 0) & (rows[:, e["ability_ticks"]] <= 5)
                        & (rows[:, e["side"]] == 0) & (rows[:, e["kind"]] == s.kinds["character"] )]:
            self.casts[i].add((int(row[e["id"]]), int(obs[h["tick"][0]]) - int(row[e["ability_ticks"]])))
        counters["refused"] += int(np.count_nonzero(v.observations[i, :, h["last_refusal"][0]]))
        for name in ("last_ability_run_refusal", "last_run_refusal"):
            code = int(obs[h[name][0]])
            counters[name] += int(code != 0)
            if code:
                counters[f"{name}_code_{code}"] += 1
        ended = bool(info.get("reset"))
        if not ended and not v.dones[i]:
            return None
        if v.fault(i) or info["not_modelled"]:
            counters["faults"] += 1
            return "fault"
        if info["truncated"]:
            counters["truncated"] += 1
            return 0
        w = info["winner"]
        if w == self.schema.winner_draw:
            return 0
        if w not in (0, 1):
            raise RuntimeError(str(info))
        return 1 if w == q else -1

    def step(self, i, actions, counters):
        matrix = np.zeros((self.count, 2), dtype=np.int32)
        matrix[int(i)] = actions
        return self.step_batch(matrix, counters, [int(i)])[int(i)]

    def close(self):
        self.vector.close()


def guarded_masks(bot, obs, masks, slots):
    m = masks.copy()
    tiles = m[:, 1 : bot.target_schema.first_ability].reshape(len(m), 4, 576)
    tiles[
        (obs[:, bot.hand_card_cols] == bot.mirror_id)
        & (obs[:, bot.pending_count_col, None] > 0)
    ] = 0
    for k, (tc, uc) in enumerate(zip(bot.ab_cmd_ticks_cols, bot.ab_unit_cols)):
        act = bot.target_schema.first_ability + k
        m[obs[:, tc] > 0, act] = 0
        for j, slot in enumerate(slots):
            last = bot.last_ab_submit.get((slot, k))
            if last is not None:
                age = int(obs[j, bot.tick_col]) - last[0]
                unit = int(obs[j, uc])
                if 0 <= age <= 20 and unit == last[1] and unit > 0:
                    m[j, act] = 0
                elif age > 20 or unit != last[1]:
                    bot.last_ab_submit.pop((slot, k), None)
    return m


def encode(bot, arena, slots, frame):
    from bot import _expand_obs

    raw = arena.observations.reshape(-1, arena.schema.seat_ints)[slots]
    masks = guarded_masks(
        bot, raw, arena.masks.reshape(-1, arena.masks.shape[-1])[slots], slots
    )
    l = bot.obs_layout
    expanded = _expand_obs(
        raw,
        l.header_ints,
        l.max_entities,
        l.src_entity_ints,
        bot.e_kind_col,
        bot.char_kind,
    )
    bot._fill_public_enemy_ability(raw, expanded, slots)
    # Upstream uses frame only for differences to record_action. The same monotone
    # batch clock works for staggered starts. History uses its own per-seat clock.
    enc = bot.enc.encode_step(slots, expanded, masks, frame, pad_to=16)
    return enc, masks, raw


def commit(bot, enc, raw, frame, i, slot, c, tile):
    if c < 0:
        return 0
    if c < 4:
        action = 1 + 576 * c + tile
    else:
        k = int(enc["model_to_native_ab"][i, c - 4])
        if k < 0:
            raise ValueError("unmapped ability")
        bot.last_ab_submit[slot, k] = (
            int(raw[i, bot.tick_col]),
            int(raw[i, bot.ab_unit_cols[k]]),
        )
        action = bot.target_schema.first_ability + k
    bot.enc.record_action(slot, c, tile, frame, enc["headers"][i]["hand"])
    return action
