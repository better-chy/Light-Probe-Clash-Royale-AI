import os
import copy
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import torch

from mm_learner import factorized
from mm_model import (
    MastermindCritic,
    TrainingPolicy,
    export_actor_checkpoint,
    fingerprint,
    load_actor,
    setup,
)
from mm_seq import compact, pack, pack_chunks, seq_forward, seq_forward_batch, snapshot
from mm_env import Arena, FURNACE, MINER_BALLOON_29, League, resolve_deck

CFG = setup(
    os.getenv("MM_CONFIG")
    or Path(__file__).parent / "configs/config_mm_furnace_4090.json"
)
TEMP = Path(CFG["runs_dir"]) / "mm_furnace_profile" / "tmp"
TEMP.mkdir(exist_ok=True, parents=True)
from bot import MastermindBot
from mastermind.history import StreamingHistory


class TestPPO(unittest.TestCase):
    def test_checkpoint_drop_in_compatibility(self):
        model = load_actor(CFG["orig"])
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            p = Path(temp) / "actor.pt"
            export_actor_checkpoint(model, p)
            payload = torch.load(p, weights_only=True, map_location="cpu")
            self.assertEqual(payload["format"], "mastermind-actor-v1")
            self.assertEqual(
                set(payload),
                {"format", "architecture", "feature_revision", "config", "state_dict"},
            )
            self.assertEqual(
                fingerprint(MastermindBot(checkpoint=p, device="cpu").policy),
                fingerprint(model),
            )

    def test_restore_and_control(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from mm_model import save, write
        from mm_train import apply_control, restore

        a = torch.nn.Linear(2, 1)
        l = SimpleNamespace(
            actor=a,
            ema=torch.nn.Linear(2, 1),
            critic=torch.nn.Linear(2, 1),
            opt=torch.optim.Adam(a.parameters()),
            lr_scale=1.0,
            steps=222,
            update=13,
            cfg={"keep_states": 3},
        )
        old = fingerprint(a)
        with tempfile.TemporaryDirectory(dir=TEMP) as td:
            root = Path(td)
            save(
                root / "checkpoints/best.pt",
                {
                    k: getattr(l, k).state_dict()
                    for k in ("actor", "ema", "critic", "opt")
                },
            )
            (root / "gate").mkdir()
            write(root / "gate/best.json", {"candidate": old})
            write(root / "control.json", {"action": "rollback", "baseline": old})
            with torch.no_grad():
                a.weight.add_(1.0)
            recent = [0.0, 0.0]
            league = SimpleNamespace(order=[2, 1], number=15)
            with (
                patch("mm_train.export_actor_checkpoint"),
                patch("torch.cuda.get_rng_state", return_value=torch.zeros(1)),
            ):
                apply_control(root, l, league, recent)
                apply_control(root, l, league, recent)
            self.assertEqual(l.lr_scale, 0.5)
            l.lr_scale = 1.0
            league.order.clear()
            with patch("torch.cuda.set_rng_state"):
                restore(
                    l,
                    league,
                    recent,
                    root / "checkpoints/train_state_u0013_rollback.pt",
                )
            self.assertEqual(league.order, [2, 1])
            self.assertEqual(
                (l.lr_scale, l.steps, l.update, recent), (0.5, 222, 13, [])
            )
            self.assertEqual(fingerprint(a), old)

    def test_monitor_survives_transient_nvidia_smi_255(self):
        import subprocess
        from unittest.mock import patch

        from mm_train import Monitor

        calls = ["3500, 44.19\n", subprocess.CalledProcessError(255, ["nvidia-smi"]), "4100.4, 62.6\n"]

        def fake_smi(*_a, **_kw):
            item = calls.pop(0) if calls else "4100, 63\n"
            if isinstance(item, Exception):
                raise item
            return item

        with tempfile.TemporaryDirectory(dir=TEMP) as td:
            root = Path(td)
            with patch("mm_train.subprocess.check_output", side_effect=fake_smi):
                mon = Monitor(root, interval=60.0)
                try:
                    self.assertEqual((mon.peak, mon.temp, mon.failures), (3500, 44, 0))
                    # Mid-run exit 255 must NOT raise when strict=False
                    mon.sample(strict=False)
                    self.assertEqual(mon.failures, 1)
                    self.assertIn("255", mon.last_error)
                    # Next sample recovers cleanly (including float driver telemetry)
                    mon.sample(strict=False)
                    self.assertEqual((mon.peak, mon.temp, mon.failures), (4100, 63, 1))
                finally:
                    mon.close()
            # Strict mode (startup / profile-only) still raises
            with patch(
                "mm_train.subprocess.check_output",
                side_effect=subprocess.CalledProcessError(255, ["nvidia-smi"]),
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    Monitor(root, interval=60.0)

    def test_live_queue_mask(self):
        from mm_env import mask_queue

        header = {"hand_card": [0, 1, 2, 3], "next_card": [4], "queue": [4, 5, 6, 7]}
        known = set()

        def step(cards):
            obs = np.array(cards)
            mask_queue(obs, header, known)
            return obs[4:].tolist()

        self.assertEqual(step(range(8)), [4, -1, -1, -1])
        self.assertEqual(step([0, 1, 2, 4, 5, 6, 7, 3]), [5, -1, -1, 3])
        self.assertEqual(step([0, 1, 7, 4, 6, 5, 2, 3]), [6, 5, 2, 3])
        known.clear()
        self.assertEqual(step(range(8)), [4, -1, -1, -1])

    def test_guards(self):
        from types import SimpleNamespace

        from mm_env import guarded_masks

        bot = SimpleNamespace(
            target_schema=SimpleNamespace(first_ability=2305),
            hand_card_cols=[0, 1, 2, 3],
            pending_count_col=4,
            mirror_id=7,
            tick_col=5,
            ab_cmd_ticks_cols=[6, 7],
            ab_unit_cols=[8, 9],
            last_ab_submit={(0, 0): (10, 88)},
        )
        mask = np.ones((1, 2307), np.uint8)
        obs = np.array([[7, 2, 3, 4, 1, 30, 0, 2, 88, 89]])
        guarded = guarded_masks(bot, obs, mask, [0])
        self.assertFalse(guarded[0, 1:577].any())
        self.assertTrue(guarded[0, 577:2305].all())
        self.assertFalse(guarded[0, -2:].any())
        obs[0, 5] = 31
        obs[0, 4] = obs[0, 7] = 0
        self.assertTrue(guarded_masks(bot, obs, mask, [0]).all())

    def test_league(self):
        cfg = copy.deepcopy(CFG)
        cfg["league"].update(mirror_mix=0, losses_mix=0)
        l = League(cfg)
        self.assertEqual(l.pain, [])
        games = [l.draw() for _ in l.pool]
        self.assertEqual(len({id(g["deck"]) for g in games}), len(l.pool))
        self.assertEqual({g["controller"] for g in games}, {"orig"})

    def test_miner_balloon_deck_and_league(self):
        cfg = copy.deepcopy(CFG)
        cfg["deck"] = copy.deepcopy(MINER_BALLOON_29)
        cfg["league"].update(mirror_mix=1.0, losses_mix=0.0)
        self.assertEqual(resolve_deck(cfg), MINER_BALLOON_29)
        l = League(cfg)
        self.assertEqual(l.pain, [])
        self.assertEqual(l.draw()["deck"], MINER_BALLOON_29)
        self.assertEqual(l.draw()["source"], "mirror")

    def test_miner_balloon_fixtures_and_cross_deck_guard(self):
        from mm_exam import compare, fixtures

        self.assertEqual(len(fixtures("quick")), 260)
        self.assertEqual(len(fixtures("full")), 1184)
        quick = fixtures("quick", deck=MINER_BALLOON_29)
        full = fixtures("full", deck=MINER_BALLOON_29)
        self.assertEqual(len(quick), 260)
        self.assertEqual(len(full), 1100)
        self.assertEqual({g["source"] for g in quick}, {"general", "mirror"})
        self.assertEqual(sum(g["source"] == "general" for g in quick), 200)
        self.assertEqual(sum(g["source"] == "mirror" for g in quick), 60)
        self.assertTrue(all(g["candidate"] == MINER_BALLOON_29 for g in quick))
        self.assertTrue(
            all(g["deck"] == MINER_BALLOON_29 for g in quick if g["source"] == "mirror")
        )

        def report(deck, value=1):
            fs = fixtures("quick", deck=deck)
            return {
                "mode": "quick",
                "candidate": str(value),
                "examiner": "frozen",
                "seed": 77,
                "live_queue": True,
                "deck": deck,
                "include_furnace_losses": deck == FURNACE,
                "include_mm_losses": False,
                "errors": {"faults": 0, "illegal": 0, "refused": 0},
                "games": [dict(g, result=value) for g in fs],
            }

        with self.assertRaises(ValueError):
            compare(report(FURNACE), report(MINER_BALLOON_29))

    def test_miner_balloon_config_and_model_prefix(self):
        from mm_model import read, write
        from mm_train import save_update

        path = Path(__file__).parent / "configs/config_mm_miner_balloon_24h.json"
        raw = read(path)
        for key in ("runs_dir", "mastermind_dir", "crforge_dir"):
            raw[key] = CFG[key]
        with tempfile.TemporaryDirectory(dir=TEMP) as td:
            root = Path(td)
            cfg_path = root / "miner_balloon.json"
            write(cfg_path, raw)
            cfg = setup(cfg_path)
            self.assertEqual(resolve_deck(cfg), MINER_BALLOON_29)
            self.assertEqual(cfg["model_prefix"], "mm_miner_balloon")
            self.assertEqual(cfg["league"]["losses_mix"], 0.0)
            actor = torch.nn.Linear(2, 1)
            ema = torch.nn.Linear(2, 1)
            critic = torch.nn.Linear(2, 1)
            learner = types.SimpleNamespace(
                actor=actor,
                ema=ema,
                critic=critic,
                opt=torch.optim.Adam(actor.parameters()),
                cfg=cfg,
                update=4,
                steps=0,
                lr_scale=1.0,
            )
            with mock.patch("mm_train.export_actor_checkpoint") as export, mock.patch(
                "mm_train.torch.cuda.get_rng_state", return_value=torch.zeros(1)
            ):
                save_update(root, learner, types.SimpleNamespace(number=0, order=[]), [], False)
            exported = [str(call.args[1]) for call in export.call_args_list]
            self.assertTrue(any("mm_miner_balloon_u0004.pt" in p for p in exported))
            self.assertTrue(any("ema_u0004.pt" in p for p in exported))

    def test_paired_gate(self):
        from mm_exam import fixtures
        from mm_gate import assess

        self.assertEqual(len(fixtures("full")), 1184)

        def report(y):
            return {
                "mode": "quick",
                "candidate": str(y),
                "examiner": "frozen",
                "seed": 77,
                "live_queue": True,
                "errors": {"faults": 0, "illegal": 0, "refused": 0},
                "games": [dict(g, result=y) for g in fixtures("quick")],
            }

        a, b = report(1), report(-1)
        self.assertEqual(assess(a, b)["action"], "rollback")
        self.assertEqual(assess(b, a)["action"], "promote")
        self.assertEqual(assess(a, a)["action"], "keep")
        b["games"][1]["seed"] += 1
        with self.assertRaises(ValueError):
            assess(a, b)

    def test_factorized_logp_and_kl(self):
        torch.manual_seed(8)
        out = {
            k: torch.randn(*s, requires_grad=True)
            for k, s in [
                ("gate_logits", (4, 2)),
                ("cand_logits", (4, 6)),
                ("tile_logits", (1, 576)),
            ]
        }
        legal = torch.tensor(
            [[1] * 6, [1, 0, 0, 1, 0, 0], [1] * 5 + [0], [0] * 6], dtype=torch.bool
        )
        tiles = torch.arange(576)[None] < 12
        args = (legal, torch.tensor([-1, 3, 4, -1]), torch.tensor([8]), tiles)
        ref = {
            "gate_logits": out["gate_logits"].detach(),
            "cand_logits": out["cand_logits"].detach(),
            "tile_logp": out["tile_logits"].detach(),
        }
        lp, p = factorized(out, *args, ref)
        g = out["gate_logits"].log_softmax(1)
        c = out["cand_logits"].masked_fill(~legal, -torch.inf).log_softmax(1)
        expected = torch.stack(
            [
                g[0, 0],
                g[1, 1] + c[1, 3] + out["tile_logits"][0, :12].log_softmax(0)[8],
                g[2, 1] + c[2, 4],
                g.new_zeros(()),
            ]
        )
        torch.testing.assert_close(lp, expected)
        self.assertTrue((p["kl_ref"] == 0).all())
        _, p = factorized(out, *args, {k: torch.randn_like(x) for k, x in ref.items()})
        self.assertTrue((p["kl_ref"] >= 0).all())
        (lp + p["kl_ref"]).sum().backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in out.values()))
        self.assertEqual(out["gate_logits"].grad[-1].abs().sum(), 0)
        self.assertEqual(out["tile_logits"].grad[~tiles].abs().sum(), 0)

    @torch.no_grad()
    def test_seq_forward_parity_fp32_and_bf16(self):
        dev = torch.device(os.getenv("MM_DEVICE", "cpu"))
        # FP32 comparison must include the convolutions in HybridTileHead.
        self.addCleanup(
            setattr, torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32
        )
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(91)
        actor = TrainingPolicy(load_actor(CFG["orig"], dev))
        critic = MastermindCritic().to(dev)
        dtypes = (
            [torch.float32, torch.bfloat16] if dev.type == "cuda" else [torch.float32]
        )
        for dt in dtypes:
            rng = np.random.default_rng(4)
            h = StreamingHistory(actor, 1, dev, dtype=dt)
            frames, refs, starts = [], [], {}
            # Episode 1 crosses both rings. Reset with a non-empty prefix and re-use seat.
            for j in range(181):
                if j == 160:
                    h.reset_seats([0])
                t = int(h.step_cpu[0])
                if t % 32 == 0:
                    starts[j] = snapshot(h, 0)
                width = int(rng.integers(30, 53))
                n = (width + 15) // 16 * 16
                role = np.zeros((1, n), np.uint8)
                role[0, :29] = [1] + [2] * 13 + [3] * 8 + [4] + [5] * 6
                role[0, 29:width] = 6
                nums = rng.random((1, n, 53), dtype=np.float32)
                nums[:, 23:29, 8] = 0
                enc = {
                    "role": role,
                    "identity": rng.integers(2, 90, (1, n), dtype=np.int16),
                    "buff_ids": np.zeros((1, n, 3), np.int16),
                    "nums": nums,
                    "prev": np.zeros((1, 16), np.float32),
                    "ability_card": np.array([[3, 0]], np.int16),
                    "ability_unit_slot": np.array([[29, -1]], np.int16),
                    "legal_cand": np.array([[1, 1, 1, 1, 1, 0]], bool),
                }
                frames.append(compact(enc, 0))
                out = h.step(enc, np.array([0]))
                row = {k: out[k] for k in ("d", "gate_logits", "cand_logits")}
                row["value"] = critic(out["d"])
                if j % 5 == 0:
                    row["tile_logits"] = h.tile_logits(
                        out["d"],
                        out["cands"][:, 0],
                        *(
                            out[k]
                            for k in (
                                "board",
                                "h_short",
                                "sp_xy",
                                "sp_radius",
                                "key_mask",
                            )
                        ),
                    )
                refs.append(row)
            for size in (32, 64):
                errors = {}
                for a, b in [(0, 160), (160, 181)]:
                    for i in range(a, b, size):
                        end = min(i + size, b)
                        obs, width = pack(frames[i:end], dev)
                        cand = torch.tensor(
                            [
                                0 if t % 5 == 0 else 4 if t % 3 == 0 else -1
                                for t in range(i, end)
                            ],
                            device=dev,
                        )
                        got = seq_forward(
                            actor, critic, obs, width, starts[i], cand, dt
                        )
                        ref = {
                            k: torch.cat([r[k] for r in refs[i:end] if k in r])
                            for k in got
                        }
                        tile = torch.zeros(
                            len(ref["tile_logits"]), device=dev, dtype=torch.long
                        )
                        for out in (got, ref):
                            out["logp"] = factorized(
                                out,
                                obs["legal_cand"],
                                cand,
                                tile,
                                torch.ones_like(ref["tile_logits"], dtype=torch.bool),
                            )[0]
                        for k in got:
                            errors.setdefault(k, []).append(
                                (got[k].float() - ref[k].float()).abs().flatten()
                            )
                reduce = torch.max if dt == torch.float32 else torch.mean
                err = {k: reduce(torch.cat(v)).item() for k, v in errors.items()}
                print(dev, dt, size, err, flush=True)
                for k, v in err.items():
                    self.assertLess(v, 1e-4 if dt == torch.float32 else 0.005, k)

    def test_batched_chunks_exact_parity(self):
        """Four different prefix lengths and chunk lengths match single-chunk replay."""
        dev = torch.device("cpu")
        torch.manual_seed(123)
        actor = TrainingPolicy(load_actor(CFG["orig"], dev))
        critic = MastermindCritic().to(dev)
        rng = np.random.default_rng(12)
        chunks, prefixes, cands = [], [], []
        for seat, length in enumerate((3, 5, 7, 9)):
            h = StreamingHistory(actor, 1, dev, dtype=torch.float32)
            for _ in range(seat + 1):
                n = 32
                warm = {
                    "role": np.zeros((1, n), np.uint8),
                    "identity": rng.integers(2, 90, (1, n), np.int16),
                    "buff_ids": np.zeros((1, n, 3), np.int16),
                    "nums": rng.random((1, n, 53), dtype=np.float32),
                    "prev": np.zeros((1, 16), np.float32),
                    "ability_card": np.array([[3, 0]], np.int16),
                    "ability_unit_slot": np.array([[29, -1]], np.int16),
                    "legal_cand": np.array([[1, 1, 1, 1, 1, 0]], bool),
                }
                warm["role"][0, :29] = [1] + [2] * 13 + [3] * 8 + [4] + [5] * 6
                h.step(warm, np.array([0]))
            prefixes.append(snapshot(h, 0))
            rows = []
            choices = []
            for _ in range(length):
                n = 32
                enc = {
                    "role": np.zeros((1, n), np.uint8),
                    "identity": rng.integers(2, 90, (1, n), np.int16),
                    "buff_ids": np.zeros((1, n, 3), np.int16),
                    "nums": rng.random((1, n, 53), dtype=np.float32),
                    "prev": np.zeros((1, 16), np.float32),
                    "ability_card": np.array([[3, 0]], np.int16),
                    "ability_unit_slot": np.array([[29, -1]], np.int16),
                    "legal_cand": np.array([[1, 1, 1, 1, 1, 0]], bool),
                }
                enc["role"][0, :29] = [1] + [2] * 13 + [3] * 8 + [4] + [5] * 6
                rows.append(compact(enc, 0))
                choices.append(0)
                h.step(enc, np.array([0]))
            chunks.append(rows)
            cands.append(choices)
        obs, widths, valid = pack_chunks(chunks, dev)
        cand = torch.full(valid.shape, -1, dtype=torch.long)
        for b, values in enumerate(cands):
            cand[b, : len(values)] = torch.tensor(values)
        batched = seq_forward_batch(
            actor, critic, obs, widths, prefixes, cand, torch.float32, valid=valid
        )
        batched["d"].sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None))
        flat_valid = valid.reshape(-1)
        for key in ("d", "gate_logits", "cand_logits", "value"):
            got = batched[key].reshape(-1, *batched[key].shape[2:])[flat_valid]
            expected = []
            for ch, prefix, values in zip(chunks, prefixes, cands):
                one_obs, one_width = pack(ch, dev)
                one = seq_forward(
                    actor, critic, one_obs, one_width, prefix,
                    torch.tensor(values), torch.float32
                )
                expected.append(one[key])
            torch.testing.assert_close(got, torch.cat(expected), rtol=0, atol=1e-5)
        play_all = flat_valid.new_zeros(flat_valid.shape, dtype=torch.bool)
        play_all[flat_valid] = True
        got_tiles = batched["tile_logits"][flat_valid[play_all]]
        expected_tiles = []
        for ch, prefix, values in zip(chunks, prefixes, cands):
            one_obs, one_width = pack(ch, dev)
            one = seq_forward(
                actor, critic, one_obs, one_width, prefix,
                torch.tensor(values), torch.float32
            )
            expected_tiles.append(one["tile_logits"])
        torch.testing.assert_close(got_tiles, torch.cat(expected_tiles), rtol=0, atol=1e-5)

    def test_arena_multislot_wave_and_fault_isolation(self):
        class Schema:
            version = 4
            slot_evolution = 1
            slot_hero = 2
            seat_ints = 8
            header = {}
            entity = {}
            kinds = {"character": 1}
            winner_draw = 2
            header_ints = 1
            entity_ints = 1

        class FakeVector:
            def __init__(self, count, threads, **kwargs):
                self.count, self.threads = count, threads
                self.schema = Schema()
                self.metadata = {"mask_version": 2, "vocabulary": {"data_version": "test"}}
                self.card_id = lambda _: 99
                self.vocabulary, self.buff_names = ["x"], ["b"]
                self.observations = np.zeros((count, 2, 8), np.int32)
                self.masks = np.ones((count, 2, 3), np.uint8)
                self.actions = np.zeros((count, 2), np.int32)
                self.dones = np.zeros(count, np.uint8)
                self.infos = np.zeros((count, 1), np.int32)
                self.reset_calls, self.step_calls = [], 0

            def set_autoreset(self, value):
                self.autoreset = value

            def reset(self, *args):
                self.reset_calls.append(args)

            def step(self, actions):
                self.step_calls += 1
                np.copyto(self.actions, actions)

            def close(self):
                pass

        fake_mod = types.SimpleNamespace(
            LadderConfig=lambda **kw: kw,
            SideSetup=lambda **kw: types.SimpleNamespace(**kw),
            VectorBattle=FakeVector,
        )
        cfg = {
            "crforge_dir": "/tmp/crforge",
            "tables_version": "test",
            "level": 16,
            "tower_level": 16,
            "mask_version": 2,
            "decision_ticks": 5,
            "env_threads": 3,
        }
        with mock.patch.dict(sys.modules, {"crforge_env": fake_mod}):
            arena = Arena(cfg, 3)
            specs = [
                {"seed": i + 1, "seat": i % 2, "deck": FURNACE}
                for i in range(3)
            ]
            players = arena.reset_wave(specs)
            self.assertEqual(arena.vector.count, 3)
            self.assertEqual(arena.vector.threads, 3)
            self.assertEqual(len(arena.vector.reset_calls), 1)
            self.assertEqual(len(players), 3)
            arena._step_result = lambda i, counters: "fault" if i == 1 else None
            outcomes = arena.step_batch(np.zeros((3, 2), np.int32), {}, [0, 1, 2])
            self.assertEqual(outcomes, {0: None, 1: "fault", 2: None})
            self.assertEqual(arena.vector.step_calls, 1)
            arena.close()


if __name__ == "__main__":
    unittest.main()
