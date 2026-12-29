"""Offline regression tests. Run from training_stage2 in the WSL venv."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from runtime import CONFIG, HERE, settings
from harvest_losses import DATA, decode_parameter, exam_games, freeze, pool

sys.path.insert(0, str(HERE.parent / "Light_probev1/agent"))
from league import League, capped_share, draw_episode
from rollout import live_rule_card, reference_rows
from learner import ability_floor_loss, conditional_card_kl


class Stage2Tests(unittest.TestCase):
    def test_parameter(self):
        packed = (4 << 28) | (3 << 22)
        for low, role in [(0, None), (0x80000, "evo"), (0x80001, "evo"), (0x100002, "hero")]:
            self.assertEqual(decode_parameter(packed | low, 2, 4), role)
        for value in (packed | 1, packed | 0x180002, packed | 0x100001, None, -1):
            with self.assertRaises(ValueError):
                decode_parameter(value, 2, 4)
        with self.assertRaises(ValueError):
            decode_parameter(packed, 1, 4)

    def test_freeze(self):
        src = DATA / "exam_my_losses_v1.json"
        self.assertEqual(len(exam_games(src)), 60)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / src.name
            dest.write_bytes(src.read_bytes())
            freeze(dest, {}, 1)
            self.assertEqual(dest.read_bytes(), src.read_bytes())
            obj = json.loads(dest.read_text())
            obj["games"][1]["seed"] += 1
            dest.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, "side swap"):
                exam_games(dest)

    def test_pfsp(self):
        cfg = json.loads(CONFIG.read_text())
        pool = HERE / cfg["paths"]["deck_pool_rel"]
        league = League(cfg["league"], "", pool, "orig")
        # An extreme win-rate imbalance should hit the cap and retain tier shares.
        league.deck_n[:] = 10000
        league.deck_w[:] = 10000
        league.deck_w[-1] = 0
        prob = league.deck_probs()
        self.assertAlmostEqual(prob.max(), .04)
        self.assertTrue(np.all(prob > 0))
        for src, share in [("base", .55), ("losses", .30), ("snapshot", .15)]:
            self.assertAlmostEqual(sum(p for d, p in zip(league.decks, prob) if d["src"] == src), share)
        with self.assertRaises(ValueError):
            capped_share([1, 1], .15, .04)

    def test_snapshot_is_frozen(self):
        pool = json.loads((DATA / "deck_pool_stage2_v1.json").read_text())
        deck = pool["decks"][-1]
        self.assertEqual(deck["src"], "snapshot")
        pub = dict(opponents=dict(self=1.), hist=[dict(id="orig", w=1.)], deck_probs=[1.])
        self.assertEqual(draw_episode(np.random.default_rng(7), pub, [deck])["opp"], "orig")

    def test_no_unsupported_cards_in_pool(self):
        from harvest_losses import UNSUPPORTED_CARDS
        pool = json.loads((DATA / "deck_pool_stage2_v1.json").read_text())
        bad = [i for i, d in enumerate(pool["decks"]) if UNSUPPORTED_CARDS.intersection(d["cards"])]
        self.assertEqual(bad, [])

    def test_v2_pool_mix(self):
        p = pool({}, version=2)
        self.assertEqual(p["source_mix"], {"base": .75, "losses": .15, "snapshot": .10})
        self.assertTrue(all("Mirror" not in d["cards"] for d in p["decks"]))

    def test_gate0_marginals(self):
        lp = torch.tensor([[.5, .2, .1, 0., 0., .05, .15]]).log().expand(1000, -1)
        u = (torch.arange(1000) + .5) / 1000
        self.assertEqual(torch.bincount(live_rule_card(lp, u)).tolist(), [500, 300, 0, 0, 0, 50, 150])
        self.assertEqual(torch.bincount(live_rule_card(lp, u, native=False)).tolist(), [500, 500])

    def test_ability_kl_is_excluded(self):
        logits = torch.tensor([[0.3, -0.2, 0.0, 0.1, -0.1, 3.0, -2.0]], requires_grad=True)
        ref = torch.tensor([[0.0, -0.1, 0.2, 0.0, -0.2, -4.0, 4.0]])
        kl = conditional_card_kl(logits, ref, torch.ones_like(logits, dtype=torch.bool)).sum()
        kl.backward()
        self.assertTrue(torch.isfinite(kl))
        self.assertEqual(logits.grad[0, 5:].abs().max().item(), 0.0)
        self.assertGreater(logits.grad[0, :5].abs().sum().item(), 0.0)

    def test_distinct_reference_forward_rows(self):
        ref = object()
        cur, orig, anchor = object(), object(), object()
        rows, slices = reference_rows(
            {"cur": cur, "orig": orig, "u280": anchor}, ref,
            {"cur": [0, 1], "orig": [2], "u280": [3]}, [0, 1])
        self.assertEqual(rows, [0, 1])
        self.assertEqual(slices, {})
        rows, slices = reference_rows(
            {"cur": cur, "orig": ref, "u280": anchor}, ref,
            {"cur": [0], "orig": [2], "u280": [3]}, [0])
        self.assertEqual(rows, [0, 2])
        self.assertEqual(slices["orig"], slice(1, 2))

    def test_ability_floor_loss(self):
        # A legal ability around 1e-5 produces a finite positive hinge and a
        # negative gradient on that slot.  The illegal ability slot is inert.
        lp = torch.tensor([[0.0, -4.0, -4.0, -4.0, -4.0, np.log(1e-5), np.log(1e-12)]], requires_grad=True)
        legal = torch.tensor([[1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
        loss = ability_floor_loss(lp, legal, torch.ones(1, dtype=torch.bool), 0.025)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(lp.grad[0, 5]))
        self.assertLess(lp.grad[0, 5].item(), 0.0)
        self.assertEqual(lp.grad[0, 6].item(), 0.0)

        lp2 = torch.tensor([[0.0, -4.0, -4.0, -4.0, -4.0, np.log(0.03), np.log(1e-12)]], requires_grad=True)
        loss2 = ability_floor_loss(lp2, legal, torch.ones(1, dtype=torch.bool), 0.025)
        self.assertEqual(loss2.item(), 0.0)
        loss2.backward()
        self.assertEqual(lp2.grad.abs().max().item(), 0.0)

        lp3 = torch.tensor([[0.0, -4.0, -4.0, -4.0, -4.0, np.log(1e-5), np.log(1e-12)]], requires_grad=True)
        none = ability_floor_loss(lp3, legal, torch.zeros(1, dtype=torch.bool), 0.025)
        self.assertEqual(none.item(), 0.0)
        self.assertIsNone(lp3.grad)

    def test_pilot_v4_config(self):
        cfg = settings(HERE / "config_stage2_pilot_v4.json")
        self.assertEqual(cfg["paths"]["init_model"], cfg["paths"]["ref_model"])
        self.assertEqual(cfg["paths"]["init_model"], cfg["paths"]["orig_model"])
        self.assertEqual(cfg["league"]["source_controllers"], {})
        self.assertIn("planc106m", cfg["league"]["anchors"])
        self.assertEqual(cfg["ppo"]["ability_floor_p"], 0.025)
        self.assertEqual(cfg["ppo"]["self_opp_weight"], 0.0)


if __name__ == "__main__":
    unittest.main()
