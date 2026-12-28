"""Plan C bridge and card forms. The parts that need a model file run only when one is in modele/ (or LIGHT_PLANC_MODEL)."""
import os
import random
from collections import Counter
from unittest.mock import Mock, patch
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import light_bridge as B  # noqa: E402
import light_launcher as L  # noqa: E402
import live_view  # noqa: E402
import model_catalog as MC  # noqa: E402
import name_maps  # noqa: E402
from cr_rl_adapter import CrRlSession  # noqa: E402
from planc_adapter import PlanCSession, is_planc_checkpoint, load_planc  # noqa: E402
from test_light_bridge import _sample_raw  # noqa: E402

MODELS = [Path(p) for p in os.environ.get("LIGHT_PLANC_MODEL", "").split(";") if p] or \
    [p for p in sorted((Path(__file__).resolve().parent.parent / "modele").glob("*.pt")) if "planc" in p.name.lower()]
ODDS = torch.log(torch.tensor([[0.97, 0.006, 0.02, 0.001, 0.003]]))


class Choices(unittest.TestCase):
    def test_plays_at_its_own_rate_and_its_best_card(self):
        s = PlanCSession.__new__(PlanCSession)
        s.act_draws = 0
        s._rng = random.Random(1)
        s.planc_native_ability_draw = True
        picks = [s._pick_card(ODDS) for _ in range(20000)]
        self.assertAlmostEqual(sum(1 for p in picks if p) / len(picks), 0.03, delta=0.006)
        self.assertEqual({p for p in picks if p}, {2})
        place = torch.full((576,), -1e9)
        place[100], place[101] = 3.0, 2.9
        self.assertEqual({s._pick_cell(place) for _ in range(50)}, {100})

    def test_native_ability_draw_can_rescue_a_legal_ability_from_hand_argmax(self):
        class ZeroRng:
            def random(self):
                return 0.0

        s = PlanCSession.__new__(PlanCSession)
        s.act_draws = 0
        s.native_ability_draws = 0
        s.planc_native_ability_draw = True
        s._rng = ZeroRng()
        # Slot 1 is the hand argmax. Slot 5 is legal and has a meaningful
        # native probability, so the fallback must be able to select it.
        logits = torch.tensor([[0.0, 2.0, -3.0, -3.0, -3.0, 1.5]])
        self.assertEqual(s._pick_card(logits), 5)
        self.assertEqual(s.native_ability_draws, 1)

    def test_native_ability_draw_is_reversible(self):
        s = PlanCSession.__new__(PlanCSession)
        s.act_draws = 0
        s.native_ability_draws = 0
        s.planc_native_ability_draw = False
        s._rng = type("Rng", (), {"random": lambda self: 0.0})()
        logits = torch.tensor([[0.0, 2.0, -3.0, -3.0, -3.0, 1.5]])
        self.assertEqual(s._pick_card(logits), 1)
        self.assertEqual(s.native_ability_draws, 0)

    def test_native_ability_draw_preserves_sparse_ability_slot(self):
        class ZeroRng:
            def random(self):
                return 0.0

        s = PlanCSession.__new__(PlanCSession)
        s.act_draws = 0
        s.native_ability_draws = 0
        s.planc_native_ability_draw = True
        s._rng = ZeroRng()
        # Slot 5 is masked.  The legal ability is slot 6 and must keep that
        # source index when the sparse probability list is sampled.
        logits = torch.tensor([[0.0, 2.0, -3.0, -3.0, -3.0, -1e9, 1.5]])
        self.assertEqual(s._pick_card(logits), 6)

    def test_native_marginals_and_legacy_argmax(self):
        # 50% wait, 30% hand, 20% abilities, including an ability above every card.
        logits = torch.log(torch.tensor([[.50, .06, .10, .09, .05, .13, .07]]))
        for enabled in (True, False):
            s = PlanCSession.__new__(PlanCSession)
            s.planc_native_ability_draw = enabled
            s.act_draws = s.native_ability_draws = 0
            draws = iter((i + .5) / 1000 for i in range(1000))
            s._rng = NS(random=draws.__next__)
            counts = Counter(s._pick_card(logits) for _ in range(1000))
            self.assertEqual(counts, {0: 500, 2: 300, 5: 130, 6: 70} if enabled else {0: 500, 5: 500})
            self.assertEqual(s.act_draws, 500)
            self.assertEqual(s.native_ability_draws, 200 if enabled else 0)

    def test_decide_draws_once_in_hybrid_and_native_modes(self):
        from cr_ai.config import _wrap
        from cr_ai.env import masks
        from planc_adapter import ENV_DEFAULTS

        # Run the full decide path, with a legal hero and a masked second ability.
        logits = torch.log(torch.tensor([[.5, .25, .05, .05, .05, .1, 1.]]))
        net = NS(H=1, forward_policy=lambda o, state: ({"card": logits}, state),
                 policy_logits=lambda x: x, place_logits=lambda out, sel: torch.zeros(1, 576))
        flat, classes = masks.all_masks()
        loaded = NS(model=net, device="cpu", place_flat=flat, card_cls=classes,
                    cfg=_wrap(dict(env=ENV_DEFAULTS, obs={}, model={})))
        ab = NS(source_entity=123, elixir_cost=2, available=True, ability_id="ElectroWizardHero_Ability")
        hand = (26000001, 26000000, 28000000, 28000008)
        me = NS(owner=0, elixir=9, hand=hand, deck=hand + (26000042,), ability_runtime_states=(ab,))
        mask = NS(ability_sources=(123,), hand_slots=(True,) * 4, reasons={})
        obs = NS(tick=100, players=(me,), entities=(), towers=(), action_mask=mask)
        for temp in (.2, 1.0):
            for switch in ("0", "1"):
                with self.subTest(temp=temp, switch=switch), patch.dict(
                        os.environ, LIGHT_PLANC_NATIVE_ABILITY_DRAW=switch), patch("cr_rl_adapter.FORCE_ABILITY_FLAG") as force:
                    force.exists.return_value = False
                    s = PlanCSession(loaded, 0, sample=True, temperature=temp)
                    s._rng = Mock()
                    s._rng.random.side_effect = [(i + .5) / 100 for i in range(100)]
                    counts = Counter()
                    for _ in range(100):
                        s.start_episode(obs)  # independent steps, no lingering ability cooldown
                        s._ability_seen = True
                        action = s.decide(obs).decoded.actions[0]
                        counts[action.kind.name] += 1
                        if action.kind.name == "PLAY_CARD":
                            self.assertEqual(action.hand_slot, 0)
                        if action.kind.name == "ACTIVATE_ABILITY":
                            self.assertEqual(action.source_entity, 123)
                    self.assertEqual(s._rng.random.call_count, 100)
                    self.assertEqual(counts["ACTIVATE_ABILITY"], 10 if switch == "1" else 0)
                    self.assertEqual(counts["WAIT"], 50)
                    self.assertEqual(counts["PLAY_CARD"], 40 if switch == "1" else 50)

    def test_cr_rl_chooses_as_before(self):
        s = CrRlSession.__new__(CrRlSession)
        s.sample, s.temperature = False, 1.0
        self.assertEqual(s._pick_card(ODDS), 0)
        s.sample = True
        torch.manual_seed(0)
        self.assertGreater(len({s._pick_card(ODDS) for _ in range(3000)}), 2)

    def test_cr_rl_tempered_fallback_still_uses_the_legal_slot(self):
        s = CrRlSession.__new__(CrRlSession)
        s.sample, s.temperature = False, 1.0
        s.native_ability_draws = 0
        s._rng = Mock()
        s._rng.random.side_effect = [0.05, 0.0]
        probs = [.6, .3, 0., 0., 0., 0., .1]
        self.assertEqual(s._pick_card(torch.tensor([probs]).log(), probs), 6)
        self.assertEqual(s.native_ability_draws, 1)

    def test_runtime_unit_aliases_do_not_become_unk(self):
        from cr_ai.env import tables
        s = CrRlSession.__new__(CrRlSession)
        s.uvoc = tables.unit_vocab()
        for runtime_name, expected in (("BarrelGoblin", "Goblin"), ("GiantEvoRage3", "Rage")):
            entity = NS(native_data_global_id=None, card_id=None)
            original = name_maps.entity_unit_name
            try:
                name_maps.entity_unit_name = lambda _entity, value=runtime_name: value
                uid, returned = s._resolve_uid(entity)
            finally:
                name_maps.entity_unit_name = original
            self.assertEqual(returned, runtime_name)
            self.assertEqual(uid, s.uvoc[expected])

    def test_uses_the_games_legal_tiles(self):
        s = PlanCSession.__new__(PlanCSession)
        s.owner, s.game_mask_used = 1, 0
        rows = [[False] * 18 for _ in range(32)]
        rows[31][8] = True
        author = np.ones(576, bool)
        obs = NS(action_mask=NS(placement_masks={"0": {"row_major": rows}}))
        self.assertEqual(list(np.flatnonzero(s._legal_cells(obs, 0, author))), [8])      # view row 0 = row 31
        self.assertIs(s._legal_cells(NS(action_mask=None), 0, author), author)

    def test_both_models_can_be_installed(self):
        found = {e["file"]: e for e in MC.CATALOG if e["bridge_tag"] == "Plan C"}
        self.assertEqual(set(found), {"PlanC-EntityV2-106780410.pt", "Kylmaro-PlanC-u280.pt"})
        self.assertEqual(L.bridge_meta(L.BRIDGE_PLANC)[0], "Plan C")
        self.assertIn("Furnace", L.expected_deck_for_model("Kylmaro-PlanC-u280.pt", L.BRIDGE_PLANC)[0])


@unittest.skipUnless(MODELS, "no Plan C model here")
class WithTheModel(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_policy_and_placement(self):
        from native_runner.training.v4.factory import production_semantic_bundle
        bundle = production_semantic_bundle()
        for path in MODELS:
            loaded = B._load_model(path, "cuda")
            self.assertTrue(next(loaded.model.parameters()).is_cuda)
            for temp in (.2, 1.0):
                session = PlanCSession(loaded, owner=0, sample=True, temperature=temp)
                obs = B.build_observation(_sample_raw(100, elixir=9.0), 0, bundle, B.RULESET_ID)
                session.start_episode(obs)
                for _ in range(2):
                    action = session.decide(obs, force_act=True).decoded.actions[0]
                    self.assertEqual(action.kind.name, "PLAY_CARD")
                    self.assertTrue(session.h.is_cuda and session.c.is_cuda)

    def test_recognised_loaded_and_plays(self):
        from native_runner.training.v4.factory import production_semantic_bundle
        bundle = production_semantic_bundle()
        for path in MODELS:
            self.assertEqual(L.detect_checkpoint_bridge(path), L.BRIDGE_PLANC)
            self.assertTrue(is_planc_checkpoint(path))
            loaded = B._load_model(path, "cpu")
            self.assertTrue(loaded.is_planc)
            session, plays, first = PlanCSession(loaded, owner=0), 0, None
            torch.manual_seed(0)
            for tick in range(95, 495, 5):
                raw = _sample_raw(tick, elixir=9.0)
                obs = B.build_observation(raw, 0, bundle, B.RULESET_ID, pending_tracker=B.PendingActionTracker(owner=0),
                                          event_tracker=B.EventTracker(), opponent_tracker=B.OpponentDeckTracker(1))
                if first is None:
                    session.start_episode(obs)
                actions = session.decide(obs).decoded.actions
                first = session.h.clone() if first is None else first
                plays += sum(a.kind.name == "PLAY_CARD" for a in actions)
            self.assertFalse(torch.equal(first, session.h))          # its memory follows the match
            self.assertGreater(plays, 0, path.name)


class CardForms(unittest.TestCase):
    FORMS = {13000098: 27000002, 13000085: 28000008, 13000081: 28000004, 13000075: 26000085, 13000043: 26000043,
             203000088: 27000009, 203000107: 28000015, 203000014: 26000014}

    def test_an_evolved_or_hero_card_is_its_own_card(self):
        for form, card in self.FORMS.items():
            self.assertTrue(B._same_card(form, card), form)
            self.assertEqual(live_view.base_card(form, {card: 3.0, 26000098: 5.0}), card)
        self.assertFalse(B._same_card(13000098, 26000098))           # evolved Mortar, not the Super Knight

    def test_same_table_as_golemsmash(self):
        from golemsmash_adapter import S90_FORM_TO_BASE
        for form, card in S90_FORM_TO_BASE.items():
            same = name_maps.EVOLVED_BUILDINGS.get(form, card if form % 1_000_000 == card % 1_000_000 else None)
            self.assertEqual(same, card, form)

    def test_what_a_unit_leaves_behind_is_not_a_new_card(self):
        """Seen live: the bomb of a Balloon was counted as a second Balloon."""
        for card, thing in (("Balloon", "BalloonBomb"), ("Balloon", "BalloonHero_Bomb"), ("GiantSkeleton", "GiantSkeletonBomb"),
                            ("MightyMiner", "MightyMinerBomb"), ("BombTower", "BombTowerBomb"), ("SkeletonBalloon", "Skeleton"),
                            ("IceWizard", "IceWizardHeroFloatingCube"), ("Phoenix", "PhoenixEgg"),
                            ("Witch", "Witch_EV1_Healing_Skeleton"), ("Musketeer", "MusketeerTurret")):
            self.assertFalse(name_maps.is_card_own_object(card, thing), thing)
        for card, unit in (("Balloon", "Balloon"), ("Balloon", "BalloonHero"), ("BombTower", "BombTower"), ("Bomber", "Bomber_EV1"),
                           ("Skeletons", "Skeleton"), ("SkeletonArmy", "Skeleton"), ("Musketeer", "MusketeerHero"),
                           ("SkeletonBalloon", "SkeletonBalloon_EV1"), ("SkeletonKing", "SkeletonKing"), ("IceSpirits", "IceSpirits_EV1")):
            self.assertTrue(name_maps.is_card_own_object(card, unit), unit)

    def test_training_camp_is_recognised(self):
        import light_app
        refs = [{"root": "manager", "off": 168, "sub": 184, "name": "TrainingCamp", "gid": 15000001}]
        self.assertEqual(B.arena_of_refs(refs), B.TRAINING_CAMP)
        self.assertEqual(light_app._mode_label({"battle_refs": refs}), "Training Camp")

    def test_one_payment_frees_one_ability(self):
        t = B.PendingActionTracker(owner=0)
        t.spend_ability(1, 8, now=1.0)
        t.spend_ability(1, 8, now=1.1)
        frame = lambda e: {"players": [{"owner": 0, "elixir": e, "hand": []}], "objects": []}   # noqa: E731
        t.reconcile(frame(7.05), now=1.3)
        self.assertEqual(len(t.ability_spend), 1)
        t.reconcile(frame(6.05), now=1.5)
        self.assertEqual(len(t.ability_spend), 0)


if __name__ == "__main__":
    unittest.main()

