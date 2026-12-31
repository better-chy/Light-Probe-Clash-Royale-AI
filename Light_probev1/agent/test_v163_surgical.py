from __future__ import annotations

import sys
import types
import numpy as np
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import light_bridge as B
import light_launcher as L
import mastermind_adapter as M
import name_maps as N
import placement_guard
import tick_recorder


class SurgicalTest(unittest.TestCase):
    def test_game_pace_warns_once(self):
        p = B.GamePace()
        p.ENOUGH = 2
        self.assertFalse(p.add(0, 0.0))
        self.assertFalse(p.add(1, 1.0))
        self.assertTrue(p.add(2, 2.0))
        self.assertFalse(p.add(3, 3.0))

    def test_pending_grace_and_lost(self):
        t = B.PendingActionTracker(owner=0)
        t.register(owner=0, hand_slot=0, card_id=26000000, cost=3, col=2, row=5,
                   tick=100, pre_elixir=8, pre_object_ids=frozenset(), now=0.0)
        self.assertEqual(t.reconcile({"tick": 110, "players": [], "objects": []}, now=3.0), [])
        self.assertEqual(len(t.pending), 1)
        t.reconcile({"tick": 200, "players": [], "objects": []}, now=6.0)
        self.assertEqual(len(t.lost), 1)
        self.assertEqual(t.lost[0].requested_tick, 100)

    def test_ability_spend_adjusts_after_card_confirmation(self):
        t = B.PendingActionTracker(owner=0)
        t.spend_ability(2, 8, now=0.0)
        t.register(owner=0, hand_slot=0, card_id=26000000, cost=3, col=2, row=5,
                   tick=100, pre_elixir=8, pre_object_ids=frozenset(), now=0.1)
        t.reconcile({"tick": 101, "players": [{"owner": 0, "elixir": 4}], "objects": [],
                     }, now=0.2)
        self.assertEqual(t.ability_spend[0][2], 5.0)

    def test_forget_move_restores_encoder_notes(self):
        brain = object.__new__(M._Brain)
        brain._before = ({"last_card": 7, "last_frame": 4}, {1: (2, 3)})
        brain.bot = types.SimpleNamespace(enc=types.SimpleNamespace(last_card=np.array([0]), last_frame=np.array([0])), last_ab_submit={})
        brain.bot.enc.last_card[:] = [99]
        brain.bot.enc.last_frame[:] = [99]
        brain.forget_move()
        self.assertEqual(brain.bot.enc.last_card.tolist(), [7])
        self.assertEqual(brain.bot.enc.last_frame.tolist(), [4])
        self.assertEqual(brain.bot.last_ab_submit, {1: (2, 3)})

    def test_mastermind_keep_resume_restores_memory(self):
        source = object.__new__(M.MastermindSession)
        source.owner = 0
        source.L = "loaded"
        source._brain = types.SimpleNamespace(bot=types.SimpleNamespace(
            vector="v", enc="e", hist="h", step_count=12, rngs={"x": 1},
            ene_ab_state={3: 2}, ene_ab_prev={3: 1}, ene_ab_last_cast={3: 9},
            last_ab_submit={3: (8, 9)}))
        source._begun = True
        source._king = 16
        source._levels_seen = {"King": 16}
        source._move = (99, "Zap")
        source._last_played_card_name = "Zap"
        kept = source.keep()

        restored = object.__new__(M.MastermindSession)
        restored.owner = 0
        restored._brain = types.SimpleNamespace(bot=types.SimpleNamespace())
        restored.resume(kept)
        self.assertEqual(restored._brain.bot.step_count, 12)
        self.assertEqual(restored._brain.bot.ene_ab_state, {3: 2})
        self.assertTrue(restored._begun)
        self.assertEqual(restored._move, (99, "Zap"))

    def test_inflight_instant_spell_is_recovered_once(self):
        s = object.__new__(__import__("golemsmash_adapter").GolemSmashSession)
        gs = __import__("golemsmash_adapter")
        s.owner = 0
        s.raw = {"commands": [{"kind": "play", "owner": 1, "playNumber": 7,
                                "tapTick": 100, "commandCardId": 28000008,
                                "x": 9000, "y": 16000}]}
        s._cmds_in_flight = {}
        s._enemy_cmd_done = set()
        s.T = {"evo_form": {}, "evo_need": {}, "play_kind": {}}
        s.card_costs = {28000008: 2}
        s.enemy_plays = []
        s.enemy_evo = {}
        s.enemy_seen = []
        s.enemy_seen_card = []
        s.enemy_play_total = 0
        s.enemy_elixir = 8.0
        s._enemy_play_events = []
        s._last_enemy_card_cost = None
        s._normalize_card_id = lambda cid: cid
        s._card_name = lambda cid: "Zap"
        s._frame = lambda x, y: (int(x), int(y))
        s._vid = lambda name: 4
        s._track_enemy_instant_spells_post_landing(120)
        s.raw = {"commands": []}
        s._track_enemy_instant_spells_post_landing(121)
        self.assertEqual(len(s.enemy_plays), 1)
        self.assertEqual(s.enemy_plays[0]["card_id"], 28000008)

    def test_mirror_spell_is_marked_and_ability_cost_is_counted(self):
        gs = __import__("golemsmash_adapter")
        s = object.__new__(gs.GolemSmashSession)
        s.owner = 0
        s.raw = {"commands": [{"kind": "play", "owner": 1, "playNumber": 8,
                                "tapTick": 200, "commandCardId": 28000008,
                                "deckCardId": gs.MIRROR_ID, "x": 9000, "y": 16000}]}
        s._cmds_in_flight = {}
        s._enemy_cmd_done = set()
        s.T = {"evo_form": {}, "evo_need": {}, "play_kind": {}}
        s.card_costs = {28000008: 2}
        s.enemy_plays = []
        s.enemy_evo = {}
        s.enemy_seen = []
        s.enemy_seen_card = []
        s.enemy_play_total = 0
        s.enemy_elixir = 8.0
        s._enemy_play_events = []
        s._last_enemy_card_cost = None
        s._normalize_card_id = lambda cid: cid
        s._card_name = lambda cid: "Zap"
        s._frame = lambda x, y: (int(x), int(y))
        s._vid = lambda name: 4
        s._track_enemy_instant_spells_post_landing(220)
        self.assertEqual(len(s.enemy_plays), 1)
        self.assertEqual(s.enemy_plays[0]["card_id"], gs.MIRROR_ID)
        self.assertTrue(s.enemy_plays[0]["flags"] & gs.PF_MIRROR)

    def test_board_plays_recovers_miner_and_averages_arrows(self):
        b = tick_recorder.BoardPlays()
        b.add({"tick": 1, "objects": [{"nativeObjectId": 10, "owner": 0,
                "kind": "troop", "cardId": 26000032, "name": "Miner",
                "x": 1000, "y": 2000, "stateRaw": tick_recorder.UNDERGROUND,
                "deploying": True}]})
        self.assertEqual(b.plays, [])
        b.add({"tick": 2, "objects": [{"nativeObjectId": 10, "owner": 0,
                "kind": "troop", "cardId": 26000032, "name": "Miner",
                "x": 3000, "y": 4000, "stateRaw": 0, "deploying": False}]})
        self.assertEqual((b.plays[0]["x"], b.plays[0]["y"]), (3000, 4000))
        b2 = tick_recorder.BoardPlays()
        b2.add({"tick": 1, "objects": [
            {"nativeObjectId": 20, "owner": 0, "kind": "spell", "cardId": 28000001,
             "name": "Arrows", "projectile": {"destinationX": 1000, "destinationY": 2000}, "deploying": True},
            {"nativeObjectId": 21, "owner": 0, "kind": "spell", "cardId": 28000001,
             "name": "Arrows", "projectile": {"destinationX": 3000, "destinationY": 4000}, "deploying": True},
        ]})
        self.assertEqual((b2.plays[0]["x"], b2.plays[0]["y"]), (2000, 3000))

    def test_card_kind_and_local_aliases(self):
        self.assertEqual(N.UNIT_VOCAB_ALIASES["BarrelGoblin"], "Goblin")
        self.assertTrue(N.is_card_own_object("Witch", "Witch", "troop"))
        self.assertFalse(N.is_card_own_object("Witch", "WitchProjectile", "projectile"))
        self.assertTrue(N.is_card_own_object("GoblinCage", "GoblinCage_EV1_TEMPNAME", "building"))

    def test_placement_guard_callback_and_river_boundary(self):
        raw = {"objects": [{"owner": 1, "hp": 1500, "name": "Xbow", "cardId": 27000008, "x": 3500, "y": 19500}]}
        self.assertEqual(placement_guard.guard_placement(27000003, 1, 12, 0, raw, is_legal=lambda *_: False)[:2], (1, 12))
        self.assertEqual(placement_guard.guard_placement(27000003, 1, 19, 1, raw, is_legal=lambda c, r: r >= 18)[1], 19)

    def test_plays_text_separates_abilities(self):
        self.assertEqual(L.plays_text({"confirmed_plays": 3, "failed_plays": 1, "plays": 7}), "3/4")
        self.assertEqual(L.plays_text({"confirmed_plays": 3, "plays": 7}), "3/7")


if __name__ == "__main__":
    unittest.main()
