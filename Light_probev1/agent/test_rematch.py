"""Tests: the fast verified rematch for all battle modes (friendly, ranked/trophy, classic/challenges)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import light_bridge as B

W, H = 900, 2000
RIBBON, TROPHIES = (38, 99, 177), (19, 68, 131)
YELLOW, BLUE = (255, 188, 40), (77, 175, 255)


def screen(*areas):
    px = bytearray(bytes((20, 20, 20, 255)) * (W * H))
    for (x0, y0, x1, y1), color in areas:
        row = bytes((*color, 255)) * (x1 - x0)
        for y in range(y0, y1):
            px[(y * W + x0) * 4:(y * W + x1) * 4] = row
    return W, H, bytes(px)


BUTTONS = (((190, 1600, 430, 1710), YELLOW), ((470, 1600, 710, 1710), BLUE))
OUR_RIBBON = ((125, 1080, 780, 1200), RIBBON)
EMPTY = screen()
FRIENDLY = screen(OUR_RIBBON, *BUTTONS)
TROPHY = screen(OUR_RIBBON, ((655, 1122, 765, 1168), TROPHIES), *BUTTONS)
CLASSIC = screen(((360, 1560, 540, 1640), BLUE))
POPUP = screen(((253, 1487, 646, 1598), (22, 140, 255)))   # wide Close button of an event window
COMBAT = screen(((340, 1580, 560, 1670), YELLOW))
HOME = screen(((340, 1580, 560, 1670), YELLOW), ((305, 1850, 595, 2000), (73, 107, 141)))
CLOSE_X = screen(((756, 200, 864, 400), (220, 50, 50)), ((790, 230, 830, 370), (255, 255, 255)))


class RematchTest(unittest.TestCase):
    def setUp(self):
        self.now, self.taps, self.battle, self.reward = 0.0, [], False, None
        touch = mock.Mock(adb="", dry_run=True)
        touch.raw_tap.side_effect = self.on_tap
        geometry = B.Geometry.from_profile(B.DEFAULT_GEOMETRY_PROFILES, "900x2000")
        self.auto = B.MatchAutomator(touch, geometry, probe=mock.Mock())
        self.auto._in_battle = lambda: self.battle
        self.auto._screen = lambda: self.show()
        self.on_play_again = lambda: None
        self.on_ok = lambda: None
        self.on_close = lambda: None
        self.on_combat = lambda: None
        for patch in (mock.patch.object(B.time, "monotonic", lambda: self.now),
                      mock.patch.object(B.time, "sleep", self.sleep),
                      mock.patch("lucky_chest.detect_lucky_chest", lambda *shot: self.reward)):
            patch.start()
            self.addCleanup(patch.stop)

    def sleep(self, seconds):
        self.now += seconds

    def on_tap(self, x, y):
        self.taps.append((round(self.now, 1), x, y))
        if (x, y) == (310, 1652):
            self.on_play_again()
        elif (x, y) == (450, 1600):
            self.on_ok()
        elif (x, y) == (450, 1570):
            self.on_close()
        elif (x, y) in ((450, 1640), (450, 1622)):
            self.on_combat()
        elif (x, y) == (450, 1100):
            self.reward = None

    def start_battle(self):
        self.battle = True
        self.show = lambda: EMPTY

    def test_taps_as_soon_as_the_button_shows(self):
        self.show = lambda: FRIENDLY if self.now >= 3 and not self.battle else EMPTY
        self.on_play_again = lambda: setattr(self, "battle", True)
        self.assertTrue(self.auto.start_next_match(last_won=True, known_end=True))
        self.assertEqual(len(self.taps), 1)
        self.assertLess(self.taps[0][0], 5.5)
        self.assertTrue(self.auto.friendly)

    def test_a_missed_tap_is_repeated(self):
        self.show = lambda: FRIENDLY
        self.on_play_again = lambda: self.start_battle() if len(self.taps) == 2 else None
        self.assertTrue(self.auto.quick_rematch())
        self.assertEqual(len(self.taps), 2)

    def test_the_friend_has_time_to_accept(self):
        self.show = lambda: FRIENDLY
        self.assertTrue(self.auto.quick_rematch())
        self.assertEqual(len(self.taps), 3)          # never more, whatever the friend does
        self.assertGreaterEqual(self.now, 60)

    def test_a_reward_before_the_buttons_is_closed(self):
        self.reward = "reward"
        self.show = lambda: EMPTY if self.reward or self.battle else FRIENDLY
        self.on_play_again = self.start_battle
        self.assertTrue(self.auto.quick_rematch())
        self.assertEqual([t[1:] for t in self.taps], [(450, 1100), (310, 1652)])

    def test_a_reward_after_the_tap_is_closed(self):
        self.show = lambda: FRIENDLY

        def reward():
            self.reward, self.show = "chest", lambda: EMPTY
        self.on_play_again = reward
        self.assertTrue(self.auto.quick_rematch(accept_s=5))
        self.assertEqual([t[1:] for t in self.taps], [(310, 1652), (450, 1100)])

    def test_ranked_trophy_battle_uses_fast_verified_rematch(self):
        self.show = lambda: TROPHY if self.now >= 2 and not self.battle else EMPTY
        self.on_play_again = lambda: self.start_battle() if len(self.taps) == 2 else None
        self.assertTrue(self.auto.start_next_match(last_won=True, known_end=True))
        self.assertFalse(self.auto.friendly)
        self.assertEqual(len(self.taps), 2)
        self.assertLess(self.taps[0][0], 4.5)
        self.assertEqual([t[1:] for t in self.taps], [(310, 1652), (310, 1652)])

    def test_ranked_battle_closes_reward_before_and_after_play_again(self):
        self.reward = "chest"
        self.show = lambda: EMPTY if self.reward or self.battle else TROPHY

        def after_tap():
            if len(self.taps) == 2:
                self.reward = "reward"
                self.show = lambda: EMPTY if self.reward else COMBAT
        self.on_play_again = after_tap
        self.on_combat = self.start_battle
        self.assertTrue(self.auto.quick_rematch(ranked_wait_s=15))
        self.assertFalse(self.auto.friendly)
        self.assertEqual([t[1:] for t in self.taps], [(450, 1100), (310, 1652), (450, 1100), (450, 1622)])

    def test_ranked_battle_caps_retries_at_three_taps(self):
        self.show = lambda: TROPHY
        self.assertTrue(self.auto.quick_rematch(ranked_wait_s=15))
        self.assertFalse(self.auto.friendly)
        self.assertEqual(len(self.taps), 3)

    def test_classic_challenge_ok_then_reward_then_combat(self):
        self.show = lambda: CLASSIC

        def after_ok():
            self.reward = "chest"
            self.show = lambda: EMPTY if self.reward else COMBAT
        self.on_ok = after_ok
        self.on_combat = self.start_battle
        self.assertTrue(self.auto.start_next_match(last_won=True, known_end=True))
        self.assertFalse(self.auto.friendly)
        self.assertEqual([t[1:] for t in self.taps], [(450, 1600), (450, 1100), (450, 1622)])

    def test_classic_missed_ok_tap_is_retried(self):
        self.show = lambda: CLASSIC
        self.on_ok = lambda: setattr(self, "show", lambda: COMBAT) if len(self.taps) == 2 else None
        self.on_combat = self.start_battle
        self.assertTrue(self.auto.quick_rematch(ranked_wait_s=15))
        self.assertEqual([t[1:] for t in self.taps], [(450, 1600), (450, 1600), (450, 1622)])

    def test_event_window_over_the_end_screen_is_closed_first(self):
        self.show = lambda: POPUP
        self.assertEqual(self.auto._screen_kind(), "popup")
        self.on_close = lambda: setattr(self, "show", lambda: CLASSIC)
        self.on_ok = lambda: setattr(self, "show", lambda: COMBAT)
        self.on_combat = self.start_battle
        self.assertTrue(self.auto.start_next_match(last_won=True, known_end=True))
        self.assertEqual([t[1:] for t in self.taps], [(450, 1570), (450, 1600), (450, 1622)])

    def test_red_close_button_is_recognised(self):
        self.show = lambda: CLOSE_X
        self.assertEqual(self.auto._screen_kind(), "close_x")
        self.auto._close_x()
        self.assertEqual(self.taps, [(0.0, 816, 290)])

    def test_a_long_chest_is_opened_although_the_reader_is_slow(self):
        def slow():                       # the root reader outside a battle
            self.now += 0 if self.battle else 7.0
            return self.battle
        self.auto._in_battle = slow
        left = [9]

        def tap(x, y):
            self.taps.append((round(self.now, 1), x, y))
            if (x, y) == (450, 1600):
                self.reward, self.show = "reward", lambda: EMPTY
            elif (x, y) == (450, 1100):
                left[0] -= 1
                if not left[0]:
                    self.reward, self.show = None, lambda: COMBAT
            elif (x, y) == (450, 1622):
                self.start_battle()
        self.auto.touch.raw_tap.side_effect = tap
        self.show = lambda: CLASSIC
        self.assertTrue(self.auto.start_next_match(last_won=True, known_end=True))
        self.assertTrue(self.battle)
        self.assertEqual([t[1:] for t in self.taps], [(450, 1600)] + [(450, 1100)] * 9 + [(450, 1622)])

    def classic_end_then(self, screens):
        """OK, then `screens` unknown animations one after the other, each passed by a tap on the left edge, then home."""
        self.show, left = lambda: CLASSIC, [screens]

        def ok():
            self.show = lambda: EMPTY if left[0] > 0 else HOME
        self.on_ok = ok
        self.on_combat = self.start_battle
        tap = self.on_tap
        self.on_bottom = lambda: left.__setitem__(0, left[0] - 1)
        self.auto.touch.raw_tap.side_effect = lambda x, y: (tap(x, y), (x, y) == (7, 1360) and self.on_bottom())
        self.kept = []
        self.auto._save_unknown = lambda shot: self.kept.append(1) or "x.png"

    def test_unknown_animations_after_ok_are_passed(self):
        self.classic_end_then(3)
        self.assertTrue(self.auto.start_next_match(last_won=True, known_end=True))
        self.assertTrue(self.battle)
        self.assertEqual([t[1:] for t in self.taps], [(450, 1600)] + [(7, 1360)] * 3 + [(450, 1622)])
        self.assertEqual(len(self.kept), 3)
        self.assertGreaterEqual(self.taps[1][0] - self.taps[0][0], 4.0)      # a normal change of page is left alone

    def test_unknown_screen_that_stays_gets_eight_taps_at_most(self):
        self.classic_end_then(10 ** 6)
        self.auto.start_next_match(last_won=True, known_end=True)
        for _ in range(3):
            self.auto.start_next_match(last_won=None)
        self.assertEqual([t[1:] for t in self.taps].count((7, 1360)), 8)
        self.assertEqual({t[1:] for t in self.taps}, {(450, 1600), (7, 1360)})

    def test_unknown_screen_is_not_tapped_before_the_end_screen_or_while_loading(self):
        self.classic_end_then(0)
        self.on_combat = lambda: setattr(self, "show", lambda: EMPTY)        # Battle tapped: the battle is loading
        self.auto.quick_rematch()
        self.assertEqual([t[1:] for t in self.taps], [(450, 1600), (450, 1622)])
        self.taps.clear()
        self.auto._unknown_left, self.show = 0, lambda: EMPTY
        self.assertFalse(self.auto.quick_rematch())
        self.auto._ok_then_combat()
        self.assertEqual(self.taps, [])

    def test_unknown_screen_after_a_friendly_battle_is_left_alone(self):
        self.auto.friendly, self.auto._unknown_left, self.show = True, 8, lambda: EMPTY
        self.auto._ok_then_combat()
        self.assertEqual(self.taps, [])

    def test_unknown_picture_is_saved_and_old_ones_dropped(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            self.auto.UNKNOWN_DIR = Path(folder) / "u"
            names = []
            for left in range(3):
                self.auto._unknown_left = left
                names.append(self.auto._save_unknown(HOME, keep=2))
            self.assertTrue(all(names))
            self.assertEqual(len(list(self.auto.UNKNOWN_DIR.glob("*.png"))), 2)

    def test_a_reward_screen_that_never_ends_is_left(self):
        self.show, self.reward = lambda: EMPTY, "reward"
        self.auto.touch.raw_tap.side_effect = lambda x, y: self.taps.append((x, y))
        self.assertTrue(self.auto._close_reward())
        self.assertEqual(len(self.taps), 15)

    def test_first_battle_starts_from_the_home_page(self):
        self.show = lambda: HOME
        self.on_combat = self.start_battle
        self.assertTrue(self.auto.start_first_match())
        self.assertEqual([t[1:] for t in self.taps], [(450, 1622)])

    def test_first_battle_never_taps_a_yellow_button_elsewhere(self):
        self.show = lambda: COMBAT              # same yellow button, but the Battle page is not the open one
        self.assertFalse(self.auto.start_first_match())
        self.assertEqual(self.taps, [])

    def test_first_battle_leaves_a_battle_or_a_search_alone(self):
        self.battle, self.show = True, lambda: HOME
        self.assertTrue(self.auto.start_first_match())
        self.battle, self.show = False, lambda: screen(((330, 1530, 580, 1665), (230, 60, 60)))
        self.assertTrue(self.auto.start_first_match())
        self.assertEqual(self.taps, [])

    def test_first_battle_from_a_chest_left_open(self):
        self.show, self.reward = lambda: EMPTY if self.reward else HOME, "card"
        self.on_combat = self.start_battle
        self.assertTrue(self.auto.start_first_match())
        self.assertEqual([t[1:] for t in self.taps], [(450, 1100), (450, 1622)])

    def test_event_window_opening_after_the_ok_tap(self):
        self.show = lambda: CLASSIC
        self.on_ok = lambda: setattr(self, "show", lambda: POPUP if len(self.taps) == 1 else COMBAT)
        self.on_close = lambda: setattr(self, "show", lambda: CLASSIC)
        self.on_combat = self.start_battle
        self.assertTrue(self.auto.quick_rematch(ranked_wait_s=15))
        self.assertEqual([t[1:] for t in self.taps], [(450, 1600), (450, 1570), (450, 1600), (450, 1622)])

    def test_after_a_friendly_battle_battle_is_never_tapped(self):
        self.auto.friendly = True
        self.show = lambda: COMBAT
        self.assertEqual(self.auto._screen_kind(), "combat")
        self.assertTrue(self.auto.start_next_match(last_won=None))
        self.assertEqual(self.taps, [])
        self.assertTrue(self.auto.friendly)

    def test_three_losses_still_stop(self):
        self.show = lambda: FRIENDLY
        self.auto.consecutive_losses = 2
        self.assertFalse(self.auto.start_next_match(last_won=False, known_end=True))
        self.assertEqual(self.taps, [])


class NullsRematchTest(unittest.TestCase):
    """Display coordinates and timing observed on MuMu, including transients."""

    @classmethod
    def setUpClass(cls):
        white, grey = (255, 255, 255), (72, 87, 109)
        cls.frames = {
            "loading": screen(((0, 1850, 900, 2000), BLUE)),
            "ok": screen(((332, 1603, 566, 1701), BLUE), ((423, 1635, 478, 1664), white)),
            "trophy_ok": screen(((0, 1875, 900, 2000), grey), ((345, 1893, 556, 1983), BLUE),
                                ((422, 1924, 478, 1951), white)),
            "game_modes": screen(((360, 209, 540, 280), BLUE), ((431, 232, 469, 255), white),
                                 ((325, 335, 575, 383), white)),
            "collection": screen(((152, 1850, 446, 2000), (73, 107, 141)),
                                 ((480, 1875, 522, 1915), white), ((751, 1850, 900, 2000), grey)),
            "close_x": screen(((788, 259, 843, 310), (232, 49, 42)), ((804, 273, 826, 295), white)),
            "searching": screen(((330, 1530, 580, 1665), (230, 60, 60))),
            "combat": HOME, "other": COMBAT, "empty": EMPTY,
        }

    def setUp(self):
        self.t = 0.
        self.touch = mock.Mock(dry_run=False, adb="adb")
        self.auto = B.MatchAutomator(self.touch, B.Geometry(), probe=mock.Mock(), nulls_ui=True)
        self.auto._in_battle = lambda: self.state == "live"
        self.auto._screen = lambda: self.frames.get(self.state, EMPTY)
        self.auto._save_unknown = mock.Mock(return_value="")
        self.auto.recover_connection = mock.Mock()
        self.state = "empty"
        self.enterContext(mock.patch.object(B.time, "monotonic", lambda: self.t))
        self.enterContext(mock.patch.object(B.time, "sleep", self.sleep))
        self.enterContext(mock.patch.dict(B._FINISH, {"asked": False}))

    def sleep(self, duration):
        self.t += duration

    def test_real_button_bounds_and_false_positives(self):
        for name in self.frames:
            with self.subTest(name=name):
                self.state = name
                expected = "?" if name in ("loading", "other", "empty") else name
                self.assertEqual(self.auto._screen_kind(), expected)

    def test_end_trophy_home_then_live(self):
        self.state = "ok"
        after = iter(["trophy_ok", "combat", "live"])
        self.touch.screen_tap.side_effect = lambda *args: setattr(self, "state", next(after))
        self.assertTrue(self.auto.start_next_match(last_won=True, known_end=True))
        self.assertEqual(self.touch.screen_tap.call_args_list,
                         [mock.call(450, 1652), mock.call(450, 1938), mock.call(450, 1646)])
        self.touch.raw_tap.assert_not_called()

    def test_ranked_unlock_and_shaded_trophy_road(self):
        bubble = (((400, 1208, 775, 1485), (243, 243, 243)), ((440, 1328, 735, 1365), (66, 71, 84)))
        intro = screen(*bubble, ((154, 1362, 322, 1448), (240, 168, 19)))
        shaded = screen(((0, 1875, 900, 2000), (73, 87, 108)), ((0, 1875, 310, 2000), (54, 64, 80)),
                        ((345, 1893, 556, 1983), BLUE), ((422, 1924, 478, 1951), (255, 255, 255)))
        self.assertEqual(self.auto._nulls_kind(screen(*bubble)), "?")  # no King
        self.assertEqual(self.auto._nulls_kind(intro), "ranked_intro")
        self.assertEqual(self.auto._nulls_kind(shaded), "trophy_ok")
        sequence = {"intro": intro, "shaded": shaded, "combat": HOME, "live": EMPTY}
        self.state = "intro"
        self.auto._screen = lambda: sequence[self.state]
        after = iter(["shaded", "combat", "live"])
        self.touch.screen_tap.side_effect = lambda *args: setattr(self, "state", next(after))
        self.assertTrue(self.auto.start_next_match(last_won=True, known_end=True))
        self.assertEqual(self.touch.screen_tap.call_args_list,
                         [mock.call(565, 1257), mock.call(450, 1938), mock.call(450, 1646)])

    def test_emote_picker_dismissed_only_over_result_ribbons(self):
        chat = [((x, y, x + 210, y + 62), (255, 255, 255))
                for x in (182, 416, 650) for y in (1754, 1836)]
        rival = ((115, 608, 785, 728), (150, 5, 57))
        for ribbons in ([], [rival], [OUR_RIBBON]):
            self.assertEqual(self.auto._nulls_kind(screen(*ribbons, *chat)), "?")
        badge = ((142, 632, 220, 717), (110, 146, 188))
        picker = screen(rival, badge, OUR_RIBBON, *chat)
        self.assertEqual(self.auto._nulls_kind(picker), "result_emotes")
        self.state = "picker"
        self.auto._screen = lambda: picker if self.state == "picker" else self.frames.get(self.state, EMPTY)
        after = iter(["ok", "combat", "live"])
        self.touch.screen_tap.side_effect = lambda *args: setattr(self, "state", next(after))
        self.assertTrue(self.auto.start_next_match(last_won=True, known_end=True))
        self.assertEqual(self.touch.screen_tap.call_args_list,
                         [mock.call(50, 1250), mock.call(450, 1652), mock.call(450, 1646)])

    def test_menu_taps_scale_with_capture_even_if_geometry_is_stale(self):
        from PIL import Image
        for w, h in ((720, 1600), (1080, 2400)):
            with self.subTest(width=w):
                scaled = {}
                for name in ("ok", "trophy_ok", "combat", "empty"):
                    width, height, rgba = self.frames[name]
                    frame = Image.frombytes("RGBA", (width, height), rgba).resize((w, h))
                    scaled[name] = (w, h, frame.tobytes())
                self.auto._screen = lambda: scaled.get(self.state, scaled["empty"])
                self.state = "ok"
                after = iter(["trophy_ok", "combat", "live"])
                self.touch.screen_tap.reset_mock()
                self.touch.screen_tap.side_effect = lambda *args: setattr(self, "state", next(after))
                self.assertTrue(self.auto.start_next_match(last_won=False, known_end=True))
                self.assertEqual(self.touch.screen_tap.call_args_list,
                                 [mock.call(w // 2, round(y * h / 2000)) for y in (1652, 1938, 1646)])

    def test_friendly_result_never_starts_public_battle(self):
        self.state = "friendly"
        self.auto._screen = lambda: FRIENDLY if self.state == "friendly" else HOME
        self.touch.screen_tap.side_effect = lambda *args: setattr(self, "state", "combat")
        self.assertFalse(self.auto._start_nulls_battle(timeout_s=7))
        self.touch.screen_tap.assert_called_once_with(310, 1652)

    def test_series_waits_once_per_match_and_leaves_last_result_alone(self):
        self.state = "combat"

        def tap(x, y):
            self.state = {"ok": "combat", "combat": "live"}[self.state]

        def play(*args, **kwargs):
            self.assertEqual(self.state, "live")
            self.state = "ok"
            return {"terminated": True, "won": False}

        self.touch.screen_tap.side_effect = tap
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(B, "Probe"), mock.patch.object(B, "Gate") as gate, \
                mock.patch.object(B, "_load_model", return_value=mock.Mock(is_golemsmash=False)), \
                mock.patch.object(B, "_tee_stdout"), \
                mock.patch.object(B, "Touch", return_value=self.touch), \
                mock.patch.object(B.MatchAutomator, "_screen", side_effect=self.auto._screen), \
                mock.patch.object(B.MatchAutomator, "_in_battle", side_effect=self.auto._in_battle), \
                mock.patch.object(B.MatchAutomator, "wait_new_battle") as wait, \
                mock.patch.object(B, "run_single_match", side_effect=play) as match:
            gate.return_value.verify_start.return_value = {"attestation": {}}
            args = B.parse_args(["--probe", "nulls_reader", "--resolution", "900x2000", "--auto-ui",
                                 "--start-battle", "--loop-matches", "3", "--artifact-dir", tmp])
            B.run(args)
        wait.assert_not_called()
        self.assertEqual(match.call_count, 3)
        battle, ok = mock.call(450, 1646), mock.call(450, 1652)
        self.assertEqual(self.touch.screen_tap.call_args_list, [battle, ok, battle, ok, battle])
        self.touch.close.assert_called_once()

    def test_home_flashes_before_trophy_then_search(self):
        def show():
            if self.t < 1.3:
                return HOME
            if self.t < 4:
                return self.frames["trophy_ok"]
            if self.t < 8:
                return HOME
            return self.frames["searching"] if self.t < 10 else EMPTY
        self.auto._screen = show
        self.auto._in_battle = lambda: self.t >= 11
        self.assertTrue(self.auto.start_first_match())
        self.assertEqual(self.touch.screen_tap.call_args_list, [mock.call(450, 1938), mock.call(450, 1646)])
        self.assertGreaterEqual(self.t, 11)

    def test_modes_closed_before_battle(self):
        self.state = "game_modes"
        after = iter(["combat", "live"])
        self.touch.screen_tap.side_effect = lambda *args: setattr(self, "state", next(after))
        self.assertTrue(self.auto.start_first_match())
        self.assertEqual(self.touch.screen_tap.call_args_list, [mock.call(450, 244), mock.call(450, 1646)])

    def test_neither_unknown_nor_failed_taps_count_as_a_new_battle(self):
        self.state = "loading"
        self.assertFalse(self.auto._start_nulls_battle(timeout_s=6))
        self.touch.screen_tap.assert_not_called()
        self.state = "ok"
        self.assertFalse(self.auto._start_nulls_battle(timeout_s=20))
        self.assertEqual(self.touch.screen_tap.call_args_list, [mock.call(450, 1652)] * 4)

    def test_stop_and_loss_guard_still_apply(self):
        self.state = "combat"
        self.auto.consecutive_losses = 2
        self.assertFalse(self.auto.start_next_match(last_won=False, known_end=True))
        B._FINISH["asked"] = True
        self.assertFalse(self.auto.start_next_match(last_won=True, known_end=True))
        self.touch.screen_tap.assert_not_called()


if __name__ == "__main__":
    unittest.main()
