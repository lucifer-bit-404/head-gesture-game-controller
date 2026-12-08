"""
test_logic.py -- camera-free, keyboard-free tests of the gesture engine and the
controller. Run:   python -m unittest discover -v     (run from the project root)
"""
import math
import unittest

import numpy as np

from src import config as cfg
from src.controller import Controller
from src.gestures import GestureEngine
from src.tracker import FaceSample

W, H, FACE_PX = 640, 480, 240.0          # fake frame + forehead-to-chin pixels
DT = 1 / 30


def sample(ox=0.0, oy=0.0, roll=0.0):
    """Face whose nose is offset (ox, oy) FACE-HEIGHTS from the neutral spot."""
    wh = np.array([W, H], dtype=np.float32)
    centre = np.array([0.5, 0.5], dtype=np.float32)
    nose = np.array([0.5 + ox * FACE_PX / W, 0.55 + oy * FACE_PX / H], dtype=np.float32)
    half_eye = 50.0
    a = math.radians(roll)
    eye_vec = np.array([half_eye * math.cos(a), half_eye * math.sin(a)], dtype=np.float32) / wh
    eye_c = centre + np.array([0.0, -30.0], dtype=np.float32) / wh
    return FaceSample(
        nose=nose,
        forehead=centre - np.array([0, FACE_PX / 2], dtype=np.float32) / wh,
        chin=centre + np.array([0, FACE_PX / 2], dtype=np.float32) / wh,
        eye_l=eye_c - eye_vec, eye_r=eye_c + eye_vec,
        width=W, height=H, timestamp=0.0,
    )


class Clock:
    t = 0.0

    def tick(self, n=1):
        self.t += DT * n
        return self.t


def calibrated_engine():
    eng, clk = GestureEngine(), Clock()
    eng.start_calibration()
    for _ in range(200):
        eng.update(sample(), clk.tick())
        if eng.calibrated:
            break
    assert eng.calibrated
    for _ in range(3):                      # let it arm
        eng.update(sample(), clk.tick())
    return eng, clk


def run(eng, clk, frames):
    """Feed (ox, oy, roll) tuples; return list of (frame_index, events, tilt)."""
    out = []
    for i, f in enumerate(frames):
        r = eng.update(sample(*f) if f is not None else None, clk.tick())
        out.append((i, list(r.events), r.tilt))
    return out


def fired(trace):
    return [e for _, ev, _ in trace for e in ev]


class GestureTests(unittest.TestCase):
    def test_calibration_needs_settle_and_frames(self):
        eng, clk = GestureEngine(), Clock()
        eng.start_calibration()
        r = eng.update(sample(), clk.tick())
        self.assertTrue(r.calibrating and r.calib_wait_s > 0)
        self.assertFalse(eng.calibrated)

    def test_turn_fires_once_then_needs_return_to_deadzone(self):
        eng, clk = calibrated_engine()
        hold_right = [(0.25, 0, 0)] * 30            # held for a full second
        self.assertEqual(fired(run(eng, clk, hold_right)), [cfg.TURN_RIGHT])
        # back to neutral re-arms, then a second turn fires
        run(eng, clk, [(0, 0, 0)] * 3)
        self.assertEqual(fired(run(eng, clk, [(0.25, 0, 0)] * 5)), [cfg.TURN_RIGHT])

    def test_each_direction_maps_to_its_action(self):
        for move, action in [((-0.25, 0, 0), cfg.TURN_LEFT), ((0.25, 0, 0), cfg.TURN_RIGHT),
                             ((0, -0.2, 0), cfg.JUMP), ((0, 0.2, 0), cfg.CROUCH)]:
            eng, clk = calibrated_engine()
            self.assertEqual(fired(run(eng, clk, [move] * 3)), [action], move)

    def test_no_crouch_rebound_after_jump(self):
        eng, clk = calibrated_engine()
        # jump, then swing down THROUGH the centre and past the crouch line in one frame
        trace = run(eng, clk, [(0, -0.2, 0)] * 3 + [(0, 0.25, 0)] * 10)
        self.assertEqual(fired(trace), [cfg.JUMP])

    def test_crouch_allowed_after_visiting_deadzone(self):
        eng, clk = calibrated_engine()
        trace = run(eng, clk, [(0, -0.2, 0)] * 3 + [(0, 0, 0)] * 2 + [(0, 0.25, 0)] * 3)
        self.assertEqual(fired(trace), [cfg.JUMP, cfg.CROUCH])

    def test_slow_return_between_deadzone_and_trigger_stays_disarmed(self):
        eng, clk = calibrated_engine()
        trace = run(eng, clk, [(0.25, 0, 0)] * 2 + [(0.10, 0, 0)] * 5 + [(-0.25, 0, 0)] * 3)
        self.assertEqual(fired(trace), [cfg.TURN_RIGHT])     # never entered the deadzone

    def test_diagonal_fires_only_dominant_axis(self):
        eng, clk = calibrated_engine()
        self.assertEqual(fired(run(eng, clk, [(0.18, -0.30, 0)] * 3)), [cfg.JUMP])

    def test_tilt_hysteresis_and_direction(self):
        eng, clk = calibrated_engine()
        trace = run(eng, clk, [(0, 0, 0), (0, 0, 15), (0, 0, 9), (0, 0, 5),
                               (0, 0, -15), (0, 0, -9), (0, 0, 0)])
        self.assertEqual([t for _, _, t in trace],
                         [cfg.TILT_NONE, cfg.TILT_RIGHT, cfg.TILT_RIGHT, cfg.TILT_NONE,
                          cfg.TILT_LEFT, cfg.TILT_LEFT, cfg.TILT_NONE])

    def test_tilt_crosstalk_does_not_fire_a_turn(self):
        eng, clk = calibrated_engine()
        swing = cfg.TILT_CROSSTALK_COMP * math.sin(math.radians(15))   # what a tilt does to the nose
        trace = run(eng, clk, [(swing, 0, 15)] * 20)
        self.assertEqual(fired(trace), [])
        self.assertEqual(trace[-1][2], cfg.TILT_RIGHT)

    def test_face_loss_releases_tilt_immediately_and_disarms(self):
        eng, clk = calibrated_engine()
        run(eng, clk, [(0, 0, 15)] * 3)
        trace = run(eng, clk, [None])
        self.assertEqual(trace[0][2], cfg.TILT_NONE)
        # face returns already outside the deadzone: must NOT fire until neutral again
        self.assertEqual(fired(run(eng, clk, [(0.3, 0, 0)] * 5)), [])
        run(eng, clk, [(0, 0, 0)] * 2)
        self.assertEqual(fired(run(eng, clk, [(0.3, 0, 0)] * 2)), [cfg.TURN_RIGHT])

    def test_global_cooldown_delays_back_to_back_actions(self):
        eng, clk = calibrated_engine()
        t = clk.t + 1.0
        self.assertEqual(eng.update(sample(0.25, 0, 0), t).events, [cfg.TURN_RIGHT])
        eng.update(sample(0, 0, 0), t + 0.01)                  # back in the deadzone: re-armed
        early = eng.update(sample(0, -0.3, 0), t + 0.02)       # 20 ms after the last action
        self.assertEqual(early.events, [])                     # inside GLOBAL_COOLDOWN_S
        late = eng.update(sample(0, -0.3, 0), t + cfg.GLOBAL_COOLDOWN_S + 0.05)
        self.assertEqual(late.events, [cfg.JUMP])              # fires once the cooldown ends

    def test_recalibration_clears_state(self):
        eng, clk = calibrated_engine()
        eng.start_calibration()
        r = eng.update(sample(0.3, 0, 20), clk.tick())
        self.assertTrue(r.calibrating)
        self.assertEqual((r.events, r.tilt), ([], cfg.TILT_NONE))

    def test_invalid_config_is_rejected(self):
        class Bad:
            def __getattr__(self, k):
                return getattr(cfg, k)
            TRIGGER_X = 0.01
        with self.assertRaises(ValueError):
            GestureEngine(Bad())


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.log = []

    def key_down(self, k):
        self.log.append(("down", k))

    def key_up(self, k):
        self.log.append(("up", k))


class ControllerTests(unittest.TestCase):
    def test_tap_sends_down_then_up(self):
        b = FakeBackend()
        c = Controller(backend=b)
        self.assertTrue(c.trigger(cfg.JUMP))
        c.close()                                   # joins the tap worker
        self.assertEqual(b.log, [("down", "up"), ("up", "up")])

    def test_tilt_is_held_and_released(self):
        b = FakeBackend()
        c = Controller(backend=b)
        c.set_tilt(cfg.TILT_LEFT)
        c.set_tilt(cfg.TILT_LEFT)                   # no duplicate press
        c.set_tilt(cfg.TILT_RIGHT)                  # direct switch
        c.set_tilt(cfg.TILT_NONE)
        c.close()
        self.assertEqual(b.log, [("down", "a"), ("up", "a"), ("down", "d"), ("up", "d")])

    def test_pause_releases_and_resume_reholds(self):
        b = FakeBackend()
        c = Controller(backend=b)
        c.set_tilt(cfg.TILT_RIGHT)
        c.set_active(False)
        self.assertFalse(c.trigger(cfg.CROUCH))     # dry-run: nothing sent
        c.set_active(True)
        c.close()
        self.assertEqual(b.log, [("down", "d"), ("up", "d"), ("down", "d"), ("up", "d")])

    def test_dry_run_backend_never_goes_active(self):
        c = Controller(dry_run=True)
        c.set_active(True)
        self.assertFalse(c.active)
        c.close()


if __name__ == "__main__":
    unittest.main()
