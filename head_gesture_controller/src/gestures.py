
"""
gestures.py -- stateful gesture engine.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np

from . import config as cfg

if TYPE_CHECKING:
    from .tracker import FaceSample

log = logging.getLogger("gestures")


@dataclass(slots=True)
class Neutral:
    nose: np.ndarray        # normalised image coordinates
    roll_deg: float
    scale_px: float         # forehead-to-chin distance in pixels


@dataclass(slots=True)
class GestureResult:
    events: list = field(default_factory=list)
    tilt: str = cfg.TILT_NONE
    face_found: bool = False
    calibrated: bool = False
    calibrating: bool = False
    calib_progress: float = 0.0
    calib_wait_s: float = 0.0
    armed: bool = False
    in_deadzone: bool = False
    dx: float = 0.0
    dy: float = 0.0
    roll_deg: float = 0.0
    neutral_px: Optional[tuple] = None
    dot_px: Optional[tuple] = None
    px_per_unit: float = 0.0


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class GestureEngine:
    def __init__(self, config=cfg):
        self.c = config
        self._check_config()
        self._neutral: Optional[Neutral] = None
        self._calibrating = False
        self._calib_t0: Optional[float] = None
        self._calib_samples: list[tuple[float, float, float, float]] = []
        self._armed = False
        self._rearm_count = 0
        self._tilt = self.c.TILT_NONE
        self._last_fire: dict[str, float] = {}
        self._last_any = -math.inf

    @property
    def calibrated(self) -> bool:
        return self._neutral is not None

    @property
    def calibrating(self) -> bool:
        return self._calibrating

    def start_calibration(self) -> None:
        self._calibrating = True
        self._calib_t0 = None
        self._calib_samples.clear()
        self._disarm()
        self._tilt = self.c.TILT_NONE
        log.info("Calibrating: sit neutral, look at the screen, hold still ...")

    def update(self, sample: "Optional[FaceSample]", now: float) -> GestureResult:
        res = GestureResult(calibrated=self.calibrated, calibrating=self._calibrating)

        if sample is None:
            self._on_face_lost()
            return res
        res.face_found = True

        nose_px, roll, scale = self._measure(sample)
        if scale < 1.0:
            self._on_face_lost()
            res.face_found = False
            return res

        if self._calibrating:
            return self._calibration_step(sample, roll, scale, now, res)
        if self._neutral is None:
            return res
        return self._detect(sample, nose_px, roll, now, res)

    def _check_config(self) -> None:
        c = self.c
        problems = []
        if c.TRIGGER_X <= c.DEADZONE_HALF_W:
            problems.append("TRIGGER_X must be larger than DEADZONE_HALF_W")
        if c.TRIGGER_UP <= c.DEADZONE_HALF_H or c.TRIGGER_DOWN <= c.DEADZONE_HALF_H:
            problems.append("TRIGGER_UP / TRIGGER_DOWN must be larger than DEADZONE_HALF_H")
        if c.TILT_RELEASE_DEG >= c.TILT_THRESHOLD_DEG:
            problems.append("TILT_RELEASE_DEG must be smaller than TILT_THRESHOLD_DEG")
        if c.SENSITIVITY <= 0:
            problems.append("SENSITIVITY must be > 0")
        if problems:
            raise ValueError("Invalid config.py: " + "; ".join(problems))

    def _disarm(self) -> None:
        self._armed = False
        self._rearm_count = 0

    def _on_face_lost(self) -> None:
        self._disarm()
        self._tilt = self.c.TILT_NONE
        self._calib_samples.clear()

    @staticmethod
    def _measure(s: "FaceSample"):
        wh = np.array([s.width, s.height], dtype=np.float32)
        nose_px = s.nose * wh
        face = (s.chin - s.forehead) * wh
        eyes = (s.eye_r - s.eye_l) * wh
        scale = float(np.hypot(face[0], face[1]))
        roll = math.degrees(math.atan2(float(eyes[1]), float(eyes[0])))
        return nose_px, roll, scale

    def _calibration_step(self, s, roll, scale, now, res: GestureResult) -> GestureResult:
        c = self.c
        if self._calib_t0 is None:
            self._calib_t0 = now
        wait = c.CALIBRATION_SETTLE_S - (now - self._calib_t0)
        if wait > 0:
            res.calib_wait_s = wait
            return res

        self._calib_samples.append((float(s.nose[0]), float(s.nose[1]), roll, scale))
        res.calib_progress = min(1.0, len(self._calib_samples) / c.CALIBRATION_FRAMES)
        if len(self._calib_samples) >= c.CALIBRATION_FRAMES:
            nx, ny, r, sc = np.median(np.array(self._calib_samples), axis=0)
            self._neutral = Neutral(np.array([nx, ny], dtype=np.float32), float(r), float(sc))
            self._calibrating = False
            self._disarm()
            res.calibrating, res.calibrated, res.calib_progress = False, True, 1.0
            log.info("Calibrated: roll=%.1f deg, face height=%.0f px", r, sc)
        return res

    def _detect(self, s, nose_px, roll, now, res: GestureResult) -> GestureResult:
        c, n = self.c, self._neutral
        wh = np.array([s.width, s.height], dtype=np.float32)
        n_px = n.nose * wh
        unit = n.scale_px

        rel_roll = _wrap_deg(roll - n.roll_deg)
        ox = (nose_px[0] - n_px[0]) / unit - c.TILT_CROSSTALK_COMP * math.sin(math.radians(rel_roll))
        oy = (nose_px[1] - n_px[1]) / unit

        ex = ox * c.SENSITIVITY * (-1.0 if c.INVERT_TURN else 1.0)
        ey = oy * c.SENSITIVITY
        roll_eff = rel_roll * (-1.0 if c.INVERT_TILT else 1.0)

        in_dz = abs(ex) <= c.DEADZONE_HALF_W and abs(ey) <= c.DEADZONE_HALF_H

        if in_dz:
            self._rearm_count += 1
            if not self._armed and self._rearm_count >= c.REARM_FRAMES:
                self._armed = True
        else:
            self._rearm_count = 0

        candidates = []
        if ex <= -c.TRIGGER_X:
            candidates.append((c.TURN_LEFT, -ex / c.TRIGGER_X))
        elif ex >= c.TRIGGER_X:
            candidates.append((c.TURN_RIGHT, ex / c.TRIGGER_X))
        if ey <= -c.TRIGGER_UP:
            # Give JUMP a slight priority boost when moving upward so it fires promptly
            candidates.append((c.JUMP, (-ey / c.TRIGGER_UP) * 1.15))
        elif ey >= c.TRIGGER_DOWN:
            candidates.append((c.CROUCH, ey / c.TRIGGER_DOWN))

        if self._armed and candidates:
            action = max(candidates, key=lambda t: t[1])[0]
            if self._cooldown_ok(action, now):
                res.events.append(action)
                self._last_fire[action] = self._last_any = now
                self._disarm()

        self._tilt = self._next_tilt(roll_eff)

        res.tilt = self._tilt
        res.armed = self._armed
        res.in_deadzone = in_dz
        res.dx, res.dy, res.roll_deg = ex, ey, roll_eff
        res.neutral_px = (float(n_px[0]), float(n_px[1]))
        res.dot_px = (float(n_px[0] + ox * unit), float(n_px[1] + oy * unit))
        res.px_per_unit = unit / c.SENSITIVITY
        return res

    def _cooldown_ok(self, action: str, now: float) -> bool:
        per_action = self.c.COOLDOWN_S.get(action, 0.0)
        return (now - self._last_fire.get(action, -math.inf) >= per_action
                and now - self._last_any >= self.c.GLOBAL_COOLDOWN_S)

    def _next_tilt(self, roll: float) -> str:
        c, cur = self.c, self._tilt
        on, off = c.TILT_THRESHOLD_DEG, c.TILT_RELEASE_DEG
        if cur == c.TILT_RIGHT:
            if roll <= -on:
                return c.TILT_LEFT
            return c.TILT_RIGHT if roll > off else c.TILT_NONE
        if cur == c.TILT_LEFT:
            if roll >= on:
                return c.TILT_RIGHT
            return c.TILT_LEFT if roll < -off else c.TILT_NONE
        if roll >= on:
            return c.TILT_RIGHT
        if roll <= -on:
            return c.TILT_LEFT
        return c.TILT_NONE