"""
hud.py -- lightweight OpenCV overlay. Draws straight onto the frame it is given.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2

from . import config as cfg
from .gestures import GestureResult

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
GREY = (150, 150, 150)
GREEN = (90, 220, 110)
AMBER = (0, 190, 255)
RED = (70, 70, 240)
CYAN = (255, 210, 0)


@dataclass
class HudStatus:
    fps: float = 0.0
    latency_ms: float = 0.0
    active: bool = True
    dry_run_backend: bool = False
    last_action: str = ""
    last_action_time: float = -1e9


def _text(img, s, org, scale=0.5, color=WHITE, thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def _panel(img, x1, y1, x2, y2, alpha=0.5):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    roi = img[y1:y2, x1:x2]
    if roi.size:
        cv2.convertScaleAbs(roi, dst=roi, alpha=1.0 - alpha)


class HUD:
    def draw(self, img, g: GestureResult, st: HudStatus, sample=None, now: float = 0.0):
        h, w = img.shape[:2]

        if sample is not None and cfg.HUD_SHOW_LANDMARKS:
            self._landmarks(img, sample)
        if g.calibrated and not g.calibrating and g.neutral_px is not None:
            self._boxes_and_dot(img, g)
        elif g.face_found and sample is not None and g.calibrating:
            cv2.circle(img, (int(sample.nose[0] * w), int(sample.nose[1] * h)), 5, WHITE, -1)

        self._status_panel(img, g, st)
        self._badge(img, g, st, now)
        self._tilt_dial(img, g)
        self._center_message(img, g)
        hint = "C calibrate   P pause   Q quit"
        if cfg.GLOBAL_HOTKEYS_ENABLED:
            k = cfg.GLOBAL_HOTKEYS
            hint += f"   (global: {k['calibrate']} / {k['pause']} / {k['quit']})"
        _text(img, hint, (8, h - 10), 0.4, GREY)

    def _landmarks(self, img, s):
        h, w = img.shape[:2]
        pts = {k: (int(getattr(s, k)[0] * w), int(getattr(s, k)[1] * h))
               for k in ("forehead", "chin", "eye_l", "eye_r")}
        cv2.line(img, pts["eye_l"], pts["eye_r"], GREY, 1, cv2.LINE_AA)
        cv2.line(img, pts["forehead"], pts["chin"], GREY, 1, cv2.LINE_AA)
        for p in pts.values():
            cv2.circle(img, p, 3, CYAN, -1, cv2.LINE_AA)

    def _boxes_and_dot(self, img, g: GestureResult):
        c = cfg
        nx, ny = g.neutral_px
        k = g.px_per_unit
        cv2.rectangle(img,
                      (int(nx - c.TRIGGER_X * k), int(ny - c.TRIGGER_UP * k)),
                      (int(nx + c.TRIGGER_X * k), int(ny + c.TRIGGER_DOWN * k)),
                      AMBER, 1, cv2.LINE_AA)
        dz_col = GREEN if g.armed else GREY
        cv2.rectangle(img,
                      (int(nx - c.DEADZONE_HALF_W * k), int(ny - c.DEADZONE_HALF_H * k)),
                      (int(nx + c.DEADZONE_HALF_W * k), int(ny + c.DEADZONE_HALF_H * k)),
                      dz_col, 2, cv2.LINE_AA)
        cv2.drawMarker(img, (int(nx), int(ny)), GREY, cv2.MARKER_CROSS, 14, 2)
        dx, dy = g.dot_px
        dot_col = GREEN if g.armed else AMBER
        cv2.line(img, (int(nx), int(ny)), (int(dx), int(dy)), dot_col, 1, cv2.LINE_AA)
        cv2.circle(img, (int(dx), int(dy)), 7, dot_col, -1, cv2.LINE_AA)
        cv2.circle(img, (int(dx), int(dy)), 8, (0, 0, 0), 1, cv2.LINE_AA)

    def _status_panel(self, img, g, st: HudStatus):
        _panel(img, 6, 6, 232, 92)
        if st.active:
            _text(img, "ACTIVE", (14, 28), 0.65, GREEN, 2)
        else:
            label = "PAUSED (dry-run)" if not st.dry_run_backend else "DRY-RUN (no injector)"
            _text(img, label, (14, 28), 0.6, RED, 2)
        _text(img, f"FPS {st.fps:5.1f}   lat {st.latency_ms:4.1f} ms", (14, 48), 0.5)
        if g.calibrating:
            cal, col = "CALIBRATING...", AMBER
        elif g.calibrated:
            cal, col = "CALIBRATED", GREEN
        else:
            cal, col = "NOT CALIBRATED (press C)", RED
        _text(img, cal, (14, 68), 0.5, col)
        _text(img, f"dx {g.dx:+.2f}  dy {g.dy:+.2f}  roll {g.roll_deg:+5.1f}", (14, 86), 0.42, GREY)

    def _badge(self, img, g, st: HudStatus, now: float):
        h, w = img.shape[:2]
        age = now - st.last_action_time
        if st.last_action and age < cfg.HUD_BADGE_SECONDS:
            col = GREEN if st.active else AMBER
            text = st.last_action + ("" if st.active else "  (dry)")
            size = cv2.getTextSize(text, FONT, 0.9, 2)[0]
            x = (w - size[0]) // 2
            _panel(img, x - 12, 12, x + size[0] + 12, 52, 0.55)
            _text(img, text, (x, 42), 0.9, col, 2)
        if g.tilt != cfg.TILT_NONE:
            key = cfg.TILT_BINDINGS.get(g.tilt, "?").upper()
            text = f"HOLD {key}" + ("" if st.active else " (dry)")
            size = cv2.getTextSize(text, FONT, 0.7, 2)[0]
            x = (w - size[0]) // 2
            _text(img, text, (x, 76), 0.7, CYAN if st.active else AMBER, 2)

    def _tilt_dial(self, img, g: GestureResult):
        h, w = img.shape[:2]
        cx, cy, r = w - 62, h - 62, 42
        _panel(img, cx - r - 14, cy - r - 12, cx + r + 14, cy + r + 18, 0.4)
        cv2.circle(img, (cx, cy), r, GREY, 1, cv2.LINE_AA)
        on = cfg.TILT_THRESHOLD_DEG
        for end in (1, -1):
            for sgn in (1, -1):
                a = math.radians(sgn * on)
                p1 = (int(cx + end * 0.8 * r * math.cos(a)), int(cy + end * 0.8 * r * math.sin(a)))
                p2 = (int(cx + end * 1.1 * r * math.cos(a)), int(cy + end * 1.1 * r * math.sin(a)))
                cv2.line(img, p1, p2, AMBER, 1, cv2.LINE_AA)
        a = math.radians(g.roll_deg)
        col = CYAN if g.tilt != cfg.TILT_NONE else GREEN
        p1 = (int(cx - r * math.cos(a)), int(cy - r * math.sin(a)))
        p2 = (int(cx + r * math.cos(a)), int(cy + r * math.sin(a)))
        cv2.line(img, p1, p2, col, 3, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 3, WHITE, -1)
        left_key = cfg.TILT_BINDINGS.get(cfg.TILT_LEFT, "").upper()
        right_key = cfg.TILT_BINDINGS.get(cfg.TILT_RIGHT, "").upper()
        _text(img, left_key, (cx - r - 12, cy + r + 14), 0.45, GREY)
        _text(img, right_key, (cx + r + 2, cy + r + 14), 0.45, GREY)
        _text(img, f"{g.roll_deg:+.0f} deg", (cx - 22, cy - r - 2), 0.42, WHITE)

    def _center_message(self, img, g: GestureResult):
        h, w = img.shape[:2]
        if not g.face_found:
            msg, col = "NO FACE - keys released", RED
        elif g.calibrating:
            if g.calib_wait_s > 0:
                msg, col = f"Get ready... {g.calib_wait_s:.1f}s", AMBER
            else:
                msg, col = f"Hold still... {int(g.calib_progress * 100)}%", AMBER
        elif not g.calibrated:
            msg, col = "Press C to calibrate", AMBER
        else:
            return
        size = cv2.getTextSize(msg, FONT, 0.8, 2)[0]
        x, y = (w - size[0]) // 2, h // 2
        _panel(img, x - 14, y - size[1] - 12, x + size[0] + 14, y + 14, 0.55)
        _text(img, msg, (x, y), 0.8, col, 2)
        if g.calibrating and g.calib_wait_s <= 0:
            bw = size[0]
            cv2.rectangle(img, (x, y + 22), (x + bw, y + 30), GREY, 1)
            cv2.rectangle(img, (x, y + 22), (x + int(bw * g.calib_progress), y + 30), AMBER, -1)