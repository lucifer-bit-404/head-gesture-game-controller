"""
config.py -- every tunable knob for the Head-Gesture Game Controller.

Edit values here; nothing else in the project needs to change.

UNITS
-----
Head offsets are measured in FACE HEIGHTS: 1.0 == the forehead-to-chin distance
captured during calibration. That keeps thresholds independent of webcam
resolution and of how far you sit from the camera.
Rule of thumb for an adult: 0.10 face-heights is roughly 2 cm of nose movement.

AXES (after the view is mirrored, as it is by default)
------------------------------------------------------
    nose moves LEFT  / RIGHT  -> TURN_LEFT / TURN_RIGHT
    nose moves UP    / DOWN   -> JUMP      / CROUCH
    head rolls (ear to shoulder) LEFT / RIGHT -> hold TILT_LEFT / TILT_RIGHT keys
"""
from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent      # head_gesture_controller/
MODELS_DIR = ROOT_DIR / "models"

# ---------------------------------------------------------------------------
# 1. Action names (shared vocabulary -- change the KEYS below, not these)
# ---------------------------------------------------------------------------
JUMP = "JUMP"
CROUCH = "CROUCH"
TURN_LEFT = "TURN_LEFT"
TURN_RIGHT = "TURN_RIGHT"
TILT_LEFT = "TILT_LEFT"
TILT_RIGHT = "TILT_RIGHT"
TILT_NONE = "NONE"

# ---------------------------------------------------------------------------
# 2. Key bindings (pydirectinput / pynput key names)
# ---------------------------------------------------------------------------
KEY_BINDINGS = {          # discrete: one tap per gesture
    JUMP: "up",
    CROUCH: "down",
    TURN_LEFT: "left",
    TURN_RIGHT: "right",
}
TILT_BINDINGS = {         # continuous: held while the head is tilted
    TILT_LEFT: "a",
    TILT_RIGHT: "d",
}
TAP_HOLD_S = 0.05         # slightly longer tap so fast games like Subway Surfers never miss it

# ---------------------------------------------------------------------------
# 3. Camera
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0          # 0 = default webcam; try 1, 2 ... for others
FRAME_WIDTH = 640         # 640x480 is plenty for head tracking and is the fastest
FRAME_HEIGHT = 480
CAMERA_FPS = 60           # requested; the camera gives what it can (many cap at 30)
USE_MJPG = True           # MJPG mode lets most webcams run 60 FPS instead of 30
MIRROR_VIEW = True        # mirror the image like a real mirror (recommended)

# ---------------------------------------------------------------------------
# 4. Tracking (MediaPipe)
# ---------------------------------------------------------------------------
MP_BACKEND = "auto"
MODEL_PATH = MODELS_DIR / "face_landmarker.task"        # auto-downloaded on first run
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MIN_DETECTION_CONFIDENCE = 0.3
MIN_TRACKING_CONFIDENCE = 0.3
FAST_MOVE_GRACE_FRAMES = 2    # brief grace on rapid motion so tracking doesn't flicker out

# EMA smoothing of the landmarks: smoothed = old + alpha * (new - old)
# Higher alpha = faster response, less delay on quick head snaps
EMA_ALPHA = 0.85

# MediaPipe face-mesh landmark indices
LM_NOSE_TIP = 1
LM_FOREHEAD = 10
LM_CHIN = 152
LM_EYE_R_OUTER = 33
LM_EYE_L_OUTER = 263

# ---------------------------------------------------------------------------
# 5. Calibration
# ---------------------------------------------------------------------------
AUTO_CALIBRATE_ON_START = True
CALIBRATION_SETTLE_S = 1.0    # "get ready" pause before sampling starts
CALIBRATION_FRAMES = 25       # valid frames averaged (median) into the neutral pose

# ---------------------------------------------------------------------------
# 6. Discrete gestures: JUMP / CROUCH / TURN_LEFT / TURN_RIGHT
# ---------------------------------------------------------------------------
SENSITIVITY = 1.25            # >1 makes gestures trigger faster with less head travel

# Larger neutral deadzone so returning after wide head turns is easy
DEADZONE_HALF_W = 0.13
DEADZONE_HALF_H = 0.13

# Distance from neutral at which a gesture fires. Must be > deadzone.
TRIGGER_X = 0.22              # left / right
TRIGGER_UP = 0.16             # jump (responsive for Subway Surfers)
TRIGGER_DOWN = 0.18           # crouch

REARM_FRAMES = 1              # consecutive in-deadzone frames needed to re-arm
COOLDOWN_S = {                # minimum seconds between two firings of the same action
    JUMP: 0.12,
    CROUCH: 0.14,
    TURN_LEFT: 0.10,
    TURN_RIGHT: 0.10,
}
GLOBAL_COOLDOWN_S = 0.04      # minimum seconds between ANY two discrete actions

INVERT_TURN = False           # swap TURN_LEFT <-> TURN_RIGHT if it feels backwards

# ---------------------------------------------------------------------------
# 7. Continuous head roll / tilt (hold A / D)
# ---------------------------------------------------------------------------
TILT_THRESHOLD_DEG = 14.0     # roll beyond this engages the held key
TILT_RELEASE_DEG = 8.0        # roll must drop below this to release (hysteresis)
INVERT_TILT = False           # swap TILT_LEFT <-> TILT_RIGHT if it feels backwards
TILT_CROSSTALK_COMP = 0.55

# ---------------------------------------------------------------------------
# 8. App / hotkeys / HUD
# ---------------------------------------------------------------------------
START_PAUSED = False

GLOBAL_HOTKEYS_ENABLED = True
GLOBAL_HOTKEYS = {
    "calibrate": "<f8>",
    "pause": "<f9>",
    "quit": "<f10>",
}

WINDOW_NAME = "Head Gesture Controller"
HUD_ALWAYS_ON_TOP = True
HUD_SHOW_LANDMARKS = True
HUD_BADGE_SECONDS = 0.8

LOG_LEVEL = "INFO"