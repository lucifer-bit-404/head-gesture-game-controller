# Head-Gesture Game Controller

Play endless runners (Temple Run, Subway Surfers, ...) in a browser or an Android
emulator by moving your head. The webcam tracks your face with MediaPipe, a small
state machine turns head motion into gestures, and gestures become key presses.

| Head movement                    | Key sent                   | Type                      |
|----------------------------------|----------------------------|---------------------------|
| Move/turn head **up**            | `up`    (JUMP)             | one tap                   |
| Move/nod head **down**           | `down`  (CROUCH)           | one tap                   |
| Move/turn head **left**          | `left`  (TURN_LEFT)        | one tap                   |
| Move/turn head **right**         | `right` (TURN_RIGHT)       | one tap                   |
| Tilt head (ear to shoulder) left / right | hold `a` / hold `d` | held while tilted, released on return to neutral |

Left/right are as seen in the mirrored preview: move your head toward *your* left and
the dot moves left on screen.

---

## 1. Setup

Requires **Python 3.10+** (3.10 to 3.12 are the safest choice for MediaPipe wheels) and a webcam.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python main.py
```

* First run downloads the ~4 MB `face_landmarker.task` model into the `models/` folder. If you
  are offline, download it from the URL in `src/config.py` (`MODEL_URL`) and save it as
  `models/face_landmarker.task`.
* Sit in a well-lit spot facing the camera, look at the screen, and hold still while
  it calibrates (about 2 seconds).
* Then **click your game window** so it has keyboard focus. Keep the HUD window visible
  (it is always-on-top by default) to see what the tracker sees.

### Controls

| Key (HUD window) | Global hotkey (works while the game has focus) | Action |
|------------------|------------------------------------------------|--------|
| `C` | `F8`  | Recalibrate neutral pose |
| `P` | `F9`  | Pause / resume key injection |
| `Q` (or `Esc`) | `F10` | Quit |

While **paused**, tracking and the HUD keep running and the console prints what *would*
have been sent (`[dry] JUMP -> up`). That is the safest way to tune thresholds.
Command line: `--dry-run` (never send keys), `--paused` (start paused), `--camera N`,
`--backend auto|tasks|solutions`, `--no-global-hotkeys`, `--log-level DEBUG`.

---

## 2. Project layout

```
head_gesture_controller/
├── main.py              <- run this:  python main.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/                 <- all the logic
│   ├── __init__.py
│   ├── config.py        <- every threshold / key binding / hotkey
│   ├── tracker.py       <- camera thread + MediaPipe + EMA smoothing
│   ├── gestures.py      <- calibration, deadzone re-arm, tilt
│   ├── controller.py    <- key injection (pydirectinput / pynput)
│   └── hud.py           <- OpenCV overlay
├── models/              <- face_landmarker.task is downloaded here on first run
│   └── .gitkeep
└── tests/
    ├── __init__.py
    └── test_logic.py    <- camera-free tests
```

Inside `src/` the modules import each other with relative imports
(`from . import config`); `main.py` and the tests import them as `from src import ...`.
Always start the program from the project root folder (the one containing `main.py`).

## 3. How it works

```
 webcam thread --> FaceTracker --> GestureEngine --> Controller --> keys
 (newest frame     (MediaPipe +     (calibration,      (pydirectinput /
  only)             EMA smoothing)   deadzone, tilt)     pynput)
                                          |
                                          +--> HUD (OpenCV overlay)
```

| File | Responsibility | Knows about |
|------|----------------|-------------|
| `src/config.py` | every threshold, key binding, hotkey | nothing |
| `src/tracker.py` | threaded camera reader, MediaPipe wrapper, EMA filter -> `FaceSample` | OpenCV, MediaPipe |
| `src/gestures.py` | calibration, deadzone/re-arm state machine, tilt hysteresis | numbers only |
| `src/controller.py` | key injection, tap worker thread, held tilt keys, dry-run | keyboard only |
| `src/hud.py` | overlay drawing | OpenCV |
| `main.py` | loop, FPS, hotkeys, wiring | everything |

`gestures.py` never imports OpenCV, MediaPipe or a keyboard library, and
`controller.py` never sees a landmark. You can swap either side independently.

**Gesture rules**

1. **Calibration** takes the median nose position, roll angle and face size over ~30 frames.
   All offsets are measured in *face heights* (forehead-to-chin), so thresholds do not
   depend on how far you sit.
2. **Fire once, then re-arm in the deadzone.** Crossing a trigger line fires the action
   and disarms the engine. It re-arms only after the nose is back inside the neutral
   deadzone box. A head swinging back through the middle after a JUMP cannot fire a
   CROUCH. If two directions are crossed at once, the dominant axis wins.
3. **Tilt** is the eye-line roll relative to neutral. It engages beyond
   `TILT_THRESHOLD_DEG` and releases below `TILT_RELEASE_DEG` (hysteresis).
4. **Face lost** -> held keys are released in the same frame, and discrete gestures stay
   disarmed until the head is back in the deadzone.

**HUD**: amber box = where a gesture fires; grey/green box = neutral deadzone (green =
armed); the dot is your smoothed nose (green = armed, amber = waiting to return to
neutral); the dial shows roll with ticks at the tilt threshold. Top-left: ACTIVE/PAUSED,
FPS, capture-to-keypress latency, calibration state. Top-centre: the last gesture.

---

## 4. Tuning (all in `src/config.py`)

| Symptom | Try |
|---------|-----|
| Gestures fire by accident | Raise `TRIGGER_X` / `TRIGGER_UP` / `TRIGGER_DOWN`, or lower `SENSITIVITY` |
| You have to move too far | Lower the triggers, or raise `SENSITIVITY` |
| A gesture is sometimes ignored right after another | Your head is not fully returning to centre: shrink the deadzone box or recalibrate (`C`) |
| Double triggers / rebounds | Widen `DEADZONE_HALF_*`, set `REARM_FRAMES = 2`, raise `COOLDOWN_S` |
| Nose dot is jittery | Lower `EMA_ALPHA` (0.4-0.5) |
| Feels laggy | Raise `EMA_ALPHA` (0.7-0.9); check the `lat` readout in the HUD |
| Tilting also fires a turn | Raise `TILT_CROSSTALK_COMP` (try 0.7) |
| A real turn is swallowed while tilted | Lower `TILT_CROSSTALK_COMP` (try 0.3) |
| Tilt chatters on and off | Widen the gap between `TILT_THRESHOLD_DEG` and `TILT_RELEASE_DEG` |
| Left/right feel reversed | `INVERT_TURN` / `INVERT_TILT` |
| Emulator misses taps | Raise `TAP_HOLD_S` (0.05) |

Performance: the camera runs at 640x480 with MJPG on its own thread and only the newest
frame is processed. Low FPS is nearly always the webcam: dim rooms force long exposures
and 15-30 FPS, so add light. Close other apps that use the camera.

Mirrored view: with `MIRROR_VIEW = True` (default) left/right are intuitive. Keep it on.

---

## 5. Game setup notes

* **Browser games**: click inside the game page first. Arrow keys drive most runners.
* **Android emulators** (BlueStacks, LDPlayer, ...): map the keys in the emulator's
  keymapping editor, e.g. arrow keys to swipe directions and `A`/`D` to tilt.
* **Run as the same user level as the game.** If the game or emulator is started as
  Administrator, start this program from an Administrator terminal too, otherwise Windows
  silently drops injected keys.
* `pydirectinput` (scancode input, Windows) is used when available; `pynput` is the
  fallback (also macOS/Linux). If neither loads, the app runs in dry-run mode.

## 6. Troubleshooting

* **Camera will not open**: close other camera apps; try `--camera 1`.
* **`cv2` import or window errors**: `mediapipe` can pull in `opencv-contrib-python`, which
  clashes with `opencv-python`. Fix: `pip uninstall -y opencv-python opencv-contrib-python`,
  then `pip install opencv-python`.
* **Model download fails**: see the setup note above (manual download).
* **No hotkeys while gaming**: global hotkeys need `pynput`; on macOS grant Accessibility
  permission. Otherwise use `C` / `P` / `Q` in the HUD window.

## 7. Tests

`python -m unittest discover -v` (from the project root) runs camera-free, keyboard-free tests of the gesture engine
(re-arm logic, rebound prevention, tilt hysteresis, face loss, cooldowns, tilt crosstalk)
and the controller (taps, held keys, pause/resume).
