"""
main.py -- Head-Gesture Game Controller entry point.

    python main.py                 # normal use
    python main.py --dry-run       # never send keys (just watch the HUD / console)
    python main.py --paused        # start paused; press P to go live

Pipeline per frame (kept in this order so key presses go out BEFORE any drawing):
    camera thread -> mirror -> FaceTracker -> GestureEngine -> Controller -> HUD
"""
from __future__ import annotations

import argparse
import logging
import queue
import sys
import time

import cv2

from src import config as cfg
from src.controller import Controller
from src.gestures import GestureEngine
from src.hud import HUD, HudStatus
from src.tracker import FaceTracker, WebcamStream

log = logging.getLogger("main")


# ---------------------------------------------------------------------------
# Global hotkeys (work while the GAME has focus, unlike cv2.waitKey)
# ---------------------------------------------------------------------------
class GlobalHotkeys:
    def __init__(self, commands: "queue.SimpleQueue[str]"):
        self._commands = commands
        self._listener = None

    def start(self) -> None:
        try:
            from pynput import keyboard

            def push(cmd):
                return lambda: self._commands.put(cmd)

            self._listener = keyboard.GlobalHotKeys(
                {combo: push(cmd) for cmd, combo in cfg.GLOBAL_HOTKEYS.items()}
            )
            self._listener.daemon = True
            self._listener.start()
            log.info("Global hotkeys: %s", ", ".join(f"{c}={k}" for c, k in cfg.GLOBAL_HOTKEYS.items()))
        except Exception as exc:  # noqa: BLE001
            log.warning("Global hotkeys unavailable (%s). Use C / P / Q in the HUD window.", exc)

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Head-gesture game controller")
    p.add_argument("--camera", type=int, default=None, help="camera index (default: config.CAMERA_INDEX)")
    p.add_argument("--dry-run", action="store_true", help="never inject keys")
    p.add_argument("--paused", action="store_true", help="start paused (dry-run until you press P)")
    p.add_argument("--backend", choices=["auto", "tasks", "solutions"], default=None,
                   help="MediaPipe backend (default: config.MP_BACKEND)")
    p.add_argument("--no-global-hotkeys", action="store_true", help="only use hotkeys in the HUD window")
    p.add_argument("--log-level", default=None, help="DEBUG / INFO / WARNING")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, (args.log_level or cfg.LOG_LEVEL).upper(), logging.INFO),
        format="%(asctime)s.%(msecs)03d %(name)-10s %(message)s",
        datefmt="%H:%M:%S",
    )

    # Fail fast, with a readable message, if tracking or the camera cannot start.
    try:
        tracker = FaceTracker(backend=args.backend)
        stream = WebcamStream(index=args.camera).start()
    except Exception as exc:  # noqa: BLE001
        log.error("%s", exc)
        return 1

    controller = Controller(dry_run=args.dry_run, active=not (args.paused or cfg.START_PAUSED))
    engine = GestureEngine()
    hud = HUD()
    status = HudStatus(active=controller.active, dry_run_backend=controller.dry_run)
    if cfg.AUTO_CALIBRATE_ON_START:
        engine.start_calibration()

    commands: "queue.SimpleQueue[str]" = queue.SimpleQueue()
    hotkeys = GlobalHotkeys(commands)
    if cfg.GLOBAL_HOTKEYS_ENABLED and not args.no_global_hotkeys:
        hotkeys.start()

    win = cfg.WINDOW_NAME
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    if cfg.HUD_ALWAYS_ON_TOP:
        try:
            cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
        except cv2.error:
            pass

    log.info("Running. C = recalibrate, P = pause/resume, Q = quit.")
    seq, fps, last_t, shown = 0, 0.0, time.perf_counter(), False
    try:
        while True:
            frame, seq, t_cap = stream.read(seq, timeout=0.2)
            if stream.failed:
                log.error("Camera stopped delivering frames.")
                break

            if frame is not None:
                if cfg.MIRROR_VIEW:
                    frame = cv2.flip(frame, 1)          # new array; camera thread's copy untouched
                sample = tracker.process(frame, t_cap)
                now = time.perf_counter()
                result = engine.update(sample, now)

                # ---- inject keys first, draw later: lowest possible latency ----
                controller.set_tilt(result.tilt)        # released instantly on face loss
                for action in result.events:
                    controller.trigger(action)
                    status.last_action, status.last_action_time = action, now
                status.latency_ms = (time.perf_counter() - t_cap) * 1000.0

                dt = now - last_t
                last_t = now
                if dt > 0:
                    fps = 1.0 / dt if fps == 0.0 else 0.9 * fps + 0.1 / dt
                status.fps, status.active = fps, controller.active

                hud.draw(frame, result, status, sample, now)
                cv2.imshow(win, frame)
                shown = True

            # ---- keyboard: HUD-window hotkeys + global hotkeys share one queue ----
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("c"), ord("C")):
                commands.put("calibrate")
            elif key in (ord("p"), ord("P")):
                commands.put("pause")
            elif key in (ord("q"), ord("Q"), 27):
                commands.put("quit")

            quit_now = False
            while True:
                try:
                    cmd = commands.get_nowait()
                except queue.Empty:
                    break
                if cmd == "calibrate":
                    engine.start_calibration()
                elif cmd == "pause":
                    status.active = controller.toggle()
                elif cmd == "quit":
                    quit_now = True
            if quit_now:
                break
            if shown and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break                                    # window closed with the X button
    except KeyboardInterrupt:
        pass
    finally:
        log.info("Shutting down ...")
        controller.close()                               # releases any held tilt key
        hotkeys.stop()
        stream.stop()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
