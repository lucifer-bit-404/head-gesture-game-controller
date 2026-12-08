"""
controller.py -- turns gesture names into key presses.

This is the ONLY module that touches the keyboard. It knows nothing about
cameras, landmarks or thresholds: it receives action names ("JUMP",
"TILT_LEFT" ...) and looks them up in config.KEY_BINDINGS / TILT_BINDINGS.

* Discrete actions -> a short tap, performed on a worker thread so the
  tracking loop never sleeps.
* Tilt              -> a key that is HELD while the state is active.
* Paused / dry-run  -> nothing is sent; what WOULD have been sent is logged,
  so you can tune thresholds against the HUD without typing into other windows.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional

from . import config as cfg

log = logging.getLogger("controller")


# ---------------------------------------------------------------------------
# Key-injection backends: key_down(name) / key_up(name)
# ---------------------------------------------------------------------------
class NullBackend:
    name = "dry-run"

    def key_down(self, key: str) -> None:
        pass

    def key_up(self, key: str) -> None:
        pass


class PyDirectInputBackend:
    """Windows SendInput with scancodes -- what most games/emulators listen to."""

    name = "pydirectinput"

    def __init__(self):
        import pydirectinput

        pydirectinput.PAUSE = 0          # default adds a sleep after every call
        pydirectinput.FAILSAFE = False   # no "mouse in corner" abort
        self._pdi = pydirectinput

    def key_down(self, key: str) -> None:
        self._pdi.keyDown(key)

    def key_up(self, key: str) -> None:
        self._pdi.keyUp(key)


class PynputBackend:
    """Cross-platform fallback."""

    name = "pynput"

    def __init__(self):
        from pynput.keyboard import Controller, Key

        self._kb = Controller()
        self._Key = Key

    def _resolve(self, key: str):
        if len(key) == 1:
            return key
        special = getattr(self._Key, key, None)
        if special is None:
            raise ValueError(f"pynput backend does not know the key name {key!r}")
        return special

    def key_down(self, key: str) -> None:
        self._kb.press(self._resolve(key))

    def key_up(self, key: str) -> None:
        self._kb.release(self._resolve(key))


def pick_backend(dry_run: bool = False):
    if dry_run:
        return NullBackend()
    for factory in (PyDirectInputBackend, PynputBackend):
        try:
            backend = factory()
            log.info("Key injection backend: %s", backend.name)
            return backend
        except Exception as exc:  # noqa: BLE001
            log.debug("%s unavailable: %s", factory.name, exc)
    log.warning("No key-injection library could be loaded -> running in DRY-RUN mode.")
    return NullBackend()


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------
class Controller:
    def __init__(self, backend=None, dry_run: bool = False, active: bool = True):
        self._backend = backend if backend is not None else pick_backend(dry_run)
        self.dry_run = isinstance(self._backend, NullBackend)
        self._active = active and not self.dry_run
        self._lock = threading.Lock()
        self._want_tilt = cfg.TILT_NONE        # what the engine asked for
        self._held_key: Optional[str] = None   # what is physically pressed now
        self._taps: "queue.Queue[Optional[str]]" = queue.Queue()
        self._worker = threading.Thread(target=self._tap_worker, name="key-tap", daemon=True)
        self._worker.start()

    # -- state ---------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        if active and self.dry_run:
            log.info("Dry-run backend: input injection cannot be enabled.")
            active = False
        with self._lock:
            self._active = active
            self._reconcile_locked()           # release on pause / re-press on resume
        log.info("Input injection %s", "ACTIVE" if active else "PAUSED (dry-run)")

    def toggle(self) -> bool:
        self.set_active(not self._active)
        return self._active

    # -- discrete actions ----------------------------------------------------
    def trigger(self, action: str) -> bool:
        """Tap the key bound to `action`. Returns True if a key was really sent."""
        key = cfg.KEY_BINDINGS.get(action)
        if key is None:
            log.warning("No key bound to action %s", action)
            return False
        if not self._active:
            log.info("[dry] %s -> %s", action, key)
            return False
        self._taps.put(key)                    # never blocks the tracking loop
        log.info("%s -> %s", action, key)
        return True

    def _tap_worker(self) -> None:
        while True:
            key = self._taps.get()
            if key is None:
                return
            try:
                self._backend.key_down(key)
                time.sleep(cfg.TAP_HOLD_S)
            except Exception as exc:  # noqa: BLE001
                log.error("Key tap failed: %s", exc)
            finally:
                try:
                    self._backend.key_up(key)
                except Exception:  # noqa: BLE001
                    pass

    # -- continuous tilt -------------------------------------------------------
    def set_tilt(self, state: str) -> None:
        """Hold the key for TILT_LEFT / TILT_RIGHT; release everything on NONE."""
        with self._lock:
            if state == self._want_tilt:
                return
            prev, self._want_tilt = self._want_tilt, state
            if state != cfg.TILT_NONE:
                log.info("%s%s -> hold %s", "" if self._active else "[dry] ", state,
                         cfg.TILT_BINDINGS.get(state))
            elif prev != cfg.TILT_NONE:
                log.debug("tilt released")
            self._reconcile_locked()

    def _reconcile_locked(self) -> None:
        """Make the physically held key match what we want (caller holds the lock)."""
        want = cfg.TILT_BINDINGS.get(self._want_tilt) if self._active else None
        if want == self._held_key:
            return
        try:
            if self._held_key is not None:
                self._backend.key_up(self._held_key)
            if want is not None:
                self._backend.key_down(want)
        except Exception as exc:  # noqa: BLE001
            log.error("Tilt key change failed: %s", exc)
        self._held_key = want

    # -- shutdown --------------------------------------------------------------
    def release_all(self) -> None:
        with self._lock:
            self._want_tilt = cfg.TILT_NONE
            self._reconcile_locked()

    def close(self) -> None:
        self.release_all()
        self._taps.put(None)
        self._worker.join(timeout=1.0)
