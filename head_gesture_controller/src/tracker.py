"""
tracker.py -- webcam capture thread + MediaPipe face-landmark wrapper.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import config as cfg

log = logging.getLogger("tracker")


@dataclass(slots=True)
class FaceSample:
    """Smoothed landmarks in normalised image coordinates (0..1, y points down)."""

    nose: np.ndarray
    forehead: np.ndarray
    chin: np.ndarray
    eye_l: np.ndarray
    eye_r: np.ndarray
    width: int
    height: int
    timestamp: float


class EMAFilter:
    """Exponential moving average over a numpy array: s += alpha * (x - s)."""

    def __init__(self, alpha: float):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("EMA alpha must be in (0, 1]")
        self.alpha = alpha
        self._state: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._state = None

    def update(self, x: np.ndarray) -> np.ndarray:
        if self._state is None:
            self._state = x.astype(np.float32, copy=True)
        else:
            self._state += self.alpha * (x - self._state)
        return self._state.copy()


def _fourcc(code: str) -> int:
    if hasattr(cv2.VideoWriter, "fourcc"):
        return cv2.VideoWriter.fourcc(*code)
    return cv2.VideoWriter_fourcc(*code)


class WebcamStream:
    def __init__(self, index=None, width=None, height=None, fps=None, mjpg=None):
        index = cfg.CAMERA_INDEX if index is None else index
        width = width or cfg.FRAME_WIDTH
        height = height or cfg.FRAME_HEIGHT
        fps = fps or cfg.CAMERA_FPS
        mjpg = cfg.USE_MJPG if mjpg is None else mjpg

        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, api)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {index}. Close other apps that use the "
                "webcam, or try another CAMERA_INDEX in config.py (or --camera N)."
            )
        if mjpg:
            self._cap.set(cv2.CAP_PROP_FOURCC, _fourcc("MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        log.info(
            "Camera %s opened at %dx%d @ %.0f FPS (requested %dx%d @ %d)",
            index,
            self._cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            self._cap.get(cv2.CAP_PROP_FPS),
            width, height, fps,
        )

        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._t_capture = 0.0
        self._seq = 0
        self._stop = False
        self.failed = False
        self._thread = threading.Thread(target=self._run, name="webcam", daemon=True)

    def start(self) -> "WebcamStream":
        self._thread.start()
        return self

    def _run(self) -> None:
        misses = 0
        while not self._stop:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                misses += 1
                if misses > 200:
                    self.failed = True
                    with self._cond:
                        self._cond.notify_all()
                    return
                time.sleep(0.005)
                continue
            misses = 0
            t = time.perf_counter()
            with self._cond:
                self._frame, self._t_capture = frame, t
                self._seq += 1
                self._cond.notify_all()

    def read(self, last_seq: int, timeout: float = 0.2):
        with self._cond:
            self._cond.wait_for(
                lambda: self._seq != last_seq or self.failed or self._stop, timeout
            )
            if self._seq == last_seq:
                return None, last_seq, 0.0
            return self._frame, self._seq, self._t_capture

    def stop(self) -> None:
        self._stop = True
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        self._cap.release()


def _ensure_model(path: Path, url: str) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading the face landmark model (~4 MB, first run only) ...")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url} ({exc}). Download it manually and save it as {path}"
        ) from exc
    return path


class _TasksBackend:
    name = "tasks"

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        model = _ensure_model(Path(cfg.MODEL_PATH), cfg.MODEL_URL)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=cfg.MIN_DETECTION_CONFIDENCE,
            min_face_presence_confidence=cfg.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cfg.MIN_TRACKING_CONFIDENCE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = 0

    def detect(self, rgb: np.ndarray, t_capture: float):
        ts = int(t_capture * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts)
        return result.face_landmarks[0] if result.face_landmarks else None

    def close(self) -> None:
        self._landmarker.close()


class _SolutionsBackend:
    name = "solutions"

    def __init__(self):
        import mediapipe as mp

        if not hasattr(mp, "solutions"):
            raise RuntimeError("this mediapipe build has no legacy mp.solutions API")
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=cfg.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cfg.MIN_TRACKING_CONFIDENCE,
        )

    def detect(self, rgb: np.ndarray, t_capture: float):
        rgb.flags.writeable = False
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        return result.multi_face_landmarks[0].landmark

    def close(self) -> None:
        self._mesh.close()


def _make_backend(name: str):
    order = {
        "auto": [_TasksBackend, _SolutionsBackend],
        "tasks": [_TasksBackend],
        "solutions": [_SolutionsBackend],
    }.get(name)
    if order is None:
        raise ValueError(f"MP_BACKEND must be 'auto', 'tasks' or 'solutions', got {name!r}")
    errors = []
    for factory in order:
        try:
            backend = factory()
            log.info("MediaPipe backend: %s", backend.name)
            return backend
        except Exception as exc:
            errors.append(f"{factory.name}: {exc}")
    raise RuntimeError("Could not start MediaPipe face tracking -> " + " | ".join(errors))


class FaceTracker:
    """frame (BGR) -> smoothed FaceSample, or None if no usable face."""

    def __init__(self, backend: Optional[str] = None, backend_obj=None):
        self._backend = backend_obj or _make_backend(backend or cfg.MP_BACKEND)
        self._ema = EMAFilter(cfg.EMA_ALPHA)
        self._ids = [
            cfg.LM_NOSE_TIP, cfg.LM_FOREHEAD, cfg.LM_CHIN,
            cfg.LM_EYE_R_OUTER, cfg.LM_EYE_L_OUTER,
        ]
        self._grace_left = 0
        self._last_sample: Optional[FaceSample] = None

    def process(self, frame_bgr: np.ndarray, t_capture: float) -> Optional[FaceSample]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        landmarks = self._backend.detect(rgb, t_capture)

        if landmarks is None:
            if self._last_sample is not None and self._grace_left > 0:
                self._grace_left -= 1
                return FaceSample(
                    nose=self._last_sample.nose.copy(),
                    forehead=self._last_sample.forehead.copy(),
                    chin=self._last_sample.chin.copy(),
                    eye_l=self._last_sample.eye_l.copy(),
                    eye_r=self._last_sample.eye_r.copy(),
                    width=w,
                    height=h,
                    timestamp=t_capture,
                )
            self._ema.reset()
            self._last_sample = None
            return None

        pts = np.array([(landmarks[i].x, landmarks[i].y) for i in self._ids], dtype=np.float32)
        nose = pts[0]
        if not (0.0 <= nose[0] <= 1.0 and 0.0 <= nose[1] <= 1.0):
            self._ema.reset()
            self._last_sample = None
            self._grace_left = 0
            return None

        s = self._ema.update(pts)
        eye_l, eye_r = (s[3], s[4]) if s[3][0] <= s[4][0] else (s[4], s[3])
        sample = FaceSample(
            nose=s[0], forehead=s[1], chin=s[2],
            eye_l=eye_l, eye_r=eye_r,
            width=w, height=h, timestamp=t_capture,
        )
        self._last_sample = sample
        self._grace_left = getattr(cfg, "FAST_MOVE_GRACE_FRAMES", 2)
        return sample

    def close(self) -> None:
        self._backend.close()
