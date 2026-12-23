from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
_SIDE = 320


class SkySegmenter:
    def __init__(
        self,
        weights: str | Path,
        *,
        threshold: float = 0.5,
        providers: tuple[str, ...] | None = None,
    ) -> None:
        import onnxruntime as ort

        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"skyseg weights not found: {weights}")
        self.threshold = float(threshold)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        available = ort.get_available_providers()
        if providers is None:
            wanted = ("CUDAExecutionProvider", "CPUExecutionProvider")
        else:
            wanted = providers
        chosen = [p for p in wanted if p in available]
        if not chosen:
            raise RuntimeError(f"none of {wanted} available; onnxruntime has {available}")
        self.session = ort.InferenceSession(str(weights), sess_options=options, providers=chosen)
        self.providers = self.session.get_providers()
        self._name_in = self.session.get_inputs()[0].name
        self._name_out = self.session.get_outputs()[0].name
        self.frames_seen = 0
        self.total_latency_s = 0.0

    def score(self, image_rgb: np.ndarray) -> np.ndarray:
        import time

        import cv2

        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB, got {image_rgb.shape}")
        (height, width) = image_rgb.shape[:2]
        started = time.time()
        resized = cv2.resize(image_rgb, (_SIDE, _SIDE), interpolation=cv2.INTER_AREA)
        x = ((resized.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)
        raw = np.asarray(
            self.session.run([self._name_out], {self._name_in: x[None].astype(np.float32)})
        ).squeeze()
        full = cv2.resize(raw.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        span = float(full.max() - full.min())
        normalised = (full - full.min()) / max(span, 1e-06)
        self.frames_seen += 1
        self.total_latency_s += time.time() - started
        return normalised

    def mask(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.score(image_rgb) > self.threshold

    def summary(self) -> dict[str, Any]:
        return {
            "frames": self.frames_seen,
            "mean_latency_ms": 1000.0 * self.total_latency_s / self.frames_seen
            if self.frames_seen
            else 0.0,
            "providers": list(self.providers),
            "threshold": self.threshold,
        }
