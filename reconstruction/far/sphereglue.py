from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


class _SiftCache:
    def __init__(self, capacity: int = 64) -> None:
        from collections import OrderedDict

        self.capacity = int(capacity)
        self._entries: "OrderedDict[bytes, tuple]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def detect(self, sift, gray):
        import hashlib

        key = hashlib.blake2b(gray.tobytes(), digest_size=16).digest() + bytes(
            str(gray.shape), "ascii"
        )
        cached = self._entries.get(key)
        if cached is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            return cached
        self.misses += 1
        result = sift.detectAndCompute(gray, None)
        self._entries[key] = result
        if len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
        return result


class SphereGlueMatcher:
    def __init__(
        self,
        source_root: str | Path,
        *,
        weights: str | Path | None = None,
        device: torch.device | str = "cuda:0",
        max_features: int = 2048,
        knn: int = 20,
        match_threshold: float = 0.2,
    ) -> None:
        import cv2

        root = Path(source_root).resolve()
        if not (root / "model").is_dir():
            raise FileNotFoundError(f"SphereGlue source root has no model/: {root}")
        # Bind the portable k-NN implementation only inside this SphereGlue module.
        from importlib.util import module_from_spec, spec_from_file_location

        spec = spec_from_file_location("sphereglue", root / "model/sphereglue.py")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        module.knn_graph = knn_graph
        SphereGlue = module.SphereGlue
        self._cv2 = cv2
        self._sift = cv2.SIFT_create(nfeatures=int(max_features))
        self._sift_cache = _SiftCache()
        self.device = torch.device(device)
        self.knn = int(knn)
        config = {
            "K": 2,
            "GNN_layers": ["cross"],
            "match_threshold": float(match_threshold),
            "sinkhorn_iterations": 20,
            "aggr": "add",
            "knn": int(knn),
            "max_kpts": int(max_features),
            "descriptor_dim": 128,
            "output_dim": 256,
        }
        self.model = SphereGlue(config).to(self.device)
        checkpoint = (
            Path(weights)
            if weights is not None
            else root / "model_weights" / "sift" / "autosaved.pt"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SphereGlue weights not found: {checkpoint}")
        state = torch.load(str(checkpoint), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["MODEL_STATE_DICT"])
        self.model.eval()

    def reset(self):
        self._sift_cache = _SiftCache()

    @staticmethod
    def _unit_bearing(pixels: np.ndarray, height: int, width: int) -> torch.Tensor:
        theta = (1.0 - (pixels[:, 0] + 0.5) / width) * 2.0 * math.pi
        phi = (pixels[:, 1] + 0.5) * math.pi / height
        bearing = np.stack(
            (np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)), axis=-1
        )
        return torch.from_numpy(bearing).float()

    @staticmethod
    def _scaled_scores(keypoints: Sequence[Any]) -> torch.Tensor:
        values = np.array([kp.response for kp in keypoints], dtype=np.float32)
        span = float(values.max() - values.min())
        if span <= 0.0:
            return torch.full((len(values),), 0.05)
        scaled = 0.003 + (values - values.min()) / span * (0.1 - 0.003)
        return torch.from_numpy(scaled)

    @staticmethod
    def _to_uint8_gray(image: torch.Tensor, cv2: Any) -> np.ndarray:
        array = image.detach().float().cpu().numpy()
        if array.max() <= 1.5:
            array = array * 255.0
        array = np.clip(array.transpose(1, 2, 0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)

    def correspondences(
        self, image_i: torch.Tensor, image_j: torch.Tensor, *, height: int, width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        (keypoints_i, descriptors_i) = self._sift_cache.detect(
            self._sift, self._to_uint8_gray(image_i, self._cv2)
        )
        (keypoints_j, descriptors_j) = self._sift_cache.detect(
            self._sift, self._to_uint8_gray(image_j, self._cv2)
        )
        empty = (np.zeros((0, 2)), np.zeros((0, 2)))
        if descriptors_i is None or descriptors_j is None:
            return empty
        if len(keypoints_i) <= self.knn or len(keypoints_j) <= self.knn:
            return empty
        pixels_i = np.array([kp.pt for kp in keypoints_i], dtype=np.float64)
        pixels_j = np.array([kp.pt for kp in keypoints_j], dtype=np.float64)
        data = {
            "h1": torch.nn.functional.normalize(
                torch.from_numpy(descriptors_i).float().to(self.device), dim=-1
            ).unsqueeze(0),
            "h2": torch.nn.functional.normalize(
                torch.from_numpy(descriptors_j).float().to(self.device), dim=-1
            ).unsqueeze(0),
            "unitCartesian1": self._unit_bearing(pixels_i, height, width)
            .to(self.device)
            .unsqueeze(0),
            "unitCartesian2": self._unit_bearing(pixels_j, height, width)
            .to(self.device)
            .unsqueeze(0),
            "scores1": self._scaled_scores(keypoints_i).to(self.device).unsqueeze(0),
            "scores2": self._scaled_scores(keypoints_j).to(self.device).unsqueeze(0),
        }
        with torch.no_grad():
            prediction = self.model(data)
        assignment = prediction["matches0"][0].detach().cpu().numpy()
        rows_i = np.nonzero(assignment >= 0)[0]
        if rows_i.size == 0:
            return empty
        matched_i = pixels_i[rows_i]
        matched_j = pixels_j[assignment[rows_i].astype(np.int64)]
        return matched_i, matched_j


def knn_graph(
    x: torch.Tensor,
    k: int,
    batch: torch.Tensor | None = None,
    loop: bool = False,
    flow: str = "source_to_target",
    cosine: bool = False,
    num_workers: int = 1,
) -> torch.Tensor:
    if x.dim() != 2:
        raise ValueError(f"x must be [N, D], got {tuple(x.shape)}")
    if batch is not None:
        raise NotImplementedError(
            "this shim handles one graph at a time; a batch vector would join the batch elements into a single neighbourhood"
        )
    if flow not in ("source_to_target", "target_to_source"):
        raise ValueError(f"unknown flow {flow!r}")
    count = int(x.shape[0])
    if count == 0:
        return x.new_zeros((2, 0), dtype=torch.long)
    neighbours = min(int(k), count if loop else max(count - 1, 1))
    if cosine:
        normalised = torch.nn.functional.normalize(x, dim=-1)
        distance = 1.0 - normalised @ normalised.t()
    else:
        distance = torch.cdist(x, x)
    if not loop:
        distance = distance.clone()
        distance.fill_diagonal_(float("inf"))
    (_, indices) = torch.topk(distance, neighbours, dim=-1, largest=False)
    nodes = torch.arange(count, device=x.device).unsqueeze(-1).expand(-1, neighbours)
    if flow == "target_to_source":
        return torch.stack((nodes.reshape(-1), indices.reshape(-1)), dim=0)
    return torch.stack((indices.reshape(-1), nodes.reshape(-1)), dim=0)
