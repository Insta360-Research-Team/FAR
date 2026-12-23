from __future__ import annotations

import argparse
import json
import socket
import socketserver
import struct
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .alignment import MetricAlignment
from .geometry import erp_rays
from .model import FAR
from .sky import SkySegmenter

PROTOCOL_VERSION = 3
_HEADER_STRUCT = struct.Struct("<QQ")


def _recv_exactly(connection: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = int(count)
    while remaining > 0:
        block = connection.recv(min(remaining, 1 << 20))
        if not block:
            raise ConnectionError(f"peer closed with {remaining} bytes outstanding")
        chunks.append(block)
        remaining -= len(block)
    return b"".join(chunks)


def read_message(connection: socket.socket) -> tuple[dict[str, Any], bytes]:
    (header_length, payload_length) = _HEADER_STRUCT.unpack(
        _recv_exactly(connection, _HEADER_STRUCT.size)
    )
    if header_length > 65536 or payload_length > 128 * 1024**2:
        raise ConnectionError("Message too large")
    header = json.loads(_recv_exactly(connection, header_length).decode("utf-8"))
    payload = _recv_exactly(connection, payload_length) if payload_length else b""
    return (header, payload)


def write_message(connection: socket.socket, header: dict[str, Any], payload: bytes = b"") -> None:
    encoded = json.dumps(header).encode("utf-8")
    connection.sendall(_HEADER_STRUCT.pack(len(encoded), len(payload)))
    connection.sendall(encoded)
    if payload:
        connection.sendall(payload)


# Positions arrive in ENU metres, yaw is measured in the NED body frame.
M_REPO_FROM_ENU = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
M_NED2ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
P_NED2CV = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def yaw_only_c2w_from_enu(position_enu: np.ndarray, yaw_rad: np.ndarray) -> np.ndarray:
    position_enu = np.asarray(position_enu, dtype=np.float64).reshape(-1, 3)
    yaw_rad = np.asarray(yaw_rad, dtype=np.float64).reshape(-1)
    if position_enu.shape[0] != yaw_rad.shape[0]:
        raise ValueError(
            f"pose count mismatch: {position_enu.shape[0]} positions, {yaw_rad.shape[0]} yaws"
        )
    count = position_enu.shape[0]
    (cos_yaw, sin_yaw) = (np.cos(yaw_rad), np.sin(yaw_rad))
    rotation_ned = np.zeros((count, 3, 3), dtype=np.float64)
    rotation_ned[:, 0, 0] = cos_yaw
    rotation_ned[:, 0, 1] = -sin_yaw
    rotation_ned[:, 1, 0] = sin_yaw
    rotation_ned[:, 1, 1] = cos_yaw
    rotation_ned[:, 2, 2] = 1.0
    rotation_c2w_enu = M_NED2ENU @ rotation_ned @ P_NED2CV.T
    transforms = np.zeros((count, 4, 4), dtype=np.float64)
    transforms[:, :3, :3] = M_REPO_FROM_ENU @ rotation_c2w_enu
    transforms[:, :3, 3] = position_enu @ M_REPO_FROM_ENU.T
    transforms[:, 3, 3] = 1.0
    return transforms


class ReconRequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while True:
            try:
                (header, payload) = read_message(self.connection)
            except (ConnectionError, struct.error, json.JSONDecodeError):
                return
            try:
                (reply, blob) = self.server.dispatch(header, payload)
            except Exception as exc:
                self.server.log(f"request failed: {type(exc).__name__}: {exc}")
                (reply, blob) = (
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}", "write_allowed": False},
                    b"",
                )
            try:
                write_message(self.connection, reply, blob)
            except (ConnectionError, BrokenPipeError):
                return


class ReconServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], window: SlidingWindow, *, log_path: str | Path | None = None
    ) -> None:
        super().__init__(address, ReconRequestHandler)
        self.window = window
        self._lock = threading.Lock()
        self._log_handle = Path(log_path).open("a", encoding="utf-8") if log_path else None
        self.requests_served = 0
        self.total_latency_s = 0.0

    def log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        if self._log_handle is not None:
            self._log_handle.write(line + "\n")
            self._log_handle.flush()

    def dispatch(self, header: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        command = str(header.get("command", "predict"))
        if command == "stat":
            with self._lock:
                return (
                    {
                        "ok": True,
                        "protocol": PROTOCOL_VERSION,
                        "requests_served": self.requests_served,
                        "mean_latency_s": self.total_latency_s / self.requests_served
                        if self.requests_served
                        else 0.0,
                        **self.window.predictor.summary(),
                    },
                    b"",
                )
        if command == "reset":
            with self._lock:
                self.window.reset()
                self.requests_served = 0
                self.total_latency_s = 0.0
            self.log("window reset")
            return ({"ok": True, "protocol": PROTOCOL_VERSION}, b"")
        if command != "predict":
            raise ValueError(f"unknown command {command!r}")
        if int(header.get("protocol", 0)) != PROTOCOL_VERSION:
            raise ValueError(
                f"protocol mismatch: server {PROTOCOL_VERSION}, client {header.get('protocol')}"
            )
        height = int(header["height"])
        width = int(header["width"])
        if height <= 0 or width <= 0:
            raise ValueError("Expected positive image dimensions")
        encoding = str(header.get("encoding", "raw"))
        if encoding == "png":
            import cv2

            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("PNG payload did not decode")
            if image.shape[:2] != (height, width):
                raise ValueError(f"PNG decoded to {image.shape[:2]}, header says {(height, width)}")
        elif encoding == "raw":
            expected = height * width * 3
            if len(payload) != expected:
                raise ValueError(
                    f"payload is {len(payload)} bytes, expected {expected} for {height}x{width} BGR8"
                )
            image = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
        else:
            raise ValueError(f"unknown encoding {encoding!r}")
        position = np.asarray(header["position_enu"], dtype=np.float64)
        yaw = float(header.get("yaw_rad", 0.0))
        frame_id = int(header.get("frame_id", -1))
        started = time.time()
        with self._lock:
            result = self.window.push(image, position, yaw, frame_id)
            elapsed = time.time() - started
            self.requests_served += 1
            self.total_latency_s += elapsed
        depth = result.pop("depth_m")
        confidence = result.pop("confidence", None)
        sky_mask = result.pop("sky_mask", None)
        reply = {
            "ok": True,
            "protocol": PROTOCOL_VERSION,
            "latency_s": round(elapsed, 4),
            "height": height,
            "width": width,
            **result,
        }
        if not result.get("write_allowed") or depth is None:
            reply["has_depth"] = False
            self.log(
                f"frame {frame_id}: no depth ({result.get('reason', 'refused')}), {elapsed:.2f}s"
            )
            return (reply, b"")
        depth = np.ascontiguousarray(depth.astype(np.float32))
        finite = np.isfinite(depth)
        reply["has_depth"] = True
        reply["depth_min_m"] = float(depth[finite].min()) if finite.any() else 0.0
        reply["depth_max_m"] = float(depth[finite].max()) if finite.any() else 0.0
        reply["finite_fraction"] = float(finite.mean())
        blob = depth.tobytes()
        if confidence is not None:
            confidence = np.ascontiguousarray(confidence.astype(np.float32))
            if confidence.shape != depth.shape:
                raise ValueError(
                    f"confidence {confidence.shape} does not match depth {depth.shape}"
                )
            blob = blob + confidence.tobytes()
            reply["has_confidence"] = True
            reply["confidence_median"] = float(np.median(confidence))
        else:
            reply["has_confidence"] = False
        if sky_mask is not None:
            sky_mask = np.ascontiguousarray(sky_mask.astype(np.uint8))
            if sky_mask.shape != depth.shape:
                raise ValueError(f"sky_mask {sky_mask.shape} does not match depth {depth.shape}")
            blob = blob + sky_mask.tobytes()
            reply["has_sky_mask"] = True
            reply["sky_fraction"] = float(sky_mask.mean())
        else:
            reply["has_sky_mask"] = False
        if bool(header.get("compress_reply", False)):
            import zlib

            reply["encoding"] = "zlib"
            reply["raw_bytes"] = len(blob)
            blob = zlib.compress(blob, 1)
        else:
            reply["encoding"] = "raw"
        self.log(
            f"frame {frame_id}: {elapsed:.2f}s, refined={result.get('refined')}, new frames={result.get('committed')}"
        )
        return reply, blob

    def server_close(self):
        super().server_close()
        if getattr(self, "_log_handle", None) is not None:
            self._log_handle.close()


class Predictor:
    def __init__(self, args, config):
        self.device = torch.device(args.device)
        self.chunk_size = args.chunk_size if args.chunk_size is not None else config["window_size"]
        self.model = FAR.load(args.checkpoint, config["persistent_voxel_refinement"], self.device)
        self.size = self.model.image_size
        self.rays = erp_rays(*self.size, device=self.device).unsqueeze(0)
        self.alignment = MetricAlignment(
            self.size,
            args.sphereglue_root,
            args.sphereglue_weights,
            self.device,
            **config["metric_alignment"],
        )
        self.sky = (
            SkySegmenter(args.skyseg_weights, threshold=args.skyseg_threshold)
            if args.skyseg_weights
            else None
        )
        self.frames_seen = self.committed = self.refused = 0

    def reset(self):
        self.frames_seen = self.committed = self.refused = 0
        self.model.prior = 1.0
        self.model.refinement.reset()
        self.alignment.matcher.reset()
        if self.sky:
            self.sky.frames_seen = 0
            self.sky.total_latency_s = 0.0

    def summary(self):
        return dict(
            frames_seen=self.frames_seen,
            chunk_size=self.chunk_size,
            model_resolution=self.size,
            windows_refused=self.refused,
            scale_source="sphereglue",
            committed_frames=self.committed,
            voxels=len(self.model.refinement.store),
            skyseg=self.sky.summary() if self.sky else None,
        )

    @torch.inference_mode()
    def predict(self, bgr, positions, yaws, frame_ids):
        frames, h, w, _ = bgr.shape
        rgb = bgr[..., ::-1].astype(np.float32) / 255.0
        sky = self.sky.mask(np.ascontiguousarray(bgr[-1, ..., ::-1])) if self.sky else None
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).to(self.device)
        if (h, w) != self.size:
            tensor = F.interpolate(
                tensor, size=self.size, mode="bilinear", align_corners=False, antialias=True
            )
        poses = (
            torch.from_numpy(yaw_only_c2w_from_enu(positions, yaws))
            .to(self.device, dtype=torch.float32)
            .unsqueeze(0)
        )
        rays = self.rays.expand(1, frames, -1, -1, -1)
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            result = self.model(tensor.unsqueeze(0), poses, rays, frame_ids, self.alignment)
        if not result["write_allowed"]:
            self.refused += 1
            return result
        self.committed += result["committed"]
        for key in ("depth_m", "confidence"):
            image = result[key]
            if (h, w) != self.size:
                image = F.interpolate(image[None, None], size=(h, w), mode="nearest")[0, 0]
            result[key] = image.cpu().numpy()
        result["sky_mask"] = sky
        return result


class SlidingWindow:
    """One ordered flight per service. Frame IDs may restart only after reset."""

    def __init__(self, predictor):
        if predictor.chunk_size < 2:
            raise ValueError("A window needs at least two views")
        self.predictor = predictor
        self.frames = deque(maxlen=predictor.chunk_size)

    def reset(self):
        self.predictor.reset()
        self.frames.clear()

    def push(self, image_bgr, position_enu, yaw_rad, frame_id):
        previous = self.frames[-1][-1] if self.frames else -1
        if frame_id == -1:
            frame_id = previous + 1
        if frame_id <= previous:
            raise ValueError(
                "Frame IDs must increase within a flight. Reset before starting a new flight."
            )
        if self.frames and image_bgr.shape != self.frames[-1][0].shape:
            raise ValueError("Image size changed within the flight")
        position = np.asarray(position_enu, dtype=np.float64).reshape(3)
        if not np.isfinite(position).all() or not np.isfinite(yaw_rad):
            raise ValueError("Non-finite pose")
        window = (*self.frames, (image_bgr, position, yaw_rad, frame_id))[-self.frames.maxlen :]
        if len(window) == 1:
            result = dict(depth_m=None, write_allowed=False, reason="single_frame_window")
        else:
            images, positions, yaws, ids = zip(*window)
            result = self.predictor.predict(
                np.stack(images), np.stack(positions), np.array(yaws), ids
            )
        self.frames.append(window[-1])
        self.predictor.frames_seen += 1
        return dict(result, window_frames=len(window))


def main(argv=None):
    parser = argparse.ArgumentParser(description="FAR panoramic reconstruction service")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/far.json"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41460)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sphereglue-root", required=True, type=Path)
    parser.add_argument("--sphereglue-weights", type=Path)
    parser.add_argument("--skyseg-weights", type=Path)
    parser.add_argument("--skyseg-threshold", type=float, default=0.5)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--log-file")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic PyTorch kernels.",
    )
    args = parser.parse_args(argv)
    if args.deterministic:
        import os

        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
    config = json.loads(args.config.read_text())
    predictor = Predictor(args, config)
    with ReconServer(
        (args.host, args.port), SlidingWindow(predictor), log_path=args.log_file
    ) as server:
        server.log(f"FAR listening on {server.server_address} | {json.dumps(predictor.summary())}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.log("Stopping FAR")
        finally:
            with server._lock:
                predictor.model.refinement.store.close()
    return 0
