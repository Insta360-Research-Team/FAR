"""Pose convention, ordered flights, and the planner wire protocol."""

import math
import socket
import struct
import unittest
import zlib

import numpy as np

from far.server import (
    PROTOCOL_VERSION,
    ReconServer,
    SlidingWindow,
    read_message,
    write_message,
    yaw_only_c2w_from_enu,
)


class PoseTests(unittest.TestCase):
    def test_zero_yaw_and_enu_translation(self):
        transform = yaw_only_c2w_from_enu([2, 3, 4], 0)[0]
        expected = np.eye(4)
        expected[:3, 3] = [2, -4, 3]
        np.testing.assert_allclose(transform, expected)

    def test_ned_yaw_turns_north_to_east(self):
        rotation = yaw_only_c2w_from_enu([0, 0, 0], math.pi / 2)[0, :3, :3]
        np.testing.assert_allclose(rotation[:, 2], [1, 0, 0], atol=1e-7)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0)

    def test_pose_count_mismatch(self):
        with self.assertRaises(ValueError):
            yaw_only_c2w_from_enu([[0, 0, 0]] * 2, [0])


class Stub:
    chunk_size = 4
    frames_seen = 0
    allowed = True
    ids = ()

    def predict(self, images, positions, yaws, ids):
        self.ids = ids
        depth = images[-1, :, :, 0].astype(np.float32)
        return dict(
            depth_m=depth,
            confidence=np.ones_like(depth),
            sky_mask=depth == 0,
            write_allowed=self.allowed,
        )

    def reset(self):
        self.frames_seen = 0
        self.ids = ()

    def summary(self):
        return dict(frames_seen=self.frames_seen)


class FlightTests(unittest.TestCase):
    def setUp(self):
        self.window = SlidingWindow(Stub())
        self.server = ReconServer(("127.0.0.1", 0), self.window)
        self.addCleanup(self.server.server_close)
        self.server.log = lambda _: None

    def send(self, id, **extra):
        return self.server.dispatch(
            dict(
                protocol=PROTOCOL_VERSION,
                height=2,
                width=4,
                position_enu=[0.0, id, 0.0],
                frame_id=id,
                **extra,
            ),
            bytes([id]) * 24,
        )

    def test_single_frame(self):
        header, data = self.send(0)
        self.assertEqual((header["reason"], data), ("single_frame_window", b""))
        self.assertFalse(header["write_allowed"])

    def test_order_and_output(self):
        for i in range(6):
            header, data = self.send(i)
            self.assertEqual(header["window_frames"], min(i + 1, 4))
        self.assertEqual(self.window.predictor.ids, (2, 3, 4, 5))
        self.assertEqual(np.frombuffer(data[:32], np.float32).tolist(), [5.0] * 8)

    def test_reject_duplicate_before_mutation(self):
        self.send(0)
        self.send(1)
        with self.assertRaises(ValueError):
            self.send(1)
        self.send(2)
        self.assertEqual(self.window.predictor.ids, (0, 1, 2))

    def test_refusal_never_transmits_arrays(self):
        self.send(0)
        self.window.predictor.allowed = False
        header, data = self.send(1)
        self.assertFalse(header["has_depth"])
        self.assertEqual(data, b"")

    def test_reset_allows_restarting_ids(self):
        self.send(0)
        self.send(1)
        self.server.dispatch({"command": "reset"}, b"")
        status, _ = self.server.dispatch({"command": "stat"}, b"")
        self.assertEqual(status["frames_seen"], 0)
        self.assertFalse(self.send(0)[0]["has_depth"])

    def test_compressed_response_layout(self):
        self.send(0)
        header, data = self.send(1, compress_reply=True)
        self.assertEqual(header["encoding"], "zlib")
        self.assertEqual(zlib.decompress(data), np.ones(16, np.float32).tobytes() + bytes(8))

    def test_invalid_window(self):
        stub = Stub()
        stub.chunk_size = 1
        with self.assertRaises(ValueError):
            SlidingWindow(stub)

    def test_wrong_protocol(self):
        with self.assertRaises(ValueError):
            self.server.dispatch({"protocol": 2}, b"")


class FramingTests(unittest.TestCase):
    def test_two_messages_including_empty_payload(self):
        a, b = socket.socketpair()
        with a, b:
            write_message(a, {"id": 1}, b"hello")
            write_message(a, {"id": 2})
            self.assertEqual(read_message(b), ({"id": 1}, b"hello"))
            self.assertEqual(read_message(b), ({"id": 2}, b""))

    def test_truncated_stream(self):
        a, b = socket.socketpair()
        with a, b:
            a.sendall(struct.pack("<QQ", 2, 64) + b"{}short")
            a.shutdown(socket.SHUT_WR)
            with self.assertRaises(ConnectionError):
                read_message(b)
