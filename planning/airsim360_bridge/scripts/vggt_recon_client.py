#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Client for the panoramic reconstruction service (predicted metric depth).

The planner runs inside the ROS Noetic container (Python 3.8); the reconstruction model
needs a newer Python with CUDA torch, so the two cannot share an interpreter. With
``--network host`` the container and the host share one network stack, which makes a
loopback socket the entire transport problem.

The substitution happens at the *source*: this module returns radial metric depth that
replaces the simulator depth before back-projection, so every downstream patch (surface
shell, min-pool free test, sky sentinel, tri-state ruling) applies unchanged and the
planner never learns that its geometry stopped being ground truth.

Write gate: when the server answers ``write_allowed=False`` this module returns ``None``
and the caller must publish *no* occupied/free voxels. Treating that as "empty space"
would hand the planner a strong "known free" evidence that is the opposite of "no
information".
"""

from __future__ import print_function

import json
import socket
import struct

import numpy as np

PROTOCOL_VERSION = 3
_HEADER_STRUCT = struct.Struct(b'<QQ')


class ReconClientError(Exception):
    """Server unavailable or the reply violates the contract."""


class ReconClient(object):
    """One request / one reply with the reconstruction service. Not thread-safe.

    compress: send RGB as PNG and receive depth as zlib. On loopback this should stay off
    (compression costs ~40 ms while the raw 1.5 MB transfer takes milliseconds); it matters
    only when the service runs on another host. PNG rather than JPEG because JPEG ringing
    lands exactly on depth discontinuities, which the bridge turns into occupied voxels in
    mid-air.
    """

    def __init__(self, host='127.0.0.1', port=41460, timeout_s=120.0, compress=False):
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.compress = bool(compress)
        self._sock = None
        self.frames_sent = 0
        self.frames_refused = 0
        self.last_error = None
        self.last_flags = {}

    # ---------------------------------------------------------------- connection

    def _connect(self):
        if self._sock is not None:
            return self._sock
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.connect((self.host, self.port))
        self._sock = sock
        return sock

    def close(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _drop(self):
        """Discard the connection after an error; the next call reconnects.

        The whole socket must go: with length-prefixed framing a half-read message
        desynchronises every later reply, and a desynchronised depth map still looks like
        valid float32.
        """
        self.close()

    # ---------------------------------------------------------------- transport

    def _recv_exactly(self, count):
        chunks = []
        remaining = int(count)
        while remaining > 0:
            block = self._sock.recv(min(remaining, 1 << 20))
            if not block:
                raise ReconClientError('server closed with %d bytes missing' % remaining)
            chunks.append(block)
            remaining -= len(block)
        return b''.join(chunks)

    def _request(self, header, payload=b''):
        sock = self._connect()
        encoded = json.dumps(header).encode('utf-8')
        sock.sendall(_HEADER_STRUCT.pack(len(encoded), len(payload)))
        sock.sendall(encoded)
        if payload:
            sock.sendall(payload)
        header_len, payload_len = _HEADER_STRUCT.unpack(
            self._recv_exactly(_HEADER_STRUCT.size))
        reply = json.loads(self._recv_exactly(header_len).decode('utf-8'))
        blob = self._recv_exactly(payload_len) if payload_len else b''
        return reply, blob

    # ------------------------------------------------------------------- calls

    def predict_depth(self, rgb_bgr, pos_enu, yaw_rad, frame_id):
        """Predicted radial metric depth for one frame.

        rgb_bgr: (H, W, 3) uint8, BGR (raw bytes order of the panorama RPC)
        pos_enu: (3,) world ENU metres
        yaw_rad: yaw about NED-down (the panorama is level, so only yaw is meaningful)

        Returns (depth_m, flags):
          depth_m is (H, W) float32 radial metres, or None when this window is unusable
          (single-frame window, calibration rejected, server error). On None the caller
          must not publish occupied/free voxels.
        """
        rgb_bgr = np.ascontiguousarray(rgb_bgr, dtype=np.uint8)
        if rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
            raise ValueError('rgb_bgr must be (H,W,3) uint8, got %s' % (rgb_bgr.shape,))
        height, width = int(rgb_bgr.shape[0]), int(rgb_bgr.shape[1])
        body = rgb_bgr.tobytes()
        encoding = 'raw'
        if self.compress:
            try:
                import cv2
                ok, buf = cv2.imencode('.png', rgb_bgr,
                                       [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
                if ok:
                    body = buf.tobytes()
                    encoding = 'png'
            except Exception as exc:
                # Degrade to raw bytes: on a remote host that is slower, not wrong, but
                # leave a trace so "why is it slow" has an answer.
                self.last_error = 'PNG encode failed, sending raw: %s' % exc
        header = {
            'command': 'predict',
            'protocol': PROTOCOL_VERSION,
            'height': height,
            'width': width,
            'encoding': encoding,
            'compress_reply': self.compress,
            'position_enu': [float(pos_enu[0]), float(pos_enu[1]), float(pos_enu[2])],
            'yaw_rad': float(yaw_rad),
            'frame_id': int(frame_id),
        }
        try:
            reply, blob = self._request(header, body)
        except Exception as exc:
            self._drop()
            self.last_error = '%s: %s' % (type(exc).__name__, exc)
            self.frames_refused += 1
            return None, {'error': self.last_error}

        self.frames_sent += 1
        self.last_flags = reply
        if not reply.get('ok', False):
            self.last_error = reply.get('error', 'server returned ok=false')
            self.frames_refused += 1
            return None, reply
        self.last_error = None
        if not reply.get('has_depth', False) or not reply.get('write_allowed', False):
            # The write gate is closed. A depth key may still be present in this state
            # (it carries the uncalibrated values for diagnosis), so the test must be
            # write_allowed rather than "did we get an array".
            self.frames_refused += 1
            return None, reply
        expected = height * width * 4
        if str(reply.get('encoding', 'raw')) == 'zlib':
            try:
                import zlib
                blob = zlib.decompress(blob)
            except Exception as exc:
                self._drop()
                self.last_error = 'zlib decompress failed: %s' % exc
                self.frames_refused += 1
                return None, reply
        has_conf = bool(reply.get('has_confidence', False))
        has_sky = bool(reply.get('has_sky_mask', False))
        # float32 depth + float32 confidence + uint8 sky mask
        want = expected * (2 if has_conf else 1) + (height * width if has_sky else 0)
        if len(blob) != want:
            self._drop()
            self.last_error = ('payload %d bytes, expected %d (%dx%d, conf=%s sky=%s)'
                               % (len(blob), want, height, width, has_conf, has_sky))
            self.frames_refused += 1
            return None, reply
        depth = np.frombuffer(blob[:expected], dtype=np.float32).reshape(height, width).copy()
        offset = expected
        if has_conf:
            # Confidence travels in the same message as the depth: splitting them would
            # let one mid-flight failure pair this frame's depth with the previous
            # frame's confidence, and that sky ruling looks perfectly normal.
            reply['confidence_map'] = np.frombuffer(
                blob[offset:offset + expected], dtype=np.float32).reshape(height, width).copy()
            offset += expected
        if has_sky:
            reply['sky_mask'] = np.frombuffer(
                blob[offset:offset + height * width],
                dtype=np.uint8).reshape(height, width).astype(bool)
        return depth, reply

    def reset(self):
        """Clear the sliding window, metric scale and voxel map for a new route."""
        try:
            reply, _ = self._request({'command': 'reset',
                                      'protocol': PROTOCOL_VERSION})
            return bool(reply.get('ok', False))
        except Exception as exc:
            self._drop()
            self.last_error = '%s: %s' % (type(exc).__name__, exc)
            return False

    def stat(self):
        try:
            reply, _ = self._request({'command': 'stat',
                                      'protocol': PROTOCOL_VERSION})
            return reply
        except Exception as exc:
            self._drop()
            self.last_error = '%s: %s' % (type(exc).__name__, exc)
            return None

    def wait_ready(self, attempts=60, interval_s=5.0):
        """Block until the server answers ``stat`` (loading a multi-GB checkpoint takes a while)."""
        import time
        for _ in range(int(attempts)):
            info = self.stat()
            if info is not None and info.get('ok', False):
                return info
            time.sleep(float(interval_s))
        return None
