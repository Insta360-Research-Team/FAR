#!/usr/bin/env python3
"""
FAR simulator panoramic depth -> ROS bridge for the FAR planner.

Captures ERP panoramas over AirSim RPC. In teleport_freeze mode it also subscribes
/airsim360/pending_wp_ned and performs teleport + capture serially in each tick.
Publishes /registered_scan, /registered_occ_voxels, /registered_free_voxels,
/registered_scan_accumulated (latched, RViz), /state_estimation_at_scan (Odometry),
/recon_planner/gt_occupied_voxels (latched bbox corners) and the /par/wp_arrived,
/par/wp_captured lockstep handshake. All outputs are in world ENU (origin = PlayerStart).
Depth is radial meters (depth_norm * depth_scale); points are built in the NED body frame,
rotated body->world, then mapped NED->ENU as (y, x, -z). Optional disk export writes
rgb/, depth/, poses.csv and meta.json.
"""
import os
import sys
import time
import hashlib
import threading
import json
import csv as _csv
from collections import deque

# Enable OpenCV EXR writing (disabled by default in OpenCV builds).
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs import point_cloud2
from nav_msgs.msg import Odometry
from std_msgs.msg import Header, Bool, Int32
from geometry_msgs.msg import PointStamped

# cv2 is only needed for disk export; falls back to np.save.
try:
    import cv2 as _cv2
    _CV2_OK = True
except Exception:
    _cv2 = None
    _CV2_OK = False

# Sentinel written to depth_pred EXR for sky / non-finite pixels (same convention as
# the simulator's ~1000 m sky sentinel and the offline dump_pred_depth.py).
_PRED_SKY_SENTINEL_M = 1000.0

# AirSim Python SDK is provided via PYTHONPATH.
try:
    import airsim
except ImportError as e:
    rospy.logerr("[airsim360_pano_bridge] failed to import airsim: %s", e)
    rospy.logerr("  add the vendored client to PYTHONPATH: export PYTHONPATH=<repo>/planning/airsim360_pythonclient:$PYTHONPATH")
    sys.exit(1)


# PointCloud2 is serialized by copying a contiguous float32 (N, D) array via .tobytes().
# On little-endian x86 this is byte-identical to point_cloud2.create_cloud, but much faster.
_XYZ_FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
]
_XYZI_FIELDS = _XYZ_FIELDS + [
    PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
]
# Accumulated cloud coloring: RViz Intensity mode only interpolates between two colors, so
# multi-anchor colormaps are computed here and published as an rgb field (RViz: RGB8).
_XYZRGB_FIELDS = _XYZ_FIELDS + [
    PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
]
# 17 evenly sampled anchors of matplotlib colormaps, interpolated to a 256-entry LUT.
_CMAP_ANCHORS = {
    'viridis': ((68, 1, 84), (72, 24, 106), (71, 45, 123), (66, 64, 134), (59, 82, 139),
                (51, 99, 141), (44, 114, 142), (38, 130, 142), (33, 145, 140),
                (31, 160, 136), (40, 174, 128), (63, 188, 115), (94, 201, 98),
                (132, 212, 75), (173, 220, 48), (216, 226, 25), (253, 231, 37)),
    'plasma':  ((13, 8, 135), (49, 5, 151), (76, 2, 161), (102, 0, 167), (126, 3, 168),
                (149, 17, 161), (170, 35, 149), (188, 53, 135), (204, 71, 120),
                (218, 90, 106), (230, 108, 92), (240, 128, 78), (248, 149, 64),
                (253, 172, 51), (253, 197, 39), (248, 223, 37), (240, 249, 33)),
    'inferno': ((0, 0, 4), (11, 7, 36), (33, 12, 74), (61, 9, 101), (87, 16, 110),
                (113, 25, 110), (138, 34, 106), (163, 44, 97), (188, 55, 84),
                (210, 70, 68), (228, 90, 49), (241, 115, 29), (249, 142, 9),
                (252, 172, 17), (249, 203, 53), (242, 234, 105), (252, 255, 164)),
    'magma':   ((0, 0, 4), (10, 8, 34), (29, 17, 71), (54, 16, 107), (81, 18, 124),
                (106, 28, 129), (131, 38, 129), (156, 46, 127), (183, 55, 121),
                (208, 65, 111), (231, 82, 99), (245, 107, 92), (252, 137, 97),
                (254, 167, 114), (254, 196, 136), (253, 226, 163), (252, 253, 191)),
}


def _build_cmap_lut(name):
    """Anchors -> 256x3 uint8 LUT (per-channel linear interpolation). Unknown names fall back to viridis."""
    anchors = np.asarray(_CMAP_ANCHORS.get(name, _CMAP_ANCHORS['viridis']), dtype=np.float32)
    xp = np.linspace(0.0, 1.0, anchors.shape[0], dtype=np.float32)
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(xs, xp, anchors[:, c]), 0, 255).astype(np.uint8)
    return lut


def make_pointcloud_xyz_rgb_z(points_xyz, frame_id, stamp, lut, z_lo, z_hi):
    """Color points by z normalized over [z_lo, z_hi] via the LUT; pack as xyz + rgb (uint32 in float32).
    Uses a fixed z range (scene bbox) so a point's color does not change as exploration proceeds."""
    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return make_pointcloud_xyz(pts, frame_id, stamp)
    span = max(float(z_hi) - float(z_lo), 1e-3)
    t = np.clip((pts[:, 2] - float(z_lo)) / span, 0.0, 1.0)
    idx = (t * 255.0).astype(np.int32)
    rgb = lut[idx]                                     # (N,3) uint8
    packed = ((rgb[:, 0].astype(np.uint32) << 16)
              | (rgb[:, 1].astype(np.uint32) << 8)
              | rgb[:, 2].astype(np.uint32))
    out = np.empty((pts.shape[0], 4), dtype=np.float32)
    out[:, :3] = pts
    out[:, 3] = packed.view(np.float32)                # PCL convention: uint32 bit pattern stored in a float32 slot
    return _cloud_from_float_array(out, _XYZRGB_FIELDS, 16, frame_id, stamp)


def _cloud_from_float_array(arr, fields, point_step, frame_id, stamp):
    """arr: (N, D) float32, all fields FLOAT32, D*4 == point_step.
    Bytes are copied directly into PointCloud2.data."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n = int(arr.shape[0])
    msg = PointCloud2()
    msg.header = Header(stamp=stamp, frame_id=frame_id)
    msg.height = 1
    msg.width = n
    msg.fields = fields
    msg.is_bigendian = False
    msg.point_step = point_step
    msg.row_step = point_step * n
    msg.is_dense = False
    msg.data = arr.tobytes()
    return msg


def make_pointcloud_xyz(points_xyz, frame_id, stamp):
    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    return _cloud_from_float_array(pts, _XYZ_FIELDS, 12, frame_id, stamp)


def make_pointcloud_xyz_rgb(points_xyz, rgb_u8, frame_id, stamp):
    """Per-point true color from the panorama ((N,3) uint8, RGB order)."""
    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return make_pointcloud_xyz(pts, frame_id, stamp)
    rgb = np.asarray(rgb_u8, dtype=np.uint8).reshape(-1, 3)
    packed = ((rgb[:, 0].astype(np.uint32) << 16)
              | (rgb[:, 1].astype(np.uint32) << 8)
              | rgb[:, 2].astype(np.uint32))
    out = np.empty((pts.shape[0], 4), dtype=np.float32)
    out[:, :3] = pts
    out[:, 3] = packed.view(np.float32)
    return _cloud_from_float_array(out, _XYZRGB_FIELDS, 16, frame_id, stamp)


def make_pointcloud_xyz_intensity_z(points_xyz, frame_id, stamp):
    """Pack points with intensity = z (RViz Intensity coloring of the accumulated cloud)."""
    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return make_pointcloud_xyz(pts, frame_id, stamp)
    xyzi = np.empty((pts.shape[0], 4), dtype=np.float32)
    xyzi[:, :3] = pts
    xyzi[:, 3] = pts[:, 2]   # z as intensity
    return _cloud_from_float_array(xyzi, _XYZI_FIELDS, 16, frame_id, stamp)


class AirSim360PanoBridge:
    def __init__(self):
        rospy.init_node('airsim360_pano_bridge')

        # ===== Parameters =====
        self.host = rospy.get_param('~host', '127.0.0.1')
        self.vehicle = rospy.get_param('~vehicle_name', 'SimpleFlight')
        self.world_frame = rospy.get_param('~world_frame_id', 'map')
        self.pano_w = int(rospy.get_param('~pano_resolution_w', 1024))
        self.pano_h = int(rospy.get_param('~pano_resolution_h', 512))
        self.pano_rate = float(rospy.get_param('~pano_rate', 5.0))
        self.max_range = float(rospy.get_param('~max_range', 50.0))
        # Points closer than min_range belong to the drone body (arms/motors, 0.5-2 m from the
        # camera); without this filter they are marked OCCUPIED along the flight path.
        self.min_range = float(rospy.get_param('~min_range', 3.0))
        self.downsample_step = int(rospy.get_param('~downsample_step', 2))
        # Capture source:
        #   'panorama_6cams': legacy 6-camera cube BP, depth normalized to [0, 1] (x depth_scale).
        #   'superSC2D'     : SuperSC2D plugin; RGB and depth from one RPC, nearest-neighbor
        #                     stitched radial depth in meters (no bilinear mixed-pixel floaters).
        self._capture_source = rospy.get_param('~capture_source', 'panorama_6cams')
        # CameraTag of the SuperSC2D panorama camera group (must match the UE component).
        self._pano_cam_tag = rospy.get_param('~pano_camera_tag', 'pano')
        # depth_scale = UE shader MAX_VALID_DISTANCE (meters at normalized depth 1.0); must match
        # the shader. superSC2D already returns meters, so the scale is forced to 1.0.
        if self._capture_source == 'superSC2D':
            self.depth_scale = 1.0
        else:
            self.depth_scale = float(rospy.get_param('~depth_scale', 200.0))
        self._pano_rgb_cache = None   # superSC2D: RGB from the same RPC, consumed by _capture_rgb_panorama
        # Drop points with z < z_min_ground (ground). Otherwise the ground plane becomes OCCUPIED
        # and dominates candidate scoring. 0 disables the filter.
        self.z_min_ground = float(rospy.get_param('~z_min_ground', 0.8))
        # Grazing-floor gate: for points below the drone, z uncertainty grows with horizontal
        # distance (sigma_z ~ hdist * d_phi) and smears flat floors over two voxel layers.
        # Drop below-drone points beyond this horizontal distance (m). Affects only
        # /registered_scan, not the depth written to disk. 0 = off.
        self.ground_grazing_max_hdist = float(rospy.get_param('~ground_grazing_max_hdist', 0.0))
        # Pose/image synchronization (timing_mode):
        #   'continue_for_time': simContinueForTime(t) runs t seconds then pauses; pose and
        #                        images are taken while paused.
        #   'sim_pause'        : pause -> capture -> unpause (interrupts flight control).
        #   'teleport_freeze'  : the sim stays paused (the controller pauses it after takeoff);
        #                        the bridge teleports, advances N frames and captures, so pose and
        #                        image come from the same game tick. Requires teleport_mode.
        #   'continuous_flight': the sim runs freely; capture is triggered by odometry.
        #   'fly_settle'       : physical flight; the controller reports each WP once the drone rests
        #                        level on it (/airsim360/settled_wp_ned); the bridge pauses the sim,
        #                        advances 1 frame, captures, resumes. Requires teleport_mode=false.
        #   'none'             : no synchronization (smears OCCUPIED along the path).
        self.timing_mode = rospy.get_param('~timing_mode', 'continue_for_time')
        self.continue_time = float(rospy.get_param('~continue_time', 0.8))
        self.use_sim_pause = (self.timing_mode == 'sim_pause')  # flag reused in tick
        # continuous_flight: capture every capture_interval_m meters
        self._continuous_flight = (self.timing_mode == 'continuous_flight')
        self._fly_settle = (self.timing_mode == 'fly_settle')
        self._sim_paused_here = False   # fly_settle: this tick paused the sim and must resume it
        self._capture_interval_m = float(rospy.get_param('~capture_interval_m', 5.0))
        # Trigger metric: True = net displacement from the last capture point (uniform spatial
        # baseline, ignores overshoot and hover jitter); False = accumulated path length.
        self._capture_by_net_displacement = bool(
            rospy.get_param('~capture_by_net_displacement', True))
        self._odom_since_capture = 0.0
        self._last_odom_pos_enu = None
        # Stale RT detection: pose moved but depth bytes equal the previous frame -> render lagged.
        self._last_depth_md5 = None
        self._last_depth_pos_enu = None
        self._last_capture_pos_enu = None  # None forces a capture on the first frame
        # Skip static captures: with an empty queue and an unchanged pose the frame is
        # byte-identical. Skip when displacement < static_eps_m and no WP was popped this tick.
        self._skip_static_capture = bool(rospy.get_param('~skip_static_capture', True))
        self._static_eps_m = float(rospy.get_param('~static_eps_m', 0.05))
        self._n_skip_static = 0
        # continuous_flight: warn above this capture tilt (deg); reprojection error grows with tilt.
        self._capture_tilt_warn_deg = float(
            rospy.get_param('~capture_tilt_warn_deg', 18.0))
        # Use the render-time body NED pose returned in the simGetImages response
        # (camera_position/orientation) for reprojection and disk output. Falls back to
        # getMultirotorState when False or when the firmware does not fill it.
        self._use_render_pose = bool(rospy.get_param('~use_render_pose', True))
        self._render_pose_valid = False
        self._render_pose_pos_enu = None
        self._render_pose_quat_xyzw_ned = None
        # The ERP is leveled internally (pitch/roll locked, yaw follows the body) -> reproject with yaw only.
        self._pano_yaw_only_reproj = bool(rospy.get_param('~pano_yaw_only_reproj', True))
        # Reproject with the full camera world orientation written back by C++ (needs matching firmware).
        self._pano_full_reproj = bool(rospy.get_param('~pano_full_reproj', False))

        # Rotate body->world with the drone orientation; False assumes a level drone (debug).
        self.apply_orientation = bool(rospy.get_param('~apply_orientation', True))
        # Quaternion semantics: 'body2world' (AirSim standard) or 'world2body' (inverse).
        self.quat_mode = rospy.get_param('~quat_mode', 'body2world')
        # 8 bbox corners published as pseudo GT so the planner's bbox logic applies.
        self.bbox_min = [
            float(rospy.get_param('~bbox_min_x', -50.0)),
            float(rospy.get_param('~bbox_min_y', -50.0)),
            float(rospy.get_param('~bbox_min_z', 0.0)),
        ]
        self.bbox_max = [
            float(rospy.get_param('~bbox_max_x', 50.0)),
            float(rospy.get_param('~bbox_max_y', 50.0)),
            float(rospy.get_param('~bbox_max_z', 30.0)),
        ]
        # Clip registered_scan to bbox +/- margin (m); < 0 disables. Use a margin >= the planner's
        # bbox_margin so surfaces inside the exploration region are kept.
        self.bbox_clip_margin = float(rospy.get_param('~bbox_clip_margin', -1.0))
        # PlayerStart UE world position (cm), recorded in meta.json only. The ENU origin is
        # PlayerStart: UE = (enu_y*100+ps_x, enu_x*100+ps_y, enu_z*100+ps_z). Empty = not recorded.
        _ps = str(rospy.get_param('~player_start_ue_cm', '')).strip()
        self._player_start_ue_cm = [float(v) for v in _ps.replace(',', ' ').split()] if _ps else None
        if self._player_start_ue_cm is not None and len(self._player_start_ue_cm) != 3:
            rospy.logwarn('[airsim360_pano_bridge] player_start_ue_cm malformed (need 3 numbers): %r', _ps)
            self._player_start_ue_cm = None

        # ===== Accumulated cloud coloring (LUT, see make_pointcloud_xyz_rgb_z) =====
        # accum_cmap: viridis / plasma / inferno / magma / rgb / none (none = intensity=z gray).
        # The color range uses the original scene bbox z span, not the planning bbox (whose raised
        # top would compress the colors); accum_color_z_max defaults to bbox_max_z.
        self.accum_cmap = str(rospy.get_param('~accum_cmap', 'viridis')).strip().lower()
        self._accum_lut = None if self.accum_cmap in ('none', '') else _build_cmap_lut(self.accum_cmap)
        # accum_cmap=rgb: color points with panorama RGB (first observation per voxel); gray without RGB.
        self._accum_rgb_mode = (self.accum_cmap == 'rgb')
        # Section view (RViz only): hide accumulated points above a cut plane.
        #   accum_cut_z: absolute cut (ENU m, huge = off); accum_cut_dz >= 0: cut at drone z + dz, < 0 off.
        self.accum_cut_z = float(rospy.get_param('~accum_cut_z', 1e9))
        self.accum_cut_dz = float(rospy.get_param('~accum_cut_dz', -1.0))
        self._accum_last_cut = None
        self.accum_color_z_min = float(rospy.get_param('~accum_color_z_min', self.bbox_min[2]))
        self.accum_color_z_max = float(rospy.get_param('~accum_color_z_max', self.bbox_max[2]))
        if self.accum_color_z_max - self.accum_color_z_min < 1e-3:   # avoid a degenerate color range
            self.accum_color_z_max = self.accum_color_z_min + 1.0
        rospy.loginfo("[airsim360_pano_bridge] accum coloring: cmap=%s z=[%.1f, %.1f] (raw scene bbox)",
                      self.accum_cmap, self.accum_color_z_min, self.accum_color_z_max)

        # ===== AirSim client =====
        rospy.loginfo("[airsim360_pano_bridge] connecting to AirSim @ %s", self.host)
        self.client = airsim.MultirotorClient(ip=self.host)
        self.client.confirmConnection()
        rospy.loginfo("[airsim360_pano_bridge] connected. vehicle=%s", self.vehicle)

        # Set panorama resolution (for superSC2D it is set by the UE component; no RPC).
        if self._capture_source == 'superSC2D':
            rospy.loginfo("[airsim360_pano_bridge] capture_source=superSC2D tag=%s "
                          "(same-source pano: radial-metre depth, nearest-neighbour stitching; resolution set by SuperSC2D component ResolutionRatio_Pan)",
                          self._pano_cam_tag)
        else:
            self.client.client.call("simSetPanoramaResolution",
                                    "panorama_depth", self.pano_w, self.pano_h, self.vehicle)
        rospy.loginfo("[airsim360_pano_bridge] panorama_depth set %dx%d, depth_scale=%.1fm, "
                      "max_range=%.1fm, downsample_step=%d, rate=%.1fHz",
                      self.pano_w, self.pano_h, self.depth_scale, self.max_range,
                      self.downsample_step, self.pano_rate)

        # Read before disk export init (needed by meta.json).
        self.continuous_capture_interval = float(
            rospy.get_param('~continuous_capture_interval', 0.0))

        # ===== Optional disk export: RGB + depth ERP + poses =====
        #   <dir>/rgb/frame_NNNNNN.png    ERP, BGR uint8
        #   <dir>/depth/frame_NNNNNN.exr  ERP radial depth, float32 meters (.npy fallback)
        #   <dir>/poses.csv               per-frame pose, wp_kind, NED quaternion
        #   <dir>/meta.json               resolution, back-projection formula, etc.
        # Empty string disables all disk I/O.
        _base_capture_dir = rospy.get_param('~capture_to_disk_dir', '').strip()
        self._disk_export_enabled = bool(_base_capture_dir)
        # Record only at waypoints (mid/final/precap); skip hover/init frames.
        self._record_only_waypoints = bool(
            rospy.get_param('~record_only_waypoints', False))
        self._disk_frame_idx = 0
        self._last_saved_frame_md5 = None  # byte-level dedup against the last saved frame
        self._disk_poses_csv = None
        self._disk_poses_writer = None
        self._depth_save_fmt = 'exr' if _CV2_OK else 'npy'
        # Subdirectory name: capture_run_name if set, otherwise a timestamp.
        _run_name = rospy.get_param('~capture_run_name', '').strip()
        if self._disk_export_enabled:
            try:
                if _run_name:
                    _sub = _run_name
                else:
                    import datetime as _dt
                    _sub = _dt.datetime.now().strftime('%Y%m%d_%H%M%S')
                self.capture_to_disk_dir = os.path.join(_base_capture_dir, _sub)
                os.makedirs(self.capture_to_disk_dir, exist_ok=True)
                rospy.loginfo("[airsim360_pano_bridge] capture dir: %s%s",
                              self.capture_to_disk_dir,
                              " (named by run_name, no symlink)" if _run_name else "")
                os.makedirs(os.path.join(self.capture_to_disk_dir, 'rgb'), exist_ok=True)
                os.makedirs(os.path.join(self.capture_to_disk_dir, 'depth'), exist_ok=True)
                # poses.csv
                csv_path = os.path.join(self.capture_to_disk_dir, 'poses.csv')
                self._disk_poses_csv = open(csv_path, 'w', buffering=1)  # line-buffered so rows survive a crash
                self._disk_poses_writer = _csv.writer(self._disk_poses_csv)
                self._disk_poses_writer.writerow([
                    'frame_idx', 't_unix',
                    'x_enu', 'y_enu', 'z_enu',
                    'qx_ned_body2world', 'qy_ned_body2world',
                    'qz_ned_body2world', 'qw_ned_body2world',
                    'wp_kind',     # 'init' / 'mid' / 'final' / 'precap' / '-' (no PAR wp yet)
                    'par_wp_seq',  # index of the PAR wp since bridge start (0-based), -1 = unknown
                    # capture quality (fly_settle only; empty in teleport modes): measured in the
                    # same paused tick as the frame, proves every frame rests level on a viewpoint
                    'cap_tilt_deg', 'cap_speed_ms', 'cap_omega_degs', 'cap_drift_m',
                ])
                # Also set panorama_original resolution for RGB (not needed for superSC2D).
                if self._capture_source != 'superSC2D':
                    ok = self.client.client.call("simSetPanoramaResolution",
                                                 "panorama_original",
                                                 self.pano_w, self.pano_h, self.vehicle)
                    if not ok:
                        rospy.logwarn("[airsim360_pano_bridge] simSetPanoramaResolution "
                                      "panorama_original returned False — RGB ERP may fail")
                rospy.loginfo("[airsim360_pano_bridge] disk export ENABLED: dir=%s "
                              "(rgb png + depth %s + poses.csv + meta.json)",
                              self.capture_to_disk_dir, self._depth_save_fmt)
                self._write_meta_json()
            except Exception as e:
                rospy.logwarn("[airsim360_pano_bridge] disk export init err: %s, disable",
                              e)
                self._disk_export_enabled = False
        # PAR wp counter for poses.csv par_wp_seq, updated in _wp_ned_cb
        self._par_wp_seq = -1
        self._cur_wp_kind = 'init'  # 'init' / 'mid' / 'final'
        self._cur_wp_id = -1        # handshake: id of the WP captured this tick (-1 = precap/none)
        self._cap_quality = None    # fly_settle: (tilt_deg, speed, omega_deg, drift) of the paused capture tick

        # ===== Precompute ERP -> unit sphere directions (reused every tick) =====
        self._precompute_unit_sphere_dirs()

        # Sky threshold for free carving (is_sky in _reproject_free_voxels).
        self.free_sky_thresh = float(rospy.get_param('~free_sky_thresh', 0.999))  # depth_norm >= this = no return (sky)
        # superSC2D depth is in meters with a ~1000 m sky sentinel, so use a meter threshold
        # (must be >> max_range so distant real surfaces are not treated as sky).
        if self._capture_source == 'superSC2D':
            self.free_sky_thresh = float(rospy.get_param('~free_sky_thresh_m', 999.0))

        # ===== Reconstruction service: predicted depth on a loopback socket =====
        # 'gt'   : simulator depth (default; behaviour identical to a GT-only run)
        # 'vggt' : depth predicted by an external service (vggt_recon_client.py) that
        #          replaces the simulator depth before back-projection. Everything
        #          downstream (surface shell, min-pool free test, tri-state ruling) is
        #          unchanged; the planner never learns the geometry is predicted.
        self.recon_depth_source = str(rospy.get_param('~recon_depth_source', 'gt')).lower()
        if self.recon_depth_source not in ('gt', 'vggt'):
            rospy.logwarn("[airsim360_pano_bridge] recon_depth_source=%r unknown, using 'gt'",
                          self.recon_depth_source)
            self.recon_depth_source = 'gt'
        self.recon_fallback_to_gt = bool(rospy.get_param('~recon_fallback_to_gt', False))
        # Save the online causal prediction for captured frames (depth_pred/frame_*.exr)
        # so delivery does not need an offline replay (same model, same window order).
        self.save_pred_depth = bool(rospy.get_param('~save_pred_depth', True))
        self._pred_disk_pending = None
        self._pred_status_csv = None
        self._pred_status_writer = None
        # Sky ruling for predicted depth: confidence <= this = sky. A dedicated sky mask
        # (skyseg) is preferred when the service sends one. This threshold is the single
        # most important knob: a depth threshold cannot separate sky from surfaces in a
        # predicted map, and the failure is silent (frontiers disappear).
        self.recon_sky_conf_thresh = float(rospy.get_param('~recon_sky_conf_thresh', 0.20))
        self._recon_client = None
        self._recon_ok = 0
        self._recon_refused = 0
        self._recon_seq = 0
        self._recon_sky_src = ''
        self._recon_raw_m = None      # last prediction in metres (diagnostics)
        self._recon_rgb_frame = None  # RGB of the frame being predicted (kept before disk export consumes it)
        if self.recon_depth_source == 'vggt':
            try:
                # The catkin relay sets __file__ to the source path but leaves sys.path at the
                # devel directory, so the module next to this script must be added explicitly.
                sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
                from vggt_recon_client import ReconClient
                self._recon_client = ReconClient(
                    host=str(rospy.get_param('~recon_server_host', '127.0.0.1')),
                    port=int(rospy.get_param('~recon_server_port', 41460)),
                    timeout_s=float(rospy.get_param('~recon_server_timeout_s', 120.0)),
                    compress=bool(rospy.get_param('~recon_compress', False)))
                info = self._recon_client.wait_ready(
                    attempts=int(rospy.get_param('~recon_server_wait_attempts', 60)),
                    interval_s=float(rospy.get_param('~recon_server_wait_interval_s', 5.0)))
                if info is None:
                    rospy.logerr("[airsim360_pano_bridge] reconstruction service at %s:%d never "
                                 "answered; every window will be refused (no occ/free published)",
                                 self._recon_client.host, self._recon_client.port)
                else:
                    rospy.loginfo("[airsim360_pano_bridge] reconstruction service ready at %s:%d %s",
                                  self._recon_client.host, self._recon_client.port,
                                  {k: info[k] for k in ('frames_seen', 'chunk_size')
                                   if k in info})
            except Exception as e:
                rospy.logerr("[airsim360_pano_bridge] reconstruction client init failed: %s", e)
                self._recon_client = None

        # Reprojection carving: the full-resolution depth map is used as a z-buffer. For each voxel
        # center v within R of the drone, look up the depth d in v's own direction:
        #   r < d - surf -> FREE; r > d (behind the surface) -> stays UNKNOWN; no return (sky)
        #   -> FREE up to sky_cap. Uses the same pose as _depth_to_pointcloud_world (exact inverse).
        #   The OCC surface shell and FREE come from the same test.
        self.reproj_carve_range = float(rospy.get_param('~reproj_carve_range', 100.0))  # voxel sphere radius (m)
        self.reproj_voxel_res = float(rospy.get_param('~reproj_voxel_res', 3.0))         # must equal the planner grid voxel_resolution
        self.reproj_sky_max_dist = float(rospy.get_param('~reproj_sky_max_dist', self.reproj_carve_range))  # free carving distance toward sky (default R; 0 = off)
        # Asymmetric shell: OCC spans surf in front of the depth surface (catches grazing surfaces)
        # and surf_back behind it. The back side adds no coverage and is never cleared by misses,
        # so it is kept thin to avoid leaking into walls.
        self.reproj_surf = float(rospy.get_param('~reproj_surf', self.reproj_voxel_res))      # front half-thickness (m), ~1 voxel
        self.reproj_surf_back = float(rospy.get_param('~reproj_surf_back', 1.0))              # back half-thickness (m); 0 = none
        # Free carving range, independent of the OCC range (defaults to carve_range).
        self.reproj_free_range = float(rospy.get_param('~reproj_free_range', self.reproj_carve_range))
        # Range-limited sensor model: directions whose surface lies beyond max_range (and is not
        # sky) give no return on a real range-limited sensor, i.e. they are free within range.
        # When true, carve them free up to min(R, max_range) like sky. Default false.
        self.reproj_noret_free = bool(rospy.get_param('~reproj_noret_free', False))
        # Free test uses the nearest surface depth in a KxK min-pool around the pixel, so thin
        # grazing surfaces still block free. 1 = single pixel.
        self.reproj_free_pool = int(rospy.get_param('~reproj_free_pool', 1))
        self._reproj_stencil = None            # precomputed relative voxel offsets (translation invariant)
        self._reproj_stencil_key = None

        # ===== ROS publishers =====
        self.scan_pub = rospy.Publisher('/registered_scan', PointCloud2, queue_size=2)
        # Reprojected free voxel centers (world ENU); the planner marks them FREE.
        self.free_voxel_pub = rospy.Publisher('/registered_free_voxels', PointCloud2, queue_size=2)
        # Reprojected surface-shell voxels; the planner applies log-odds hits.
        self.occ_voxel_pub = rospy.Publisher('/registered_occ_voxels', PointCloud2, queue_size=2)
        self.odom_pub = rospy.Publisher('/state_estimation_at_scan', Odometry, queue_size=10)
        self.gt_pub = rospy.Publisher('/recon_planner/gt_occupied_voxels',
                                      PointCloud2, queue_size=1, latch=True)
        # Cross-process mutex: tells drone_controller not to teleport during capture
        # (simPause does not block simSetVehiclePose).
        self.busy_pub = rospy.Publisher('/bridge_busy', Bool, queue_size=1, latch=True)
        self.busy_pub.publish(Bool(False))
        # Lockstep: after teleport + capture of a WP, publish /par/wp_arrived so the planner plans
        # the next one. In teleport_freeze the controller does not send it.
        self._wp_arrived_pub = rospy.Publisher('/par/wp_arrived', Bool, queue_size=1)
        # WP-id handshake: also publish the captured wp_id on /par/wp_captured so each id is captured
        # once. The Bool topic is kept for the controller's physical mode; PAR ignores id < 0.
        self._wp_captured_pub = rospy.Publisher('/par/wp_captured', Int32, queue_size=1)
        self._last_captured_id = -1   # last saved wp_id; a repeated id only re-sends captured
        # teleport_freeze: the bridge performs teleport and capture serially in one tick (avoids
        # topic-based races); the controller only takes off and forwards NED waypoints.
        self._bridge_handles_teleport = (self.timing_mode == 'teleport_freeze')
        # Waypoint FIFO filled by _wp_ned_cb; each tick pops one, teleports and captures.
        self._wp_queue = deque()  # FIFO of (x_ned, y_ned, z_ned, x_enu, y_enu, z_enu, is_final, wp_id)
        self._last_teleport_ned = None  # last teleport target (NED)
        self._pending_wp_lock = threading.Lock()  # guards _wp_queue and _last_teleport_ned
        self._teleport_continue_frames = int(rospy.get_param('~teleport_continue_frames', 1))
        # Precapture: before planning, capture 4 frames along an L-shaped path to give SfM/VGGT
        # initialization a parallax baseline. Injected in _start_main_tick, recorded as wp_kind='precap'.
        self._precapture_enable = bool(rospy.get_param('~precapture_enable', False))
        self._precapture_leg1_m = float(rospy.get_param('~precapture_leg1_m', 5.0))   # straight leg length (per segment)
        self._precapture_leg2_m = float(rospy.get_param('~precapture_leg2_m', 5.0))   # leg length after the 90 deg turn
        self._precapture_remaining = 0   # > 0: the popped wp is tagged 'precap'
        if self._bridge_handles_teleport:
            self.wp_ned_sub = rospy.Subscriber(
                '/airsim360/pending_wp_ned', PointStamped, self._wp_ned_cb, queue_size=1)
            rospy.loginfo("[airsim360_pano_bridge] bridge_handles_teleport=True, "
                          "subscribing /airsim360/pending_wp_ned (continueForFrames=%d, "
                          "continuous_capture_interval=%.2fm)",
                          self._teleport_continue_frames,
                          self.continuous_capture_interval)
        elif self._fly_settle:
            # Physical flight: the controller sends the WP (same format) when the drone is at rest on it.
            self.wp_ned_sub = rospy.Subscriber(
                '/airsim360/settled_wp_ned', PointStamped, self._wp_ned_cb, queue_size=1)
            rospy.loginfo("[airsim360_pano_bridge] fly_settle: capturing on /airsim360/settled_wp_ned")
        # Accumulated cloud (voxel filtered), latched so RViz can subscribe at any time.
        self.scan_accum_pub = rospy.Publisher(
            '/registered_scan_accumulated', PointCloud2, queue_size=1, latch=True)
        self.accum_voxel_size = float(rospy.get_param('~accum_voxel_size', 0.15))
        # false skips accumulation and publishing (RViz-only topic; no effect on planning or capture).
        self._accum_enable = bool(rospy.get_param('~accum_enable', True))
        self._accum_voxel_set = set()
        self._accum_chunks = []      # new voxel center chunks, stacked at publish time
        self._accum_arr = None       # published array (N,3 float32), extended incrementally
        self._accum_cchunks = []     # accum_cmap=rgb: color chunks parallel to _accum_chunks (N,3 uint8)
        self._accum_carr = None
        # Publish every N ticks (1 = every tick). Publishing is cheap (~1 ms per 50k points);
        # per-tick cost is dominated by deduplication, which runs regardless.
        self._accum_publish_interval = int(rospy.get_param('~accum_publish_interval', 1))
        self._accum_tick = 0

        # Publish the bbox pseudo GT after a delay so the planner has subscribed.
        rospy.Timer(rospy.Duration(0.5), self._publish_bbox_pseudo_gt, oneshot=True)

        # ===== Main loop =====
        self._tick_lock = threading.Lock()
        self._tick_count = 0
        self._slow_warn_throttle = 0
        # Event-driven tick (teleport_freeze): a worker thread wakes when a WP is queued, with a
        # watchdog timeout as fallback. Other modes use a timer.
        self._wp_event = threading.Event()
        self._watchdog_period = float(rospy.get_param('~watchdog_period', 2.0))
        self._event_driven = bool(rospy.get_param('~event_driven_tick', True))

        # Delay the tick until takeoff is done (timing control would block takeoff). In
        # teleport_freeze the controller must also have paused the sim first.
        needs_delay = self.timing_mode in ('sim_pause', 'continue_for_time', 'teleport_freeze')
        tick_start_delay = float(rospy.get_param('~tick_start_delay', 10.0)) if needs_delay else 0.5
        # In teleport_freeze, poll simIsPause() instead of sleeping the full delay; on timeout,
        # start anyway. tick_start_poll:=false restores the fixed delay.
        if needs_delay and self.timing_mode == 'teleport_freeze' \
                and bool(rospy.get_param('~tick_start_poll', True)):
            _t0 = time.time()
            _ok = False
            while time.time() - _t0 < tick_start_delay:
                try:
                    if self.client.simIsPause():
                        _ok = True
                        break
                except Exception:
                    pass          # RPC not ready; keep polling until timeout
                time.sleep(0.2)
            _el = time.time() - _t0
            if _ok:
                time.sleep(0.3)   # let disarm/pause settle
                tick_start_delay = 0.05
                rospy.loginfo("[airsim360_pano_bridge] poll ready: sim paused (waited %.2fs, "
                              "instead of fixed %.1fs) → starting tick now", _el,
                              float(rospy.get_param('~tick_start_delay', 10.0)))
            else:
                tick_start_delay = 0.05
                rospy.logwarn("[airsim360_pano_bridge] no simPause(True) after polling %.1fs → "
                              "starting tick on timeout (controller may be faulty)", _el)
        rospy.loginfo("[airsim360_pano_bridge] timing_mode='%s' (continue_time=%.2fs), "
                      "waiting %.1fs for drone takeoff before starting tick",
                      self.timing_mode, self.continue_time, tick_start_delay)
        rospy.Timer(rospy.Duration(tick_start_delay), self._start_main_tick, oneshot=True)

    def _wp_ned_cb(self, msg):
        """Queue a NED waypoint from the controller/PAR (single-point lockstep).

        msg.point = (x_ned, y_ned, z_ned); msg.header.frame_id = 'enu_x;enu_y;enu_z;wp_id[;is_interp]'.
        """
        x_ned = float(msg.point.x)
        y_ned = float(msg.point.y)
        z_ned = float(msg.point.z)
        # frame_id optionally encodes ENU (debug), wp_id, and is_interp (1 = interpolated WP).
        x_enu, y_enu, z_enu = float('nan'), float('nan'), float('nan')
        wp_id = -1
        is_interp = False   # interpolated WP -> is_final=False -> wp_kind='mid'
        try:
            parts = msg.header.frame_id.split(';')
            if len(parts) >= 3:
                x_enu, y_enu, z_enu = float(parts[0]), float(parts[1]), float(parts[2])
            if len(parts) >= 4:
                wp_id = int(float(parts[3]))
            if len(parts) >= 5:
                is_interp = (int(float(parts[4])) == 1)
        except Exception:
            pass

        # (x_ned, y_ned, z_ned, x_enu, y_enu, z_enu, is_final, wp_id); is_final defaults to True.
        target = (x_ned, y_ned, z_ned, x_enu, y_enu, z_enu, (not is_interp), wp_id)
        # Lockstep queue-head protection: while an un-teleported target is queued, drop the new one
        # instead of replacing it, so every queued WP is captured. PAR re-plans from the actual
        # odometry and re-sends. Lockstep lives here because in teleport_freeze the controller
        # does not publish /par/wp_arrived.
        with self._pending_wp_lock:
            if self._wp_queue:
                rospy.loginfo_throttle(2.0,
                    "[airsim360_pano_bridge] lockstep: queue has uncaptured targets, not replacing "
                    "(so sent WPs get captured; dropping this new target, planner resends once queue is empty)")
                return
            self._wp_queue.append(target)
            if wp_id != -2:   # -2 = fly_settle start hover (first map frame), not a PAR wp
                self._par_wp_seq += 1
        # Wake the worker immediately.
        self._wp_event.set()
        return

    def _do_teleport_in_tick(self, wp):
        """Teleport inside the tick. wp = (x_ned, y_ned, z_ned, ...).
        Assumes the drone is disarmed, API control is off and the sim is permanently paused.
        """
        try:
            import airsim
            x_ned, y_ned, z_ned = wp[0], wp[1], wp[2]
            pose = airsim.Pose(
                airsim.Vector3r(x_ned, y_ned, z_ned),
                airsim.Quaternionr(0.0, 0.0, 0.0, 1.0),
            )
            self.client.simSetVehiclePose(pose, True, vehicle_name=self.vehicle)
            # simSetVehiclePose does not reset velocity, so gravity accumulates across
            # continueForFrames and the drone sinks. Zero the kinematics explicitly.
            k = airsim.KinematicsState()
            k.position = airsim.Vector3r(x_ned, y_ned, z_ned)
            k.orientation = airsim.Quaternionr(0.0, 0.0, 0.0, 1.0)
            # KinematicsState() defaults to zero; set explicitly anyway.
            k.linear_velocity = airsim.Vector3r(0.0, 0.0, 0.0)
            k.angular_velocity = airsim.Vector3r(0.0, 0.0, 0.0)
            k.linear_acceleration = airsim.Vector3r(0.0, 0.0, 0.0)
            k.angular_acceleration = airsim.Vector3r(0.0, 0.0, 0.0)
            kin_ok = False
            try:
                self.client.simSetKinematics(k, ignore_collision=True,
                                             vehicle_name=self.vehicle)
                kin_ok = True
            except Exception as e:
                # Without simSetKinematics velocity is not cleared and the drone may sink.
                rospy.logwarn_throttle(10.0,
                    "[airsim360_pano_bridge] simSetKinematics err: %s "
                    "(velocity not cleared, drone may drift down)", e)
            # Advance N frames so the panorama RT reflects the new transform.
            try:
                self.client.simContinueForFrames(self._teleport_continue_frames)
            except Exception as e:
                rospy.logwarn_throttle(10.0,
                    "[airsim360_pano_bridge] simContinueForFrames err: %s", e)
            # Periodically compare actual vs target position (> 0.5 m indicates sinking).
            if self._tick_count % 20 == 0:
                try:
                    s = self.client.getMultirotorState(vehicle_name=self.vehicle)
                    pa = s.kinematics_estimated.position
                    err = ((pa.x_val - x_ned)**2 + (pa.y_val - y_ned)**2
                           + (pa.z_val - z_ned)**2) ** 0.5
                    if err > 0.5:
                        rospy.logwarn(
                            "[airsim360_pano_bridge] teleport err: target NED "
                            "(%.2f,%.2f,%.2f) drone NED (%.2f,%.2f,%.2f) err=%.3fm "
                            "(kin_ok=%s)",
                            x_ned, y_ned, z_ned, pa.x_val, pa.y_val, pa.z_val, err,
                            kin_ok)
                except Exception:
                    pass
        except Exception as e:
            rospy.logwarn_throttle(2.0, "[airsim360_pano_bridge] teleport-in-tick err: %s", e)

    def _start_main_tick(self, _evt):
        rospy.loginfo("[airsim360_pano_bridge] starting main tick @ %.1fHz", self.pano_rate)
        # Initialize _last_teleport_ned from the hover pose once here, to avoid calling
        # getMultirotorState from the subscriber thread.
        try:
            s = self.client.getMultirotorState(vehicle_name=self.vehicle)
            p = s.kinematics_estimated.position
            with self._pending_wp_lock:
                if self._last_teleport_ned is None:
                    self._last_teleport_ned = (float(p.x_val),
                                               float(p.y_val),
                                               float(p.z_val))
            rospy.loginfo("[airsim360_pano_bridge] init last_teleport_ned=%s",
                          self._last_teleport_ned)
        except Exception as e:
            rospy.logwarn("[airsim360_pano_bridge] init last_teleport_ned err: %s", e)

        # Precapture: inject 4 points at spawn height: start, +L1 and +2*L1 along ENU +X (NED +y),
        # then a 90 deg turn +L2 along ENU +Y (NED +x). Heading is fixed (360 deg panorama).
        # Clear early PAR wps so these go first; lockstep drops PAR wps until they are captured.
        if self._precapture_enable and self._bridge_handles_teleport and self._last_teleport_ned is not None:
            sx, sy, sz = self._last_teleport_ned      # NED
            L1, L2 = self._precapture_leg1_m, self._precapture_leg2_m
            p0 = (sx,          sy,          sz, float('nan'), float('nan'), float('nan'), True, -1)  # start (spawn)
            p1 = (sx,          sy + L1,     sz, float('nan'), float('nan'), float('nan'), True, -1)  # straight, A +L1
            p2 = (sx,          sy + 2 * L1, sz, float('nan'), float('nan'), float('nan'), True, -1)  # straight, A +L1
            p3 = (sx + L2,     sy + 2 * L1, sz, float('nan'), float('nan'), float('nan'), True, -1)  # 90 deg turn, B +L2
            with self._pending_wp_lock:
                self._wp_queue.clear()
                self._wp_queue.extend([p0, p1, p2, p3])
                self._precapture_remaining = 4
            rospy.loginfo("[airsim360_pano_bridge] precapture ENABLED: 4 frames @z%.0f "
                          "(straight %.0fm×2 + 90° turn %.0fm, heading change, not yaw) queued; planner takes over after",
                          -sz, L1, L2)
        elif self._precapture_enable:
            rospy.logwarn("[airsim360_pano_bridge] precapture requested but preconditions unmet "
                          "(bridge_handles_teleport=%s, last_teleport_ned=%s), skipped",
                          self._bridge_handles_teleport, self._last_teleport_ned)

        # Event-driven tick in teleport_freeze; set() once to process the precapture queue.
        # Other modes use a timer.
        self._wp_event.set()
        if self._event_driven and self.timing_mode in ('teleport_freeze', 'fly_settle'):
            self._tick_worker_thread = threading.Thread(
                target=self._tick_worker, name='bridge_tick_worker', daemon=True)
            self._tick_worker_thread.start()
            rospy.loginfo("[airsim360_pano_bridge] event-driven tick: worker thread started "
                          "(watchdog=%.1fs, capture fires when a WP is queued)", self._watchdog_period)
        else:
            self.timer = rospy.Timer(rospy.Duration(1.0 / self.pano_rate), self.tick)
            rospy.loginfo("[airsim360_pano_bridge] timer tick @ %.1fHz (not event-driven)", self.pano_rate)

        rospy.loginfo("[airsim360_pano_bridge] init done. exploration bbox: "
                      "X=[%.1f,%.1f] Y=[%.1f,%.1f] Z=[%.1f,%.1f]",
                      self.bbox_min[0], self.bbox_max[0],
                      self.bbox_min[1], self.bbox_max[1],
                      self.bbox_min[2], self.bbox_max[2])

    def _tick_worker(self):
        """Event-driven tick worker; the only caller of tick() in this mode.
        Wakes on _wp_event (set when a WP is queued) or after watchdog_period, so a lost
        handshake cannot deadlock. Exceptions are logged and the loop continues."""
        while not rospy.is_shutdown():
            self._wp_event.wait(timeout=self._watchdog_period)
            self._wp_event.clear()
            try:
                self.tick(None)
            except Exception as e:
                rospy.logwarn_throttle(5.0, "[airsim360_pano_bridge] tick worker err: %s", e)
        rospy.loginfo("[airsim360_pano_bridge] tick worker exited")

    def _precompute_unit_sphere_dirs(self):
        """Precompute ERP pixel (u, v) -> unit direction in the NED body frame
        (x forward, y right, z down), plus the cube-face axis projection max(|dx|,|dy|,|dz|)
        used to convert perspective depth to radial depth (radial = perspective / proj).
        """
        W = self.pano_w
        H = self.pano_h
        if self.downsample_step > 1:
            W = W // self.downsample_step
            H = H // self.downsample_step

        u = np.arange(W, dtype=np.float32)
        v = np.arange(H, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        theta = (uu + 0.5) / W * 2 * np.pi - np.pi   # azimuth
        phi = np.pi / 2 - (vv + 0.5) / H * np.pi      # elevation

        cp = np.cos(phi)
        sp = np.sin(phi)
        ct = np.cos(theta)
        st = np.sin(theta)

        # NED body unit vectors (forward/right/down)
        ux = (cp * ct).astype(np.float32)
        uy = (cp * st).astype(np.float32)
        uz = (-sp).astype(np.float32)

        self._unit_x_ned = ux
        self._unit_y_ned = uy
        self._unit_z_ned = uz

        # Cube-face axis projection per pixel: radial = perspective / face_axis_proj.
        self._face_axis_proj = np.maximum(
            np.maximum(np.abs(ux), np.abs(uy)),
            np.abs(uz)
        ).astype(np.float32)
        # Guard against division by zero.
        self._face_axis_proj = np.maximum(self._face_axis_proj, 1e-6)

    def _write_meta_json(self):
        """Write meta.json for offline consumers (resolution, back-projection formula).

        Depth is radial meters along the ERP ray from the drone center, so no intrinsics K
        are needed; see depth_to_pointcloud_formula.
        """
        meta = {
            'version': 'far-capture-v1',
            'note': 'Bridge disk export. The planner emits sparse waypoints; between them the bridge '
                    'inserts a teleport+capture point every continuous_capture_interval_m '
                    'metres. RGB, depth and pose of each frame are fully synchronized '
                    '(same game tick, drone disarmed + simPause(True), zero drift).',
            'pano_width': int(self.pano_w),
            'pano_height': int(self.pano_h),
            'pano_downsample_step_for_ros_only': int(self.downsample_step),
            'note_disk_resolution': ('Disk RGB and depth use the full pano_width x pano_height ' +
                                     '({}x{}, same as simSetPanoramaResolution); ' +
                                     'pano_downsample_step applies only to the ROS publish path').format(
                                         int(self.pano_w), int(self.pano_h)),
            # 'superSC2D' (plugin, RGB and depth from one source, radial meters) / 'panorama_6cams' (legacy BP)
            'capture_source': self._capture_source,
            'rgb_format': 'erp_bgr_uint8_png',
            'rgb_filename_pattern': 'rgb/frame_{frame_idx:06d}.png',
            'rgb_camera_name': ('superSC2D:%s' % self._pano_cam_tag
                                if self._capture_source == 'superSC2D' else 'panorama_original'),
            'depth_format': ('erp_radial_meters_float32_exr' if self._depth_save_fmt == 'exr'
                             else 'erp_radial_meters_float32_npy'),
            'depth_filename_pattern': ('depth/frame_{frame_idx:06d}.exr'
                                       if self._depth_save_fmt == 'exr'
                                       else 'depth/frame_{frame_idx:06d}.npy'),
            'depth_camera_name': ('superSC2D:%s' % self._pano_cam_tag
                                  if self._capture_source == 'superSC2D' else 'panorama_depth'),
            'depth_unit': 'radial_meters_from_drone_center',
            # Sky / max valid distance (m): legacy BP = depth_scale; superSC2D sky sentinel = 1000 m.
            'depth_max_valid_distance_m': (1000.0 if self._capture_source == 'superSC2D'
                                           else float(self.depth_scale)),
            'depth_max_range_used_m': float(self.max_range),
            'depth_min_range_used_m': float(self.min_range),
            'world_frame': 'ENU (x=East, y=North, z=Up), origin = AirSim PlayerStart',
            'drone_pose_in_csv': 'x_enu/y_enu/z_enu in world ENU, quaternion is NED body→world (AirSim native)',
            'depth_to_pointcloud_formula': {
                'step_1_erp_pixel_to_unit_sphere': 'theta = (u+0.5)/W * 2*pi - pi; phi = pi/2 - (v+0.5)/H * pi; d_body_ned = (cos(phi)*cos(theta), cos(phi)*sin(theta), -sin(phi))',
                'step_2_scale_by_depth': 'pt_body_ned = depth_m * d_body_ned',
                'step_3_apply_drone_rotation': 'pt_world_ned = quat_ned_body2world.apply(pt_body_ned)  # scipy Rotation.from_quat([qx,qy,qz,qw]).apply',
                'step_4_ned_to_enu_plus_translate': 'pt_world_enu = (pt_world_ned.y + drone_x_enu, pt_world_ned.x + drone_y_enu, -pt_world_ned.z + drone_z_enu)',
                'note': ('Panoramic ERP radial-metre depth; reprojection needs only W/H and the formula above, no camera intrinsics K. ' +
                         ('superSC2D: skip depth==0 (invalid) or depth>=~1000 (sky/invalid sentinel); depth is nearest-neighbour stitched, no mixed edge pixels.'
                          if self._capture_source == 'superSC2D'
                          else 'panorama_6cams (legacy BP): skip depth==0 (invalid) or ==depth_max_valid_distance_m (sky).')),
            },
            'wp_kind_semantics': {
                'init': 'hover frames after bridge start, before the planner sends any waypoint',
                'mid':  'linearly interpolated capture points between sparse planner waypoints (dense sampling)',
                'final': 'planner-chosen waypoint endpoints (representative views for reconstruction)',
                'precap': 'L-shaped pre-capture points before planning (for SfM/VGGT initialization)',
            },
            # Online predicted depth saved beside rgb/depth when recon_depth_source=vggt.
            'depth_pred_format': ('erp_radial_meters_float32_exr' if self._depth_save_fmt == 'exr'
                                  else 'erp_radial_meters_float32_npy'),
            'depth_pred_filename_pattern': ('depth_pred/frame_{frame_idx:06d}.exr'
                                            if self._depth_save_fmt == 'exr'
                                            else 'depth_pred/frame_{frame_idx:06d}.npy'),
            'depth_pred_status_file': 'depth_pred/pred_status.csv',
            'depth_pred_note': ('Written for captured frames with a valid causal prediction when '
                                'recon_depth_source=vggt and save_pred_depth=true; frames refused by '
                                'the sliding window (e.g. the first single-frame window) have no depth '
                                'file and are recorded in pred_status.csv. Sky mask / confidence <= '
                                'recon_sky_conf_thresh and non-finite values are set to 1000.0 m.'),
            'depth_pred_sky_sentinel_m': _PRED_SKY_SENTINEL_M,
            'continuous_capture_interval_m': float(self.continuous_capture_interval),
            'pano_rate_hz': float(self.pano_rate),
            'scene_bbox_enu': {
                'min': self.bbox_min,
                'max': self.bbox_max,
            },
            # ENU origin = PlayerStart; its UE world position (cm) allows mapping poses back to UE.
            'player_start_ue_cm': self._player_start_ue_cm,
            'enu_to_ue_formula': ('UE_x = enu_y*100 + ps_x; UE_y = enu_x*100 + ps_y; UE_z = enu_z*100 + ps_z '
                                  '(ps = player_start_ue_cm; same as calib_scene_bbox.py)'),
            'timing_mode': self.timing_mode,
            'depth_scale_aka_ue_shader_MAX_VALID_DISTANCE': float(self.depth_scale),
        }
        try:
            path = os.path.join(self.capture_to_disk_dir, 'meta.json')
            with open(path, 'w') as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
            rospy.loginfo("[airsim360_pano_bridge] wrote %s", path)
        except Exception as e:
            rospy.logwarn("[airsim360_pano_bridge] meta.json write err: %s", e)

    def _capture_rgb_panorama(self):
        """Capture the panorama_original RGB ERP; returns BGR uint8 (H, W, 3) or None.
        Expects the sim to be paused so the image matches the depth frame."""
        # superSC2D: RGB was already fetched together with the depth frame.
        if self._capture_source == 'superSC2D':
            img = self._pano_rgb_cache
            self._pano_rgb_cache = None
            return img
        try:
            self.client.client.call("simTriggerPanoramaCapture",
                                    "panorama_original", self.vehicle)
            responses = self.client.simGetImages([
                airsim.ImageRequest("panorama_original", airsim.ImageType.Scene,
                                    False, False)  # uint8 BGR, no compress
            ])
            if not responses or responses[0].width == 0:
                return None
            r = responses[0]
            expected = r.width * r.height * 3
            if len(r.image_data_uint8) < expected:
                return None
            img = np.frombuffer(r.image_data_uint8, dtype=np.uint8
                                ).reshape(r.height, r.width, 3)
            return img
        except Exception as e:
            rospy.logwarn_throttle(5.0,
                "[airsim360_pano_bridge] RGB pano capture err: %s", e)
            return None

    def _save_frame_to_disk(self, rgb_bgr, depth_norm, pos_enu, quat_xyzw_ned, stamp,
                             wp_kind, par_wp_seq):
        """Save one frame (rgb png + depth + poses.csv row).
        rgb_bgr may be None; depth and pose are still written."""
        try:
            # Skip byte-identical frames (stale RT / init hover) so rgb, depth and poses.csv stay
            # aligned. Hash RGB if available, else depth.
            _hash_src = rgb_bgr if rgb_bgr is not None else depth_norm
            if _hash_src is not None:
                _fh = hashlib.md5(np.ascontiguousarray(_hash_src).tobytes()).hexdigest()
                if _fh == self._last_saved_frame_md5:
                    rospy.loginfo_throttle(5.0,
                        "[airsim360_pano_bridge] skip duplicate frame "
                        "(md5 identical to prev saved; stale RT / init hover)")
                    return
                self._last_saved_frame_md5 = _fh
            idx = self._disk_frame_idx
            # depth -> radial meters, float32
            depth_m = (depth_norm * self.depth_scale).astype(np.float32)
            # RGB png
            if rgb_bgr is not None and _CV2_OK:
                rgb_path = os.path.join(self.capture_to_disk_dir,
                                        'rgb', 'frame_{:06d}.png'.format(idx))
                _cv2.imwrite(rgb_path, rgb_bgr)
            # Depth exr (float32 radial meters) or npy fallback
            if self._depth_save_fmt == 'exr':
                depth_path = os.path.join(self.capture_to_disk_dir,
                                          'depth', 'frame_{:06d}.exr'.format(idx))
                ok = _cv2.imwrite(depth_path, depth_m)
                if not ok:
                    # EXR write failed; fall back to npy
                    np.save(os.path.join(self.capture_to_disk_dir,
                                         'depth', 'frame_{:06d}.npy'.format(idx)),
                            depth_m)
            else:
                depth_path = os.path.join(self.capture_to_disk_dir,
                                          'depth', 'frame_{:06d}.npy'.format(idx))
                np.save(depth_path, depth_m)
            # poses.csv
            t_unix = stamp.to_sec() if hasattr(stamp, 'to_sec') else float(stamp)
            self._disk_poses_writer.writerow([
                '{:06d}'.format(idx),
                '{:.6f}'.format(t_unix),
                '{:.4f}'.format(float(pos_enu[0])),
                '{:.4f}'.format(float(pos_enu[1])),
                '{:.4f}'.format(float(pos_enu[2])),
                '{:.6f}'.format(float(quat_xyzw_ned[0])),
                '{:.6f}'.format(float(quat_xyzw_ned[1])),
                '{:.6f}'.format(float(quat_xyzw_ned[2])),
                '{:.6f}'.format(float(quat_xyzw_ned[3])),
                wp_kind,
                str(par_wp_seq),
                # capture quality (same tick); empty when not measured (teleport modes)
                ('{:.3f}'.format(self._cap_quality[0]) if self._cap_quality else ''),
                ('{:.3f}'.format(self._cap_quality[1]) if self._cap_quality else ''),
                ('{:.3f}'.format(self._cap_quality[2]) if self._cap_quality else ''),
                ('{:.3f}'.format(self._cap_quality[3]) if self._cap_quality else ''),
            ])
            # Online predicted depth EXR + per-frame prediction status.
            if self.recon_depth_source == 'vggt' and self.save_pred_depth:
                self._save_pred_frame_to_disk(idx, wp_kind)
            # Flush every frame so the CSV stays aligned with images on SIGKILL.
            self._disk_poses_csv.flush()
            self._disk_frame_idx += 1
        except Exception as e:
            rospy.logwarn_throttle(5.0,
                "[airsim360_pano_bridge] frame save err: %s", e)

    def _init_pred_disk_files(self):
        pred_dir = os.path.join(self.capture_to_disk_dir, 'depth_pred')
        os.makedirs(pred_dir, exist_ok=True)
        if self._pred_status_csv is None:
            csv_path = os.path.join(pred_dir, 'pred_status.csv')
            self._pred_status_csv = open(csv_path, 'w', buffering=1)
            self._pred_status_writer = _csv.writer(self._pred_status_csv)
            self._pred_status_writer.writerow([
                'frame_idx', 'seq', 'wp_kind', 'has_depth', 'reason', 'write_allowed',
                'window_frames', 'sky_src', 'latency_s', 'valid_fraction',
                'depth_min_m', 'depth_max_m', 'exr_ok', 'file'])

    def _save_pred_frame_to_disk(self, idx, wp_kind):
        pending = self._pred_disk_pending
        self._pred_disk_pending = None
        try:
            self._init_pred_disk_files()
            if pending is None:
                return
            d = pending.get('depth')
            exr_ok = ''
            rel_file = ''
            valid_frac = min_m = max_m = ''
            if d is not None:
                ext = 'exr' if self._depth_save_fmt == 'exr' else 'npy'
                rel_file = 'depth_pred/frame_{:06d}.{}'.format(idx, ext)
                outp = os.path.join(self.capture_to_disk_dir, rel_file)
                if ext == 'exr':
                    exr_ok = bool(_cv2.imwrite(outp, d))
                else:
                    np.save(outp, d)
                    exr_ok = True
                valid = np.isfinite(d) & (d < 999.0)
                valid_frac = '{:.4f}'.format(float(valid.mean()))
                if valid.any():
                    min_m = '{:.2f}'.format(float(d[valid].min()))
                    max_m = '{:.2f}'.format(float(d[valid].max()))
            self._pred_status_writer.writerow([
                '{:06d}'.format(idx), pending.get('seq', ''),
                wp_kind, '1' if d is not None else '0',
                pending.get('reason', ''), pending.get('write_allowed', ''),
                pending.get('window_frames', ''), pending.get('sky_src', ''),
                pending.get('latency_s', ''), valid_frac, min_m, max_m,
                str(bool(exr_ok)) if exr_ok != '' else '', rel_file])
            self._pred_status_csv.flush()
        except Exception as e:
            rospy.logwarn_throttle(5.0,
                "[airsim360_pano_bridge] depth_pred disk save err: %s", e)

    def _publish_bbox_pseudo_gt(self, _evt):
        """Publish the 8 bbox corners (latched) so the planner's gt_cb derives the configured bbox."""
        bmin, bmax = self.bbox_min, self.bbox_max
        corners = np.array([
            (x, y, z) for x in (bmin[0], bmax[0])
            for y in (bmin[1], bmax[1])
            for z in (bmin[2], bmax[2])
        ], dtype=np.float32)
        msg = make_pointcloud_xyz(corners, self.world_frame, rospy.Time.now())
        self.gt_pub.publish(msg)
        rospy.loginfo("[airsim360_pano_bridge] published bbox-only pseudo GT (8 corners) "
                      "→ /recon_planner/gt_occupied_voxels")

    def _get_panorama_depth(self):
        """Trigger a capture and fetch the panorama depth.

        Returns (depth_norm_ds, depth_norm_raw): the downsampled array for ROS / point cloud and
        the full-resolution array for disk export (the same array when downsample_step=1).
        Assumes the sim is paused as required by timing_mode.
        """
        # superSC2D: a single RPC returns depth + RGB + pose.
        if self._capture_source == 'superSC2D':
            return self._capture_pano_superSC2D()
        self.client.client.call("simTriggerPanoramaCapture", "panorama_depth", self.vehicle)
        responses = self.client.simGetImages([
            airsim.ImageRequest("panorama_depth", airsim.ImageType.Scene,
                                pixels_as_float=True, compress=False)
        ])
        if not responses or responses[0].width == 0:
            return None, None
        r = responses[0]
        # image_data_float is always empty; reinterpret image_data_uint8 as float32.
        n_bytes = len(r.image_data_uint8)
        if n_bytes // 4 != r.width * r.height:
            rospy.logwarn_throttle(5.0,
                "[airsim360_pano_bridge] depth buffer size mismatch: %d bytes != %d expected",
                n_bytes, r.width * r.height * 4)
            return None, None
        depth_norm_raw = np.frombuffer(r.image_data_uint8, dtype=np.float32
                                       ).reshape(r.height, r.width)
        if self.downsample_step > 1:
            depth_norm_ds = depth_norm_raw[::self.downsample_step, ::self.downsample_step]
        else:
            depth_norm_ds = depth_norm_raw
        # Render-time pose: C++ fills the body NED pose into the response
        # (camera_position/orientation). Default values (zero position, identity quaternion) mean
        # it was not filled (external camera / old firmware) -> marked invalid, tick falls back.
        self._render_pose_valid = False
        try:
            cp = r.camera_position
            cq = r.camera_orientation
            _pos_enu = np.array([cp.y_val, cp.x_val, -cp.z_val], dtype=np.float32)
            _quat_xyzw_ned = np.array([cq.x_val, cq.y_val, cq.z_val, cq.w_val], dtype=np.float32)
            _is_default = (abs(cp.x_val) < 1e-9 and abs(cp.y_val) < 1e-9 and abs(cp.z_val) < 1e-9
                           and abs(cq.w_val - 1.0) < 1e-9
                           and abs(cq.x_val) < 1e-9 and abs(cq.y_val) < 1e-9 and abs(cq.z_val) < 1e-9)
            if not _is_default:
                self._render_pose_pos_enu = _pos_enu
                self._render_pose_quat_xyzw_ned = _quat_xyzw_ned
                self._render_pose_valid = True
        except Exception:
            pass
        return depth_norm_ds, depth_norm_raw

    def _capture_pano_superSC2D(self):
        """SuperSC2D capture: one simCapturePanoramaFrame RPC returns ERP depth (radial meters,
        float32), RGB (BGR uint8) and render-time kinematics (NED). Returns (depth_ds, depth_raw)
        in meters (depth_scale is 1.0); RGB is cached in self._pano_rgb_cache."""
        try:
            res = self.client.client.call("simCapturePanoramaFrame",
                                          self.vehicle, self._pano_cam_tag)
        except Exception as e:
            rospy.logwarn_throttle(5.0,
                "[airsim360_pano_bridge] simCapturePanoramaFrame err: %s", e)
            return None, None
        # PanoFrameResult msgpack array: [ok, ts, w, h, color_bytes, depth_bytes, state_ned]
        if not res or int(res[0]) == 0:
            rospy.logwarn_throttle(5.0, "[airsim360_pano_bridge] pano frame ok=0 (SuperSC2D not ready?)")
            return None, None
        w, h = int(res[2]), int(res[3])
        color_bytes, depth_bytes = res[4], res[5]
        state = res[6] if len(res) > 6 else None
        if w <= 0 or h <= 0 or depth_bytes is None or len(depth_bytes) < w * h * 4:
            rospy.logwarn_throttle(5.0,
                "[airsim360_pano_bridge] pano frame size mismatch w=%d h=%d dbytes=%s",
                w, h, (len(depth_bytes) if depth_bytes is not None else None))
            return None, None
        # Resolution is set by the UE component and may differ from pano_w/h; adopt it and
        # rebuild the unit-sphere directions.
        if w != self.pano_w or h != self.pano_h:
            rospy.loginfo("[airsim360_pano_bridge] superSC2D pano returned %dx%d (was pano_w/h=%dx%d) "
                          "→ updating and rebuilding reprojection directions", w, h, self.pano_w, self.pano_h)
            self.pano_w = w
            self.pano_h = h
            self._precompute_unit_sphere_dirs()
            # meta.json was written with the old resolution; rewrite it.
            if self._disk_export_enabled:
                try:
                    self._write_meta_json()
                except Exception as e:
                    rospy.logwarn("[airsim360_pano_bridge] meta.json rewrite failed: %s", e)
        # Depth: radial meters float32 (sky ~1000 or invalid 0, removed by min/max_range)
        depth_norm_raw = np.frombuffer(depth_bytes, dtype=np.float32).reshape(h, w).copy()
        # RGB: BGR uint8 W*H*3; None if missing or size mismatch (depth still usable)
        self._pano_rgb_cache = None
        if color_bytes is not None and len(color_bytes) >= w * h * 3:
            self._pano_rgb_cache = (np.frombuffer(color_bytes, dtype=np.uint8)[:w * h * 3]
                                    .reshape(h, w, 3).copy())
        # Downsample (same as the legacy path)
        if self.downsample_step > 1:
            depth_norm_ds = depth_norm_raw[::self.downsample_step, ::self.downsample_step]
        else:
            depth_norm_ds = depth_norm_raw
        # Render-time pose (state_ned = [px,py,pz, qx,qy,qz,qw, ...]); the frozen pose in teleport_freeze
        self._render_pose_valid = False
        try:
            if state is not None and len(state) >= 7:
                px, py, pz = float(state[0]), float(state[1]), float(state[2])
                qx, qy, qz, qw = float(state[3]), float(state[4]), float(state[5]), float(state[6])
                self._render_pose_pos_enu = np.array([py, px, -pz], dtype=np.float32)
                self._render_pose_quat_xyzw_ned = np.array([qx, qy, qz, qw], dtype=np.float32)
                self._render_pose_valid = True
        except Exception:
            pass
        return depth_norm_ds, depth_norm_raw

    @staticmethod
    def _yaw_only_quat(quat_xyzw_ned):
        """Reduce a NED body->world quaternion to its yaw component (about NED z/down).
        Used when the ERP is leveled: camera pitch/roll are 0 and only yaw follows the body."""
        qx, qy, qz, qw = (float(quat_xyzw_ned[0]), float(quat_xyzw_ned[1]),
                          float(quat_xyzw_ned[2]), float(quat_xyzw_ned[3]))
        # NED yaw = atan2(2(qw*qz + qx*qy), 1 - 2(qy^2 + qz^2))
        yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        h = 0.5 * yaw
        return np.array([0.0, 0.0, np.sin(h), np.cos(h)], dtype=np.float32)

    def _accum_point_rgb(self, pt_idx, rgb_bgr):
        """accum_cmap=rgb: RGB colors (N,3 uint8) for points pt_idx of the last cloud, found by
        mapping their depth pixel (from _last_pc_pix) onto the RGB image. Gray if no RGB."""
        n = int(pt_idx.shape[0])
        pix = getattr(self, '_last_pc_pix', None)
        if rgb_bgr is None or pix is None or rgb_bgr.ndim != 3:
            return np.full((n, 3), 128, dtype=np.uint8)
        flat, (dh, dw) = pix
        f = flat[pt_idx]
        rh, rw = rgb_bgr.shape[:2]
        rows = np.clip(((f // dw) * rh + rh // 2) // dh, 0, rh - 1)
        cols = np.clip(((f % dw) * rw + rw // 2) // dw, 0, rw - 1)
        return rgb_bgr[rows, cols][:, ::-1].astype(np.uint8)   # BGR → RGB

    def _depth_to_pointcloud_world(self, depth_norm, drone_pos_enu, drone_quat_xyzw_ned):
        """
        depth_norm (H, W) -> world ENU point cloud (N, 3).

        drone_quat_xyzw_ned: body->world rotation in NED, [x, y, z, w] (scipy / AirSim order).
        """
        # 1. depth -> radial meters
        depth_m = (depth_norm * self.depth_scale).astype(np.float32)
        valid_face_mask = np.ones_like(self._face_axis_proj, dtype=bool)

        # 2. Body-frame NED points (unit direction x depth)
        x_body = (depth_m * self._unit_x_ned).ravel()
        y_body = (depth_m * self._unit_y_ned).ravel()
        z_body = (depth_m * self._unit_z_ned).ravel()
        pts_body_ned = np.stack([x_body, y_body, z_body], axis=-1)  # (N, 3)

        # Rotate body->world; otherwise points are misplaced when the drone tilts.
        if drone_quat_xyzw_ned is not None and self.apply_orientation:
            try:
                from scipy.spatial.transform import Rotation as R
                rot = R.from_quat(drone_quat_xyzw_ned)
                # quat_mode: 'body2world' (active) or 'world2body' (inverse)
                if self.quat_mode == 'world2body':
                    pts_world_ned = rot.inv().apply(pts_body_ned)
                else:
                    pts_world_ned = rot.apply(pts_body_ned)
            except Exception as e:
                rospy.logwarn_throttle(10.0, "[airsim360_pano_bridge] rotation err: %s", e)
                pts_world_ned = pts_body_ned
        else:
            pts_world_ned = pts_body_ned

        # 3. NED -> ENU and translate to world
        # ENU.x = NED.y, ENU.y = NED.x, ENU.z = -NED.z
        x_world = pts_world_ned[:, 1] + drone_pos_enu[0]
        y_world = pts_world_ned[:, 0] + drone_pos_enu[1]
        z_world = -pts_world_ned[:, 2] + drone_pos_enu[2]

        pts = np.stack([x_world, y_world, z_world], axis=-1).astype(np.float32)
        d = depth_m.ravel()

        # 4. Validity: finite, within (min_range, max_range) (drops invalid 0 and sky),
        #    and above z_min_ground.
        valid = (np.isfinite(d)
                 & (d > self.min_range)
                 & (d < self.max_range)
                 & valid_face_mask.ravel())
        if self.z_min_ground > 0:
            valid &= (z_world.ravel() > self.z_min_ground)
        # Grazing-floor gate: drop points > 1 m below the drone beyond the horizontal distance
        # threshold. Walls, near floor and upward points are unaffected.
        if self.ground_grazing_max_hdist > 0:
            dz = drone_pos_enu[2] - z_world          # > 0: point below the drone
            hdist = np.sqrt((x_world - drone_pos_enu[0]) ** 2
                            + (y_world - drone_pos_enu[1]) ** 2)
            grazing_far = (dz > 1.0) & (hdist > self.ground_grazing_max_hdist)
            valid &= ~grazing_far
        # bbox clip (margin >= 0): otherwise out-of-bbox structures seen near the boundary become
        # OCC and the boundary stays under-covered. Affects only the planning cloud, not disk depth.
        if self.bbox_clip_margin >= 0.0:
            m = self.bbox_clip_margin
            xw = x_world.ravel(); yw = y_world.ravel(); zw = z_world.ravel()
            valid &= ((xw >= self.bbox_min[0] - m) & (xw <= self.bbox_max[0] + m)
                      & (yw >= self.bbox_min[1] - m) & (yw <= self.bbox_max[1] + m)
                      & (zw >= self.bbox_min[2] - m) & (zw <= self.bbox_max[2] + m))
        if getattr(self, '_accum_rgb_mode', False):   # true-color mode: keep depth pixel indices of valid points
            self._last_pc_pix = (np.flatnonzero(valid), depth_m.shape)
        return pts[valid]

    def _apply_recon_depth(self, depth_gt, drone_pos_enu, drone_quat_xyzw_ned):
        """Ask the reconstruction service for one window and return (depth_m, skip).

        skip=True means this window is unusable (write gate closed / window of one frame /
        service unavailable): the caller must publish no occupied or free voxels. skip=False
        returns predicted radial metres, same shape and unit as the simulator depth, so it
        substitutes directly in the existing pipeline.

        Sky ruling uses the model's confidence (or its sky mask), never a depth threshold:
        a predicted map gives a finite small value where truth has the ~1000 m sentinel, so
        a depth threshold turns the sky into a wall a few metres away, free carving stops,
        frontiers vanish and the planner quietly reports completion.
        """
        seq = self._recon_seq
        self._pred_disk_pending = {'seq': seq, 'depth': None, 'reason': '',
                                   'write_allowed': '', 'window_frames': '',
                                   'latency_s': '', 'sky_src': ''}
        if self._recon_client is None:
            self._recon_refused += 1
            self._pred_disk_pending['reason'] = 'service_unavailable'
            return (depth_gt, not self.recon_fallback_to_gt)
        rgb = (self._recon_rgb_frame if self._recon_rgb_frame is not None
               else self._pano_rgb_cache)
        if rgb is None:
            rospy.logwarn_throttle(10.0,
                "[FAR-RECON] no RGB for this frame (capture_source != superSC2D or the RPC "
                "returned no color); cannot predict")
            self._recon_refused += 1
            self._pred_disk_pending['reason'] = 'no_rgb'
            return (depth_gt, not self.recon_fallback_to_gt)

        # The panorama is level, so only yaw is meaningful. Same expression as the poses.csv
        # export, so the service rebuilds the same camera-to-world as the offline path.
        yaw_rad = 0.0
        try:
            if drone_quat_xyzw_ned is not None:
                qx, qy, qz, qw = (float(drone_quat_xyzw_ned[0]), float(drone_quat_xyzw_ned[1]),
                                  float(drone_quat_xyzw_ned[2]), float(drone_quat_xyzw_ned[3]))
                yaw_rad = float(np.arctan2(2.0 * (qw * qz + qx * qy),
                                           1.0 - 2.0 * (qy * qy + qz * qz)))
        except Exception:
            yaw_rad = 0.0

        # A long-lived reconstruction process may still hold the previous flight.
        # Retry the reset if the service was unavailable during startup.
        if self._recon_seq == 0 and not self._recon_client.reset():
            self._recon_refused += 1
            self._pred_disk_pending['reason'] = 'reset_failed'
            rospy.logwarn_throttle(5.0, "[FAR-RECON] could not reset flight state")
            return (depth_gt, not self.recon_fallback_to_gt)

        depth_pred, flags = self._recon_client.predict_depth(
            rgb, drone_pos_enu, yaw_rad, self._recon_seq)
        self._recon_seq += 1
        if depth_pred is None:
            self._recon_refused += 1
            reason = flags.get('reason') or flags.get('error') or 'write_gate_closed'
            self._pred_disk_pending.update({
                'reason': reason,
                'write_allowed': flags.get('write_allowed', ''),
                'window_frames': flags.get('window_frames', ''),
                'latency_s': flags.get('latency_s', '')})
            rospy.logwarn_throttle(5.0,
                "[FAR-RECON] prediction unavailable (%s) -> this window %s; ok=%d refused=%d",
                reason,
                ("falls back to GT" if self.recon_fallback_to_gt else "publishes no occ/free"),
                self._recon_ok, self._recon_refused)
            return (depth_gt, not self.recon_fallback_to_gt)

        if depth_pred.shape != tuple(np.shape(depth_gt)):
            rospy.logwarn_throttle(5.0,
                "[FAR-RECON] predicted shape %s != GT %s, dropping this window",
                depth_pred.shape, np.shape(depth_gt))
            self._recon_refused += 1
            self._pred_disk_pending['reason'] = 'shape_mismatch'
            return (depth_gt, not self.recon_fallback_to_gt)

        self._recon_raw_m = depth_pred
        sentinel = float(self.free_sky_thresh)
        carve = depth_pred.astype(np.float32, copy=True)
        # Sky: prefer the dedicated mask (measured F1 ~0.98); fall back to the confidence
        # threshold (~0.89). Refuse the window if neither exists -- a depth threshold
        # (~0.25) loses the frontiers silently, which looks like "the planner finished".
        sky_mask = flags.get('sky_mask')
        sky_src = 'skyseg'
        if sky_mask is None or getattr(sky_mask, 'shape', None) != carve.shape:
            conf = flags.get('confidence_map')
            if conf is None or getattr(conf, 'shape', None) != carve.shape:
                rospy.logwarn_throttle(10.0,
                    "[FAR-RECON] service sent neither a sky mask nor a usable confidence map "
                    "-> this window publishes no occ/free")
                self._recon_refused += 1
                self._pred_disk_pending['reason'] = 'no_sky_mask_or_conf'
                return (depth_gt, True)
            sky_mask = conf <= float(self.recon_sky_conf_thresh)
            sky_src = 'conf<=%.2f' % self.recon_sky_conf_thresh
        self._recon_sky_src = sky_src
        if self.save_pred_depth and self._pred_disk_pending is not None:
            # Same convention as the offline dump: sky mask / confidence sky and
            # non-finite values -> 1000.0 m; everything else stays the raw model depth.
            d_save = np.asarray(depth_pred, dtype=np.float32).copy()
            d_save[sky_mask] = _PRED_SKY_SENTINEL_M
            d_save[~np.isfinite(d_save)] = _PRED_SKY_SENTINEL_M
            self._pred_disk_pending.update({
                'depth': d_save,
                'reason': '',
                'write_allowed': flags.get('write_allowed', ''),
                'window_frames': flags.get('window_frames', ''),
                'latency_s': flags.get('latency_s', ''),
                'sky_src': sky_src})
        # Pin sky to the sentinel so is_sky downstream is unchanged: free carving still
        # runs along the sky up to sky_cap and frontiers still form.
        carve[sky_mask] = sentinel
        # Non-finite values also become the sentinel: NaN compares False everywhere and
        # would silently turn those directions into "neither sky nor surface".
        carve[~np.isfinite(carve)] = sentinel
        # Out-of-range is NOT sky: a predicted finite value at 150 m is still a measurement,
        # just beyond what we consume; leaving it finite keeps the voxel UNKNOWN.
        self._recon_ok += 1
        rospy.loginfo_throttle(5.0,
            "[FAR-RECON] frame=%d depth %.1f..%.1f m sky(%s)=%.0f%% lat=%.2fs ok=%d refused=%d",
            self._recon_seq - 1, float(np.percentile(carve, 1)), float(np.percentile(carve, 99)),
            sky_src, 100.0 * float(sky_mask.mean()),
            float(flags.get('latency_s', 0.0) or 0.0), self._recon_ok, self._recon_refused)
        return (carve, False)

    def _reproject_free_voxels(self, depth_norm, drone_pos_enu, drone_quat_xyzw_ned):
        """Reprojection carving with the depth map as a z-buffer.
        For each voxel center v (world ENU) within R of the drone, look up depth d in v's direction:
          r <= d - surf                  -> FREE (in front of the surface)
          d - surf < r <= d + surf_back  -> OCC (surface shell)
          r > d + surf_back              -> untouched (occluded, stays UNKNOWN)
          no return (sky)                -> FREE up to sky_cap
        This is the exact inverse of _depth_to_pointcloud_world with the same pose. Pass the
        full-resolution depth (independent of downsample_step).
        Returns (occ_fv, free_fv): voxel centers in world ENU."""
        if depth_norm is None or depth_norm.ndim != 2:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
        res = float(self.reproj_voxel_res)
        R = float(self.reproj_carve_range)
        o = np.asarray(drone_pos_enu, dtype=np.float32)
        # Relative voxel offset stencil (computed once, reused as the drone moves)
        key = (round(res, 4), round(R, 3))
        if self._reproj_stencil is None or self._reproj_stencil_key != key:
            n = int(R / res)
            ax = np.arange(-n, n + 1, dtype=np.int64)
            gx, gy, gz = np.meshgrid(ax, ax, ax, indexing='ij')
            off = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)   # (M,3) int voxel offsets
            rr = np.linalg.norm(off.astype(np.float32) * res, axis=1)
            self._reproj_stencil = off[(rr > res * 0.5) & (rr <= R)]
            self._reproj_stencil_key = key
        off = self._reproj_stencil
        # Voxel centers (world ENU): (floor(o/res) + off + 0.5) * res
        o_idx = np.floor(o / res).astype(np.int64)
        vidx = o_idx[None, :] + off
        vcenter = (vidx.astype(np.float32) + 0.5) * res
        rel_enu = vcenter - o[None, :]
        r = np.linalg.norm(rel_enu, axis=1)
        # ENU -> NED: NED = (ENU.y, ENU.x, -ENU.z)
        rel_ned = np.stack([rel_enu[:, 1], rel_enu[:, 0], -rel_enu[:, 2]], axis=-1)
        # world_ned -> body_ned: inverse of the forward rot.apply(body)
        if drone_quat_xyzw_ned is not None and self.apply_orientation:
            try:
                from scipy.spatial.transform import Rotation as _Rot
                rot = _Rot.from_quat(drone_quat_xyzw_ned)
                rel_body = (rot.apply(rel_ned) if self.quat_mode == 'world2body'
                            else rot.inv().apply(rel_ned))
            except Exception:
                rel_body = rel_ned
        else:
            rel_body = rel_ned
        # body_ned unit vector -> (theta, phi): ux=cos(phi)cos(theta), uy=cos(phi)sin(theta), uz=-sin(phi)
        rn = np.maximum(r, 1e-6)
        ux = rel_body[:, 0] / rn
        uy = rel_body[:, 1] / rn
        uz = rel_body[:, 2] / rn
        phi = np.arcsin(np.clip(-uz, -1.0, 1.0))
        theta = np.arctan2(uy, ux)
        H, W = depth_norm.shape
        # (theta, phi) -> ERP pixel (inverse of the forward mapping); u wraps, v is clamped
        ui = np.mod(np.round((theta + np.pi) / (2.0 * np.pi) * W - 0.5).astype(np.int64), W)
        vi = np.clip(np.round((np.pi / 2.0 - phi) / np.pi * H - 0.5).astype(np.int64), 0, H - 1)
        # Full-resolution depth (m)
        depth_full_m = (depth_norm * self.depth_scale).astype(np.float32)
        # Cap for sky-direction free carving (default R; 0 disables). Limiting it keeps the upper
        # space UNKNOWN so frontiers can drive the drone upward.
        sky_cap = min(R, float(getattr(self, 'reproj_sky_max_dist', R)))
        dn_raw = depth_norm[vi, ui]        # sky test on the raw depth value
        d_m = depth_full_m[vi, ui]
        is_sky = dn_raw >= self.free_sky_thresh
        is_ret = (d_m > self.min_range) & (d_m < self.max_range)
        # Three states (asymmetric shell): d - surf < r <= d + surf_back -> OCC; in front of the
        # shell or sky -> FREE; deeper or invalid -> UNKNOWN.
        surf_f = float(self.reproj_surf)               # front side (toward the sensor)
        surf_b = float(self.reproj_surf_back)          # back side (inside the wall)
        occ_mask = is_ret & (r > (d_m - surf_f)) & (r <= (d_m + surf_b))   # OCC shell uses the single-pixel depth
        # Free test uses the nearest surface depth in a KxK min-pool (u wraps, v approximate),
        # so thin grazing surfaces still block free.
        K = self.reproj_free_pool
        if K > 1:
            surf_img = np.where((depth_full_m > self.min_range) & (depth_full_m < self.max_range),
                                depth_full_m, np.inf)                      # non-surface pixels -> +inf (do not block free)
            pooled = surf_img.copy(); rad = K // 2
            for du in range(-rad, rad + 1):
                for dv in range(-rad, rad + 1):
                    if du == 0 and dv == 0:
                        continue
                    sh = np.roll(surf_img, du, axis=1)                     # u wraps (longitude)
                    if dv != 0:
                        sh = np.roll(sh, dv, axis=0)                       # v shift (latitude; approximate, fine for small K away from the poles)
                    pooled = np.minimum(pooled, sh)
            d_free = pooled[vi, ui]
        else:
            d_free = np.where(is_ret, d_m, np.inf)                         # pool=1: single pixel
        # Free only within reproj_free_range (OCC still extends to carve_range).
        free_surf = np.isfinite(d_free) & (r <= (d_free - surf_f)) & (r <= self.reproj_free_range)
        free_mask = free_surf | (is_sky & (r < sky_cap))
        if self.reproj_noret_free:
            # Non-sky with depth >= max_range = no return in range; still blocked by a near surface in the footprint
            is_far = (~is_sky) & np.isfinite(d_m) & (d_m >= self.max_range)
            far_cap = min(R, float(self.max_range))
            far_ok = (~np.isfinite(d_free)) | (r <= (d_free - surf_f))
            free_mask = free_mask | (is_far & (r < far_cap) & far_ok)
        occ_fv = self._bbox_clip_fv(vcenter[occ_mask])
        return occ_fv, self._bbox_clip_fv(vcenter[free_mask])

    def _bbox_clip_fv(self, fv):
        """Clip voxel centers to bbox +/- margin (same as the point cloud; margin < 0 = off)."""
        if fv.shape[0] and self.bbox_clip_margin >= 0.0:
            m = self.bbox_clip_margin
            keep = ((fv[:, 0] >= self.bbox_min[0] - m) & (fv[:, 0] <= self.bbox_max[0] + m)
                    & (fv[:, 1] >= self.bbox_min[1] - m) & (fv[:, 1] <= self.bbox_max[1] + m)
                    & (fv[:, 2] >= self.bbox_min[2] - m) & (fv[:, 2] <= self.bbox_max[2] + m))
            fv = fv[keep]
        return fv.astype(np.float32)

    def tick(self, _evt):
        if not self._tick_lock.acquire(blocking=False):
            # Previous tick still running; skip to avoid an RPC backlog.
            return
        # Tell drone_controller a capture is in progress (no teleport).
        try: self.busy_pub.publish(Bool(True))
        except: pass
        try:
            t0 = time.time()

            # Timing per timing_mode (see __init__):
            #   continue_for_time: run t seconds then auto-pause; capture while paused.
            #   sim_pause: pause -> capture -> unpause.
            #   teleport_freeze: already paused; capture directly.
            #   none: no control.
            t_drift = 0.0
            t_tp = 0.0       # teleport + simContinueForFrames time

            if self._continuous_flight:
                # The sim runs freely and is paused only for capture; make sure it is unpaused.
                try:
                    self.client.simPause(False)
                except Exception:
                    pass
            elif self.timing_mode == 'continue_for_time':
                # simContinueForTime, then auto pause, every tick
                try:
                    self.client.simContinueForTime(self.continue_time)
                except Exception as e:
                    rospy.logwarn_throttle(10.0, "[airsim360_pano_bridge] simContinueForTime err: %s", e)
            elif self.timing_mode == 'sim_pause':
                try:
                    self.client.simPause(True)
                except Exception as e:
                    rospy.logwarn_throttle(10.0, "[airsim360_pano_bridge] simPause(True) err: %s", e)
            # 'teleport_freeze' / 'none': no timing control here (the controller keeps the sim paused).

            # Bridge-side teleport before capture: pop one wp, setVehiclePose + setKinematics +
            # continueForFrames(1). The drone is disarmed, so one frame does not move it.
            wp_for_log = None
            if self._bridge_handles_teleport:
                with self._pending_wp_lock:
                    wp = self._wp_queue.popleft() if self._wp_queue else None
                if wp is not None:
                    _ttp0 = time.time()
                    self._do_teleport_in_tick(wp)
                    t_tp = time.time() - _ttp0   # teleport + simContinueForFrames (UE render)
                    # Start point for the next segment
                    with self._pending_wp_lock:
                        self._last_teleport_ned = (wp[0], wp[1], wp[2])
                    wp_for_log = wp
                    self._cur_wp_id = wp[7] if len(wp) > 7 else -1   # handshake id
                    # wp_kind for disk export; the precapture pops are tagged 'precap'.
                    if self._precapture_remaining > 0:
                        self._cur_wp_kind = 'precap'
                        self._precapture_remaining -= 1
                        if self._precapture_remaining == 0:
                            rospy.loginfo("[airsim360_pano_bridge] precapture done (4 frames), "
                                          "handing over to planner")
                    else:
                        self._cur_wp_kind = 'final' if wp[6] else 'mid'
                else:
                    # No PAR target (startup hover or after DONE): keep capturing each tick.
                    new_kind = 'init' if self._par_wp_seq < 0 else 'idle'
                    if new_kind == 'idle' and self._cur_wp_kind != 'idle':
                        rospy.loginfo("[airsim360_pano_bridge] exploration done, "
                                      "recording stopped at frame %d",
                                      self._disk_frame_idx)
                    self._cur_wp_kind = new_kind
            elif self._fly_settle:
                # Physical flight: a WP is queued only when the drone already rests on it; no teleport.
                with self._pending_wp_lock:
                    wp = self._wp_queue.popleft() if self._wp_queue else None
                if wp is not None:
                    wp_for_log = wp
                    if wp[7] == -2:
                        self._cur_wp_id, self._cur_wp_kind = -1, 'init'
                    else:
                        self._cur_wp_id = wp[7]
                        self._cur_wp_kind = 'final' if wp[6] else 'mid'

            # The drone is now paused at the (new) position; the RT reflects the new transform.
            state = self.client.getMultirotorState(vehicle_name=self.vehicle)
            p = state.kinematics_estimated.position
            q = state.kinematics_estimated.orientation
            pos_enu = np.array([p.y_val, p.x_val, -p.z_val], dtype=np.float32)
            quat_xyzw_ned = np.array([q.x_val, q.y_val, q.z_val, q.w_val], dtype=np.float32)
            t_pose = time.time() - t0

            # continuous_flight odometry trigger
            if self._continuous_flight:
                if self._last_capture_pos_enu is None:
                    _odom_trigger = True            # always capture the first frame
                elif self._capture_by_net_displacement:
                    # Net-displacement trigger (uniform spatial baseline)
                    self._odom_since_capture = float(np.linalg.norm(
                        pos_enu - self._last_capture_pos_enu))   # net displacement in this mode (for logging)
                    _odom_trigger = (self._odom_since_capture >= self._capture_interval_m)
                else:
                    # Path-length trigger: accumulate per-tick segment length
                    if self._last_odom_pos_enu is not None:
                        self._odom_since_capture += float(np.linalg.norm(
                            pos_enu - self._last_odom_pos_enu))
                    _odom_trigger = (self._odom_since_capture >= self._capture_interval_m)
                self._last_odom_pos_enu = pos_enu.copy()
            else:
                # Skip static recaptures: with no popped wp and an unchanged pose the frame is
                # byte-identical and costs rendering, reprojection and dedup for nothing.
                # Capture when a wp was popped or on the first frame; otherwise only if the pose
                # moved >= static_eps_m. skip_static_capture:=false captures every tick.
                if self._fly_settle:
                    _odom_trigger = wp_for_log is not None   # capture only at rest on a WP
                elif not self._skip_static_capture:
                    _odom_trigger = True
                elif wp_for_log is not None or self._last_capture_pos_enu is None:
                    _odom_trigger = True          # new WP (incl. precap) or first frame
                else:
                    _d_static = float(np.linalg.norm(pos_enu - self._last_capture_pos_enu))
                    _odom_trigger = (_d_static >= self._static_eps_m)
                    if not _odom_trigger:
                        self._n_skip_static += 1
                        rospy.loginfo_throttle(
                            30.0, "[airsim360_pano_bridge] static skip: queue empty and displacement %.3fm < %.3fm "
                                  "(%d ticks skipped so far, saves render+reprojection+accumulation)",
                            _d_static, self._static_eps_m, self._n_skip_static)

            # --- Capture (depth for planning, RGB for recording) ---
            depth_norm = None
            depth_norm_raw = None
            t_depth = 0.0
            t_rgb = 0.0
            t_ser = 0.0      # serialization (make_pointcloud + publish)
            t_accum = 0.0    # accumulated voxel set + cloud packing
            t_disk = 0.0     # disk write (rgb png + depth + poses.csv)
            t_reproj = 0.0   # reprojection carving
            rgb_bgr = None
            _wp_active = self._cur_wp_kind in ('mid', 'final', 'precap')
            if self._record_only_waypoints:
                _should_capture = _odom_trigger and _wp_active
                _should_record = (self._disk_export_enabled and _wp_active)
            else:
                _should_capture = _odom_trigger
                # Exclude 'init' (spawn hover before the first WP): those frames are identical.
                _should_record = (self._disk_export_enabled
                                  and self._cur_wp_kind not in ('idle', 'init'))
            # WP-id dedup: a repeated wp_id is a re-sent WP; only re-publish captured, do not record
            # again. id < 0 (precap/interp) is not deduplicated.
            _dup_id = (wp_for_log is not None and self._cur_wp_id >= 0
                       and self._cur_wp_id == self._last_captured_id)
            if _dup_id:
                _should_record = False

            if _should_capture:
                # continuous_flight / fly_settle: pause and advance 1 frame so the RT catches up with PhysX
                if self._continuous_flight or self._fly_settle:
                    try:
                        self.client.simPause(True)
                        self._sim_paused_here = True
                        self.client.simContinueForFrames(1)
                    except Exception:
                        pass
                    # Re-read the pose after pause + RT sync
                    state = self.client.getMultirotorState(vehicle_name=self.vehicle)
                    p = state.kinematics_estimated.position
                    q = state.kinematics_estimated.orientation
                    pos_enu = np.array([p.y_val, p.x_val, -p.z_val], dtype=np.float32)
                    quat_xyzw_ned = np.array([q.x_val, q.y_val, q.z_val, q.w_val], dtype=np.float32)

                t1 = time.time()
                depth_norm, depth_norm_raw = self._get_panorama_depth()
                # Keep this frame's RGB for the reconstruction service: the disk-export
                # path consumes _pano_rgb_cache later in this same tick.
                self._recon_rgb_frame = self._pano_rgb_cache
                # Stale RT check: pose moved > 0.5 m but depth bytes are identical -> the render thread
                # lagged; advance one frame and retry (up to 2 times). Identical depth while hovering
                # is valid and does not trigger.
                if depth_norm_raw is not None:
                    _d_hash = hashlib.md5(depth_norm_raw.tobytes()).hexdigest()
                    _moved = (self._last_depth_pos_enu is not None and
                              float(np.linalg.norm(pos_enu - self._last_depth_pos_enu)) > 0.5)
                    for _retry in (1, 2):
                        if not (_moved and _d_hash == self._last_depth_md5):
                            break
                        rospy.logwarn(
                            "[airsim360_pano_bridge] stale depth RT detected "
                            "(pose moved but depth identical to prev frame), retry %d", _retry)
                        try:
                            self.client.simContinueForFrames(1)
                        except Exception:
                            pass
                        depth_norm, depth_norm_raw = self._get_panorama_depth()
                        if depth_norm_raw is None:
                            break
                        _d_hash = hashlib.md5(depth_norm_raw.tobytes()).hexdigest()
                    if depth_norm_raw is not None:
                        self._last_depth_md5 = _d_hash
                        self._last_depth_pos_enu = pos_enu.copy()
                        # A retry re-rendered the frame: keep the RGB that goes with it.
                        if self._pano_rgb_cache is not None:
                            self._recon_rgb_frame = self._pano_rgb_cache
                # Prefer the render-time pose returned with the image (falls back to
                # getMultirotorState when not valid).
                _used_render_pose = False
                if self._use_render_pose and getattr(self, '_render_pose_valid', False):
                    pos_enu = self._render_pose_pos_enu
                    quat_xyzw_ned = self._render_pose_quat_xyzw_ned
                    _used_render_pose = True
                # Full reprojection uses the camera's real (gimbal-stabilized) world orientation returned
                # by C++; only when pano_full_reproj is set and the render pose was used. Otherwise use
                # yaw only: the ERP is leveled, so applying pitch/roll would tilt the floor.
                _quat_raw = quat_xyzw_ned   # full attitude at capture (diagnostics), before yaw-only
                if self._pano_full_reproj and _used_render_pose:
                    pass  # use the full quat_xyzw_ned (camera orientation)
                elif self._pano_yaw_only_reproj:
                    quat_xyzw_ned = self._yaw_only_quat(quat_xyzw_ned)
                t_depth = time.time() - t1
                if _should_record and depth_norm is not None:
                    t_rgb_0 = time.time()
                    rgb_bgr = self._capture_rgb_panorama()
                    t_rgb = time.time() - t_rgb_0
                if self._continuous_flight:
                    # continuous_flight: report tilt and angular rate at capture. Reprojection error
                    # grows with tilt because the leveled panorama lags the attitude.
                    try:
                        _st2 = self.client.getMultirotorState(vehicle_name=self.vehicle)
                        _av = _st2.kinematics_estimated.angular_velocity
                        _omega_deg = float(np.degrees(np.linalg.norm(
                            [_av.x_val, _av.y_val, _av.z_val])))
                        # tilt = angle between body z and world vertical: acos(1 - 2(qx^2 + qy^2)).
                        _qx, _qy = float(_quat_raw[0]), float(_quat_raw[1])
                        _tilt_deg = float(np.degrees(np.arccos(
                            max(-1.0, min(1.0, 1.0 - 2.0 * (_qx * _qx + _qy * _qy))))))
                        if _tilt_deg > self._capture_tilt_warn_deg:
                            rospy.logwarn_throttle(2.0,
                                "[PAR-DRIFT] capture @ tilt=%.0f° (>%.0f) omega=%.0f°/s "
                                "→ large tilt amplifies pano reprojection pose error (floor may float up); lower drone_speed",
                                _tilt_deg, self._capture_tilt_warn_deg, _omega_deg)
                        else:
                            rospy.loginfo_throttle(5.0,
                                "[PAR-DRIFT] capture @ tilt=%.0f° omega=%.0f°/s (ok)",
                                _tilt_deg, _omega_deg)
                    except Exception:
                        pass
                    self._odom_since_capture = 0.0
                    self._last_capture_pos_enu = pos_enu.copy()
                    # Unpause immediately to resume flight
                    try:
                        self.client.simPause(False)
                    except Exception:
                        pass

            if depth_norm is None and _should_capture:
                rospy.logwarn_throttle(2.0, "[airsim360_pano_bridge] depth fetch failed")
                if self._continuous_flight or self._fly_settle or self.timing_mode == 'sim_pause':
                    try: self.client.simPause(False)
                    except: pass
                    self._sim_paused_here = False
                return

            # Check pose drift during capture (non-continuous_flight modes)
            if _should_capture and not self._continuous_flight and self.timing_mode != 'none':
                state_chk = self.client.getMultirotorState(vehicle_name=self.vehicle)
                p_chk = state_chk.kinematics_estimated.position
                t_drift = float(np.linalg.norm(np.array([p_chk.y_val, p_chk.x_val, -p_chk.z_val]) - pos_enu))
                if t_drift > 0.1:
                    rospy.logwarn_throttle(3.0,
                        "[airsim360_pano_bridge] pose drift %.3fm during capture",
                        t_drift)
            # Record the capture pose for the static-skip test (non-continuous_flight).
            if _should_capture and not self._continuous_flight:
                self._last_capture_pos_enu = pos_enu.copy()
            # fly_settle: log the attitude/speed at capture, then resume the sim.
            if self._fly_settle and _should_capture:
                try:
                    _st2 = self.client.getMultirotorState(vehicle_name=self.vehicle).kinematics_estimated
                    _lv, _av = _st2.linear_velocity, _st2.angular_velocity
                    _qx, _qy = float(_quat_raw[0]), float(_quat_raw[1])
                    _tilt_deg = float(np.degrees(np.arccos(
                        max(-1.0, min(1.0, 1.0 - 2.0 * (_qx * _qx + _qy * _qy))))))
                    self._cap_quality = (
                        _tilt_deg,
                        float(np.linalg.norm([_lv.x_val, _lv.y_val, _lv.z_val])),
                        float(np.degrees(np.linalg.norm([_av.x_val, _av.y_val, _av.z_val]))),
                        float(t_drift))
                    rospy.loginfo("[SETTLE-CAP] id=%d kind=%s tilt=%.3fdeg speed=%.3fm/s omega=%.2fdeg/s drift=%.3fm",
                                  int(self._cur_wp_id), self._cur_wp_kind,
                                  self._cap_quality[0], self._cap_quality[1],
                                  self._cap_quality[2], self._cap_quality[3])
                except Exception:
                    pass
            if self._fly_settle and self._sim_paused_here:
                try: self.client.simPause(False)
                except Exception: pass
                self._sim_paused_here = False

            # === Resume simulation (sim_pause) ===
            if self.timing_mode == 'sim_pause':
                try: self.client.simPause(False)
                except: pass

            # Publish odom every tick so the planner always knows the drone position
            stamp = rospy.Time.now()
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = self.world_frame
            odom.child_frame_id = "drone"
            odom.pose.pose.position.x = float(pos_enu[0])
            odom.pose.pose.position.y = float(pos_enu[1])
            odom.pose.pose.position.z = float(pos_enu[2])
            odom.pose.pose.orientation.w = 1.0
            self.odom_pub.publish(odom)

            # Publish scan + accumulated cloud (capture ticks only)
            if _should_capture and depth_norm is not None:
                # Reconstruction service: replace the depth the planner consumes (forward
                # scan + carve) with the predicted map. The inference is timed on its own
                # so it is not attributed to point-cloud conversion below.
                _carve_depth = depth_norm_raw if depth_norm_raw is not None else depth_norm
                _pred_skip = False
                if self.recon_depth_source == 'vggt':
                    _carve_depth, _pred_skip = self._apply_recon_depth(
                        _carve_depth, pos_enu, quat_xyzw_ned)
                t2 = time.time()
                if self.recon_depth_source == 'vggt':
                    # Occupancy is counted from /registered_scan (occ_from_scan), so the
                    # forward cloud must be the predicted one as well; a closed write gate
                    # publishes an empty cloud (= no information), never the GT fallback.
                    _scan_depth = (np.empty((0, 0), dtype=np.float32) if _pred_skip
                                   else _carve_depth)
                    _st = int(getattr(self, 'downsample_step', 1) or 1)
                    if _scan_depth.size > 0 and _st > 1:
                        # Same shape as the GT path: the unit-sphere directions are
                        # precomputed at the downsampled resolution.
                        _scan_depth = _scan_depth[::_st, ::_st]
                    pts_world = (self._depth_to_pointcloud_world(_scan_depth, pos_enu, quat_xyzw_ned)
                                 if _scan_depth.size > 0
                                 else np.empty((0, 3), dtype=np.float32))
                else:
                    pts_world = self._depth_to_pointcloud_world(depth_norm, pos_enu, quat_xyzw_ned)
                t_cvt = time.time() - t2

                _tser0 = time.time()
                self.scan_pub.publish(make_pointcloud_xyz(pts_world, self.world_frame, stamp))
                t_ser = time.time() - _tser0
                # Reprojection carving on the full-resolution depth (independent of downsample_step)
                # with the same pose -> OCC shell + FREE voxel centers.
                _tr = time.time()
                if _pred_skip:
                    # Write gate closed (calibration refused / window too short / service
                    # down): publish no occ/free. Writing "no information" as free would
                    # hand the planner a strong "known empty" evidence.
                    occ_fv = np.empty((0, 3), dtype=np.float32)
                    free_fv = np.empty((0, 3), dtype=np.float32)
                else:
                    occ_fv, free_fv = self._reproject_free_voxels(
                        _carve_depth, pos_enu, quat_xyzw_ned)
                t_reproj = time.time() - _tr
                _tser0 = time.time()
                # free voxels -> /registered_free_voxels (FREE / apply_miss); shell -> /registered_occ_voxels (apply_hit)
                self.free_voxel_pub.publish(make_pointcloud_xyz(free_fv, self.world_frame, stamp))
                self.occ_voxel_pub.publish(make_pointcloud_xyz(occ_fv, self.world_frame, stamp))
                t_ser += time.time() - _tser0
                rospy.loginfo_throttle(10.0,
                    "[FAR-REPROJ] occ=%d free=%d reproj=%.0fms (R=%.0f res=%.1f) src=%s%s",
                    int(occ_fv.shape[0]), int(free_fv.shape[0]), t_reproj * 1000.0,
                    self.reproj_carve_range, self.reproj_voxel_res,
                    self.recon_depth_source,
                    (" SKIPPED(write_gate)" if _pred_skip else ""))

                # Incremental accumulation: np.unique dedups within the tick, only new voxels are checked
                # against the set and appended as chunks; vstack happens at publish time.
                _tac0 = time.time()
                try:
                    if self._accum_enable and pts_world.shape[0] > 0:
                        inv_v = 1.0 / self.accum_voxel_size
                        vox_idx = np.floor(pts_world * inv_v).astype(np.int32)
                        uniq, first = np.unique(vox_idx, axis=0, return_index=True)
                        aset = self._accum_voxel_set
                        new_rows = []
                        new_first = []
                        for k, r in enumerate(uniq.tolist()):
                            t = (r[0], r[1], r[2])
                            if t not in aset:
                                aset.add(t)
                                new_rows.append(r)
                                new_first.append(first[k])
                        if new_rows:
                            na = (np.asarray(new_rows, dtype=np.float32) + 0.5) * self.accum_voxel_size
                            self._accum_chunks.append(na)
                            if self._accum_rgb_mode:
                                self._accum_cchunks.append(self._accum_point_rgb(
                                    np.asarray(new_first, dtype=np.int64),
                                    rgb_bgr if rgb_bgr is not None else self._pano_rgb_cache))
                        self._accum_tick += 1
                        # Publish only when new voxels were added (or the cut plane moved);
                        # interval > 1 additionally throttles by tick count.
                        _has_new = bool(new_rows) or self._accum_arr is None
                        _cut = self.accum_cut_z
                        if self.accum_cut_dz >= 0.0:
                            _cut = min(_cut, float(pos_enu[2]) + self.accum_cut_dz)
                        _cut_moved = (self._accum_last_cut is None or abs(_cut - self._accum_last_cut) > 0.25)
                        _due = (self._accum_tick >= self._accum_publish_interval)
                        if _due and (_has_new or _cut_moved):
                            if self._accum_chunks:
                                new_part = np.vstack(self._accum_chunks)
                                self._accum_chunks = []
                                self._accum_arr = (new_part if self._accum_arr is None
                                                   else np.vstack([self._accum_arr, new_part]))
                                if self._accum_rgb_mode and self._accum_cchunks:
                                    new_c = np.vstack(self._accum_cchunks)
                                    self._accum_cchunks = []
                                    self._accum_carr = (new_c if self._accum_carr is None
                                                        else np.vstack([self._accum_carr, new_c]))
                            self._accum_last_cut = _cut
                            if self._accum_arr is not None and self._accum_arr.shape[0] > 0:
                                _show = self._accum_arr
                                _cmask = None
                                if _cut < 1e8:
                                    _cmask = self._accum_arr[:, 2] <= _cut
                                    _show = self._accum_arr[_cmask]
                                if self._accum_rgb_mode and self._accum_carr is not None \
                                        and self._accum_carr.shape[0] == self._accum_arr.shape[0]:
                                    _c = self._accum_carr if _cmask is None else self._accum_carr[_cmask]
                                    _msg = make_pointcloud_xyz_rgb(_show, _c, self.world_frame, stamp)
                                elif self._accum_lut is not None:
                                    _msg = make_pointcloud_xyz_rgb_z(
                                        _show, self.world_frame, stamp,
                                        self._accum_lut, self.accum_color_z_min,
                                        self.accum_color_z_max)
                                else:
                                    _msg = make_pointcloud_xyz_intensity_z(
                                        _show, self.world_frame, stamp)
                                self.scan_accum_pub.publish(_msg)
                            self._accum_tick = 0
                except Exception as e:
                    rospy.logwarn_throttle(10.0, "[airsim360_pano_bridge] accum err: %s", e)
                t_accum = time.time() - _tac0

                if _should_record:
                    _td0 = time.time()
                    # par_wp_seq holds the real wp_id (traceable capture <-> WP); falls back to the counter
                    _seq_label = self._cur_wp_id if self._cur_wp_id >= 0 else self._par_wp_seq
                    self._save_frame_to_disk(
                        rgb_bgr=rgb_bgr,
                        depth_norm=depth_norm_raw,
                        pos_enu=pos_enu,
                        quat_xyzw_ned=quat_xyzw_ned,
                    stamp=stamp,
                    wp_kind=self._cur_wp_kind,
                    par_wp_seq=_seq_label,
                )
                    # Mark the id as saved; a repeated id only re-sends captured
                    if self._cur_wp_id >= 0:
                        self._last_captured_id = self._cur_wp_id
                    t_disk = time.time() - _td0

            # Lockstep: after teleport + capture, publish /par/wp_arrived so PAR plans the next WP.
            # Also during precap, so arrival-driven planning does not stall while its wps are dropped.
            if (self._bridge_handles_teleport or self._fly_settle) and wp_for_log is not None:
                try:
                    self._wp_arrived_pub.publish(Bool(True))
                    # WP-id handshake: publish the captured id (incl. dup re-sends and precap -1)
                    self._wp_captured_pub.publish(Int32(int(self._cur_wp_id)))
                except Exception:
                    pass

            self._tick_count += 1
            t_total = time.time() - t0
            # [CAPT]: one unthrottled timing line per WP capture tick. t0/t1 are the wall-clock start
            # and end of the tick, comparable with the planner's [LOOP]/[ETA] logs.
            if wp_for_log is not None:
                try:
                    rospy.loginfo(
                        "[CAPT] id=%d t0=%.3f t1=%.3f total=%.1f pose=%.1f tp=%.1f depth=%.1f rgb=%.1f "
                        "cvt=%.1f reproj=%.1f ser=%.1f accum=%.1f disk=%.1f rec=%d",
                        int(self._cur_wp_id), t0, t0 + t_total, t_total * 1000,
                        t_pose * 1000, t_tp * 1000, t_depth * 1000, t_rgb * 1000,
                        (t_cvt * 1000 if (_odom_trigger and depth_norm is not None) else 0.0),
                        t_reproj * 1000, t_ser * 1000, t_accum * 1000, t_disk * 1000,
                        1 if t_rgb > 0 else 0)
                except Exception:
                    pass
            _log_interval = 10 if self._continuous_flight else 25
            if self._tick_count % _log_interval == 0 or t_total > 0.8:
                with self._pending_wp_lock:
                    q_left = len(self._wp_queue)
                wp_kind = 'mid' if (wp_for_log is not None and not wp_for_log[6]) else (
                    'final' if wp_for_log is not None else '-')
                disk_str = ('disk={}f'.format(self._disk_frame_idx)
                            if self._disk_export_enabled else 'disk=off')
                _n_pts = pts_world.shape[0] if (_odom_trigger and depth_norm is not None) else 0
                _t_cvt = t_cvt if (_odom_trigger and depth_norm is not None) else 0.0
                _odom_str = (' odom=%.1fm/%.0fm' % (self._odom_since_capture,
                             self._capture_interval_m)) if self._continuous_flight else ''
                rospy.loginfo(
                    "[airsim360_pano_bridge] tick #%d [%s]: total=%.0fms "
                    "(pose=%.0f(tp=%.0f) depth=%.0f rgb=%.0f cvt=%.0f reproj=%.0f ser=%.0f accum=%.0f disk=%.0f) "
                    "pts=%d drift=%.3fm "
                    "drone_enu=(%.1f,%.1f,%.1f) wp=%s q=%d %s%s",
                    self._tick_count, self.timing_mode, t_total * 1000,
                    t_pose * 1000, t_tp * 1000, t_depth * 1000, t_rgb * 1000, _t_cvt * 1000,
                    t_reproj * 1000, t_ser * 1000, t_accum * 1000, t_disk * 1000,
                    _n_pts, t_drift,
                    pos_enu[0], pos_enu[1], pos_enu[2],
                    wp_kind, q_left, disk_str, _odom_str,
                )
        except Exception as e:
            rospy.logwarn_throttle(2.0, "[airsim360_pano_bridge] tick error: %s", e)
        finally:
            # fly_settle: never leave the sim paused (e.g. after an exception mid-capture)
            if self._fly_settle and self._sim_paused_here:
                try: self.client.simPause(False)
                except Exception: pass
                self._sim_paused_here = False
            # Capture done; release the controller
            try: self.busy_pub.publish(Bool(False))
            except: pass
            self._tick_lock.release()


    def shutdown(self):
        """Flush and close poses.csv."""
        # Wake the tick worker so it exits promptly
        try:
            self._wp_event.set()
        except Exception:
            pass
        try:
            if self._disk_poses_csv is not None and not self._disk_poses_csv.closed:
                self._disk_poses_csv.flush()
                self._disk_poses_csv.close()
                rospy.loginfo("[airsim360_pano_bridge] closed poses.csv, %d frames saved",
                              self._disk_frame_idx)
        except Exception:
            pass


def main():
    bridge = AirSim360PanoBridge()
    rospy.on_shutdown(bridge.shutdown)
    rospy.spin()


if __name__ == "__main__":
    main()
