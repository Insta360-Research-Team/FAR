#!/usr/bin/env python3
"""
airsim_drone_controller.py: forward /way_point from the FAR planner to the FAR simulator drone.

Startup:
  confirmConnection -> enableApiControl -> arm -> takeoff -> moveToZ(init_z_ned)
  (in teleport_freeze mode with skip_physical_takeoff the drone is placed directly
  with simSetVehiclePose instead)

Subscribes:
  /way_point  (geometry_msgs/PointStamped)  ENU map frame, from the planner

For each waypoint:
  1. convert ENU -> NED
  2. teleport mode: teleport (or forward to the bridge in teleport_freeze mode);
     physical mode: cancel the unfinished move and call moveToPositionAsync
     (or track it with the SO3 controller in geometric mode)

Shutdown:
  landAsync (physical mode) + disarm + disable api control
"""
import math
import os
import sys
import threading
import time

import numpy as np
import rospy
from geometry_msgs.msg import PointStamped
from std_msgs.msg import Bool, Header

try:
    import airsim
except ImportError as e:
    rospy.logerr("[airsim_drone_controller] failed to import airsim: %s", e)
    sys.exit(1)

# SO3/px4ctrl geometric controller, used by the physical-flight geometric mode.
# catkin relay sets __file__ to the source path but does not change sys.path, so add the script dir explicitly.
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
try:
    from so3_ctrl import So3Controller, SCurve
except ImportError as e:
    So3Controller = None
    rospy.logwarn("[airsim_drone_controller] so3_ctrl import failed (%s); "
                  "geometric mode unavailable, falls back to legacy", e)


class AirSimDroneController:
    def __init__(self):
        rospy.init_node('airsim_drone_controller')

        self.host = rospy.get_param('~host', '127.0.0.1')
        self.vehicle = rospy.get_param('~vehicle_name', 'SimpleFlight')
        self.speed = float(rospy.get_param('~drone_speed', 3.0))
        # ENU take-off height (negative in NED)
        self.init_z_enu = float(rospy.get_param('~init_z_enu', 10.0))
        self.init_z_ned = -self.init_z_enu
        # teleport mode: move the drone to each way_point with simSetVehiclePose, bypassing
        # physical flight and collisions, to evaluate view planning in isolation.
        self.teleport_mode = bool(rospy.get_param('~teleport_mode', False))
        # Skip physical take-off: in teleport_freeze mode the drone is placed at z=init_z_enu with one
        #   simSetVehiclePose call instead of blocking takeoffAsync + moveToZAsync (the launcher has
        #   already placed it at (SX,SY,SZ)). Only applies when teleport_mode and teleport_freeze_mode
        #   are both on; physical flight always takes off. false = physical take-off.
        self.skip_physical_takeoff = bool(rospy.get_param('~skip_physical_takeoff', True))
        # teleport_freeze_mode: after placement, cancelLastTask + armDisarm(False) +
        # enableApiControl(False) turn off PID and motors, then simPause(True) for the whole run.
        # Each teleport sets the transform and advances N frames to update the panorama RT.
        # Observed AirSim behavior:
        #   - simPause(True) freezes SimpleFlight physics.
        #   - simTriggerPanoramaCapture does not advance physics while paused.
        #   - simContinueForFrames(N) is not an atomic N-frame step: it unpauses and pauses again
        #     after N frames, so the drone can move during that window if PID is active.
        #   - While paused, simSetVehiclePose does not update the panorama RT; simContinueForFrames(N)
        #     is needed for the RT to follow the new transform.
        #   - With disarm + enableApiControl(False), PID is off and simContinueForFrames(1) advances
        #     physics by one frame without the drone flying (measured drift ~1 mm).
        # false: per-tick simPause toggling + hoverAsync.
        self.teleport_freeze_mode = bool(rospy.get_param('~teleport_freeze_mode', True))
        # frames to advance after a teleport so the RT follows the transform (UE GameThread ->
        # RenderThread lags 1-2 frames; 1 is enough)
        self.teleport_continue_frames = int(rospy.get_param('~teleport_continue_frames', 1))

        self._start_ned = None   # physical geometric mode: start hover point (NED)
        rospy.loginfo("[airsim_drone_controller] connecting to AirSim @ %s vehicle=%s, "
                      "teleport_mode=%s",
                      self.host, self.vehicle, self.teleport_mode)
        self.client = airsim.MultirotorClient(ip=self.host)
        self.client.confirmConnection()

        self.client.enableApiControl(True, self.vehicle)
        self.client.armDisarm(True, self.vehicle)
        rospy.loginfo("[airsim_drone_controller] armed + api control. moving to z_ned=%.1f (ENU %.1fm)",
                      self.init_z_ned, self.init_z_enu)
        try:
            _fast_init = (self.teleport_mode and self.teleport_freeze_mode
                          and self.skip_physical_takeoff)
            if _fast_init:
                # Fast placement (no physics): read the current pose and override only z, keeping x/y,
                #   because the launcher already placed the drone at the chosen start (SX,SY,SZ).
                _px, _py = 0.0, 0.0
                try:
                    _k = self.client.getMultirotorState(vehicle_name=self.vehicle).kinematics_estimated
                    _px, _py = float(_k.position.x_val), float(_k.position.y_val)
                except Exception as e:
                    rospy.logwarn("[airsim_drone_controller] failed to read current pose (fallback x=y=0): %s", e)
                self.client.simSetVehiclePose(
                    airsim.Pose(airsim.Vector3r(_px, _py, self.init_z_ned),
                                airsim.to_quaternion(0, 0, 0)),
                    True, self.vehicle)          # ignore_collision=True: start may touch a structure
                time.sleep(0.1)                  # let the transform settle
                rospy.loginfo("[airsim_drone_controller] skipping physical takeoff: setVehiclePose placed at "
                              "NED(%.1f, %.1f, %.1f) = ENU z %.1fm (saves blocking takeoff+moveToZ)",
                              _px, _py, self.init_z_ned, self.init_z_enu)
            elif (not self.teleport_mode
                  and rospy.get_param('~control_mode', 'geometric') == 'geometric'):
                # Physical flight, geometric mode: place the drone at (x, y, init_z) with zero velocity;
                #   the 50 Hz control loop holds it there from its first step (no blocking take-off).
                _k = self.client.getMultirotorState(vehicle_name=self.vehicle).kinematics_estimated
                _px, _py = float(_k.position.x_val), float(_k.position.y_val)
                self._place_still(_px, _py, self.init_z_ned)
                self._start_ned = (_px, _py, self.init_z_ned)
                rospy.loginfo("[airsim_drone_controller] physical flight: placed at NED(%.1f, %.1f, %.1f), "
                              "control loop takes over", _px, _py, self.init_z_ned)
            else:
                # Physical flight (or skip_physical_takeoff=false): take off first so PID holds hover.
                self.client.takeoffAsync(vehicle_name=self.vehicle).join()
                self.client.moveToZAsync(self.init_z_ned, self.speed,
                                         vehicle_name=self.vehicle).join()
            if self.teleport_mode:
                if not _fast_init:
                    # hover at the current position (PID holds against gravity)
                    self.client.hoverAsync(vehicle_name=self.vehicle)
                    rospy.loginfo("[airsim_drone_controller] teleport mode init done, hovering @ z_ned=%.1f",
                                  self.init_z_ned)
                # teleport_freeze: disarm + enableApiControl(False) + permanent simPause(True).
                # PID and motors are off, so simContinueForFrames(1) does not move the drone.
                if self.teleport_freeze_mode:
                    try:
                        if not _fast_init:
                            self.client.cancelLastTask(vehicle_name=self.vehicle)
                            time.sleep(0.1)
                        self.client.armDisarm(False, self.vehicle)
                        self.client.enableApiControl(False, self.vehicle)
                        time.sleep(0.2)  # let disarm settle (PID fully stopped)
                        self.client.simPause(True)
                        try:    # check actual position (z should be ~init_z_ned)
                            _kz = self.client.getMultirotorState(
                                vehicle_name=self.vehicle).kinematics_estimated.position
                            rospy.loginfo("[airsim_drone_controller] frozen at NED(%.2f, %.2f, %.2f)"
                                          " (target z_ned=%.2f, Δz=%.2fm)",
                                          _kz.x_val, _kz.y_val, _kz.z_val, self.init_z_ned,
                                          abs(_kz.z_val - self.init_z_ned))
                        except Exception:
                            pass
                        rospy.loginfo("[airsim_drone_controller] disarm + apiCtl(False) + "
                                      "simPause(True) permanent — drone PID frozen, "
                                      "teleport via setVehiclePose + continueForFrames(1)")
                    except Exception as e:
                        rospy.logwarn("[airsim_drone_controller] freeze setup err: %s", e)
        except Exception as e:
            rospy.logwarn("[airsim_drone_controller] init err: %s", e)

        rospy.loginfo("[airsim_drone_controller] ready for /way_point (mode=%s)",
                      "teleport" if self.teleport_mode else "physical")

        # yaw lock (NED degrees, 0 = north): the panoramic camera needs no yaw control
        self._yaw_lock_deg = float(rospy.get_param('~yaw_lock_deg', 0.0))
        # arrival check: publish /par/wp_arrived when distance to target < arrival_dist (m)
        self._arrival_dist = float(rospy.get_param('~arrival_dist', 5.0))

        # physical flight control mode:
        #   'geometric' (default): SO3 geometric controller (so3_ctrl) with a jerk-limited S-curve reference
        #                (accel/decel flight_a_max, jerk flight_j_max, speed drone_speed) + moveByRollPitchYawrateThrottle
        #                to the attitude/rate loop, no WP overshoot.
        #   'legacy_moveToPosition': moveToPositionAsync (firmware velocity loop, overshoots; no capture handshake)
        self._control_mode = rospy.get_param('~control_mode', 'geometric')
        self._geometric = ((not self.teleport_mode)
                           and self._control_mode == 'geometric'
                           and So3Controller is not None)
        # control loop / reference generator parameters
        self._ctrl_rate = float(rospy.get_param('~ctrl_rate', 50.0))
        self._vmax = float(self.speed)                       # speed limit = drone_speed (m/s)
        self._a_ref = float(rospy.get_param('~flight_a_max', 3.0))   # reference accel/decel (m/s^2, < so3 a_xy_max)
        # reference jerk (m/s^3): acceleration ramps at this rate instead of stepping, so the tilt
        # command stays within what the attitude loop can follow (a step overshoots the WP)
        self._j_ref = float(rospy.get_param('~flight_j_max', 2.0))
        # vertical limits of the reference (m/s, m/s^2): the drone descends at most ~5 m/s, so steep
        # legs get a lower speed/accel along the leg to keep the vertical component within these
        self._vz_ref = float(rospy.get_param('~flight_vz_max', 4.0))
        self._az_ref = float(rospy.get_param('~flight_az_max', 3.0))
        # Settle gate (physical flight): a WP is reported as reached only when the drone is at rest and
        # level for settle_steps consecutive control steps; the bridge then pauses the sim and captures.
        self._settle_pos = float(rospy.get_param('~settle_pos_m', 0.3))
        self._settle_vel = float(rospy.get_param('~settle_vel', 0.1))
        self._settle_tilt = math.radians(float(rospy.get_param('~settle_tilt_deg', 0.5)))
        self._settle_omega = math.radians(float(rospy.get_param('~settle_omega_deg', 2.0)))
        self._settle_steps = int(rospy.get_param('~settle_steps', 10))
        # give up waiting for rest this long (s) after entering arrival_dist, or after the expected
        # leg time x3 + 20 s; the WP is then reported anyway with a warning (no deadlock).
        self._settle_timeout = float(rospy.get_param('~settle_timeout', 15.0))
        # SO3 controller (NED)
        if self._geometric:
            _so3_kp = float(rospy.get_param('~so3_kp', 4.0))
            _so3_kv = float(rospy.get_param('~so3_kv', 8.0))
            self._so3 = So3Controller(
                kp=(_so3_kp, _so3_kp, _so3_kp * 4.0 / 3.0),
                kv=(_so3_kv, _so3_kv, _so3_kv * 3.5 / 3.0),
                k_yaw=float(rospy.get_param('~so3_k_yaw', 2.0)),
                hover_throttle=float(rospy.get_param('~hover_throttle', 0.588)),
                tilt_max=math.radians(float(rospy.get_param('~tilt_max_deg', 30.0))),
                yaw_rate_max=float(rospy.get_param('~yaw_rate_max', 1.5)),
                a_xy_max=float(rospy.get_param('~a_xy_max', 5.5)),
                a_z_max=float(rospy.get_param('~a_z_max', 4.0)))
        else:
            self._so3 = None
        # control log (per-step state/cmd CSV)
        self._ctrl_log_dir = rospy.get_param('~ctrl_log_dir', '')
        self._ctrl_log_fh = None
        self._cmd_stamp = 0.0   # monotonic time of the last way_point (for command age stats)

        # state
        self._cur_target_ned = None
        self._cur_wp_meta = None   # (x_enu, y_enu, z_enu, wp_id, is_interp) of the current target
        self._settled_sent = False  # settle reported for the current target
        self._leg_t0 = 0.0          # monotonic time the current target was received
        self._leg_len = 0.0         # straight-line leg length (m) at that time
        self._hold_pos = (np.array(self._start_ned, dtype=float)
                          if self._start_ned is not None else None)   # geometric: latched hold position (NED)
        self._ref_tgt = None        # target the current reference leg was built for
        self._leg_start = None      # reference leg start (NED)
        self._leg_prof = None       # SCurve profile of the current reference leg
        self._leg_tr = 0.0          # reference time along the leg (s)
        self._settle_cnt = 0
        self._ref_done_t = None     # monotonic time the reference reached the target
        self._settled_t = 0.0       # monotonic time of the last settle report
        self._last_collision_ts = None
        self._n_collisions = 0
        self._init_settled = False  # start hover reported to the bridge (first map frame)
        self._init_report_t = 0.0
        self._cur_future = None
        self._lock = threading.Lock()
        self._wp_count = 0
        self._arrived = True  # no target initially counts as arrived

        # bridge_busy lock (teleport mode): no teleport while the bridge is capturing, otherwise
        # image and pose are misaligned
        self._bridge_busy = False
        self._bridge_busy_since = 0.0
        # bridge captures occasionally take 3-4 s (UE render stalls); wait at most this long (s)
        self._max_busy_wait = float(rospy.get_param('~max_busy_wait', 5.0))
        # hysteresis (s): after busy=False, wait this long and re-check before teleporting, to absorb
        # ROS topic latency (~20-50 ms). 0 = off.
        self._busy_hysteresis = float(rospy.get_param('~busy_hysteresis', 0.10))
        self.busy_sub = rospy.Subscriber('/bridge_busy', Bool, self._busy_cb, queue_size=1)
        # latest pending wp (only the latest is kept while busy, executed when idle)
        self._pending_wp_enu = None
        self._pending_lock = threading.Lock()
        # teleport_freeze mode: the bridge performs the teleport itself. The controller forwards the
        # NED wp over a ROS topic so teleport and capture run serially in the bridge process,
        # avoiding a controller/bridge race.
        self._delegate_to_bridge = (self.teleport_mode and self.teleport_freeze_mode)
        if self._delegate_to_bridge:
            self._wp_ned_pub = rospy.Publisher(
                '/airsim360/pending_wp_ned', PointStamped, queue_size=1)
            rospy.loginfo("[airsim_drone_controller] delegating teleport to bridge "
                          "via /airsim360/pending_wp_ned")
        else:
            self._wp_ned_pub = None
        # worker thread for wps (keeps way_cb non-blocking); only used when not delegating to the bridge
        if self.teleport_mode and not self._delegate_to_bridge:
            self._worker = threading.Thread(target=self._wp_worker, daemon=True)
            self._worker.start()

        # ROS I/O
        self.way_sub = rospy.Subscriber('/way_point', PointStamped, self.way_cb,
                                        queue_size=1)
        # arrival notification: tells the planner the drone reached the current WP (physical flight)
        self._arrived_pub = rospy.Publisher('/par/wp_arrived', Bool, queue_size=1)
        # physical geometric flight: report "at rest at WP" to the bridge, which pauses and captures
        # (same message format as /airsim360/pending_wp_ned)
        self._settled_pub = (rospy.Publisher('/airsim360/settled_wp_ned', PointStamped, queue_size=1)
                             if self._geometric else None)
        # geometric mode: 50 Hz control loop (with arrival check); legacy: 5 Hz arrival monitor
        if self._geometric:
            rospy.loginfo("[airsim_drone_controller] physical control_mode=geometric "
                          "(SO3, ctrl_rate=%.0fHz, vmax=%.1f, a_ref=%.1f, settle %.2fm/%.2fm/s/%.1fdeg)",
                          self._ctrl_rate, self._vmax, self._a_ref, self._settle_pos,
                          self._settle_vel, math.degrees(self._settle_tilt))
            self._control_thread = threading.Thread(
                target=self._control_loop, daemon=True)
            self._control_thread.start()
        elif not self.teleport_mode:
            rospy.loginfo("[airsim_drone_controller] physical control_mode=legacy_moveToPosition")
            self._arrival_monitor = threading.Thread(
                target=self._arrival_monitor_loop, daemon=True)
            self._arrival_monitor.start()

        rospy.on_shutdown(self.cleanup)

    def _arrival_monitor_loop(self):
        """Physical flight: check arrival at 5 Hz and publish /par/wp_arrived."""
        import math
        monitor_client = airsim.MultirotorClient(ip=self.host)
        monitor_client.confirmConnection()
        while not rospy.is_shutdown():
            time.sleep(0.2)
            tgt = self._cur_target_ned
            if tgt is None:
                if not self._arrived:
                    self._arrived = True
                    self._arrived_pub.publish(Bool(True))
                continue
            try:
                s = monitor_client.getMultirotorState(vehicle_name=self.vehicle)
                p = s.kinematics_estimated.position
                dist = math.sqrt((p.x_val - tgt[0])**2 +
                                 (p.y_val - tgt[1])**2 +
                                 (p.z_val - tgt[2])**2)
                if dist < self._arrival_dist and not self._arrived:
                    self._arrived = True
                    self._arrived_pub.publish(Bool(True))
                    rospy.loginfo("[airsim_drone_controller] arrived @ NED (%.1f,%.1f,%.1f) dist=%.1fm",
                                  p.x_val, p.y_val, p.z_val, dist)
            except Exception:
                pass

    def _open_ctrl_log(self):
        """Open the control log CSV (per-step state/cmd). Returns a csv.writer or None."""
        if not self._ctrl_log_dir:
            return None
        try:
            import csv
            os.makedirs(self._ctrl_log_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self._ctrl_log_dir, "ctrl_%s.csv" % ts)
            self._ctrl_log_fh = open(path, "w", newline="")
            w = csv.writer(self._ctrl_log_fh)
            w.writerow(["t", "px", "py", "pz", "vx", "vy", "vz", "yaw_ned",
                        "tgt_x", "tgt_y", "tgt_z", "dist",
                        "roll", "pitch", "yaw_rate", "throttle", "collided",
                        "ref_x", "ref_y", "ref_z", "ref_vx", "ref_vy", "ref_vz",
                        "ref_a", "roll_act", "pitch_act", "settle_cnt"])
            rospy.loginfo("[airsim_drone_controller] ctrl log → %s", path)
            return w
        except Exception as e:
            rospy.logwarn("[airsim_drone_controller] ctrl log open err: %s", e)
            return None

    def _control_loop(self):
        """Geometric mode: 50 Hz loop with reference generation, SO3 control and settle check.

        Each new waypoint starts a straight-line S-curve reference (position, velocity and
        acceleration feedforward; accel/decel flight_a_max, jerk flight_j_max, cruise drone_speed) that ends at rest on
        the target. So3Controller turns it into moveByRollPitchYawrateThrottleAsync commands. Uses
        its own client so it does not share the bridge's socket. When the drone has been at rest and
        level at the target for settle_steps steps, the WP is sent on /airsim360/settled_wp_ned; the
        bridge pauses the sim, captures and resumes (PD control, no integrator to wind up).
        """
        c = airsim.MultirotorClient(ip=self.host)
        c.confirmConnection()
        try:
            c.enableApiControl(True, self.vehicle)
        except Exception as e:
            rospy.logwarn("[airsim_drone_controller] ctrl enableApiControl: %s", e)
        dt = 1.0 / self._ctrl_rate
        yaw_lock_rad = math.radians(self._yaw_lock_deg)
        eps = 1e-3
        zeros3 = np.zeros(3)
        log_w = self._open_ctrl_log()
        ages = []; intervals = []; prev = None
        t_prev_ref = None
        try:   # ignore a collision latched before this run (e.g. the reset/placement)
            self._last_collision_ts = c.simGetCollisionInfo(vehicle_name=self.vehicle).time_stamp
        except Exception:
            pass
        rospy.loginfo("[airsim_drone_controller] _control_loop started @ %.0fHz", self._ctrl_rate)
        while not rospy.is_shutdown():
            t0 = time.monotonic()
            if prev is not None:
                intervals.append((t0 - prev) * 1000.0)
            prev = t0
            try:
                st = c.simGetGroundTruthKinematics(vehicle_name=self.vehicle)
            except Exception as e:
                rospy.logwarn_throttle(2.0, "[airsim_drone_controller] ctrl state err: %s", e)
                time.sleep(max(0, dt - (time.monotonic() - t0)))
                continue
            p = np.array([st.position.x_val, st.position.y_val, st.position.z_val])
            v = np.array([st.linear_velocity.x_val, st.linear_velocity.y_val,
                          st.linear_velocity.z_val])
            o = st.orientation
            yaw_ned = math.atan2(2.0 * (o.w_val * o.z_val + o.x_val * o.y_val),
                                 1.0 - 2.0 * (o.y_val ** 2 + o.z_val ** 2))

            tgt = self._cur_target_ned
            # collision nudge: only while flying to a real waypoint; on collision, retreat 1.5 m along
            # the normal and restart the leg from there. Ignored while holding (tgt=None), otherwise a
            # stale latched collision from take-off would overwrite the hold position every step.
            collided = False
            if tgt is not None:
                try:
                    ci = c.simGetCollisionInfo(vehicle_name=self.vehicle)
                    if ci.has_collided and ci.time_stamp != self._last_collision_ts:
                        self._last_collision_ts = ci.time_stamp
                        collided = True
                        self._n_collisions += 1
                        nudge = p + np.array([ci.normal.x_val, ci.normal.y_val, ci.normal.z_val]) * 1.5
                        self._leg_start = nudge
                        self._leg_prof = None   # rebuilt from the nudge point below
                        self._ref_done_t = None  # reference restarted: the settle timeout anchor restarts too
                        self._settle_cnt = 0
                        rospy.logwarn_throttle(2.0,
                            "[airsim_drone_controller] collision #%d @ %s, nudge along normal",
                            self._n_collisions, ci.object_name)
                except Exception:
                    pass

            cmd_acc = zeros3
            if tgt is None:
                # no target (bootstrap / after done): position servo on the latched hold point.
                if self._hold_pos is None:
                    self._hold_pos = p.copy()
                cmd_pos = self._hold_pos
                cmd_vel = zeros3
                dist = float(np.linalg.norm(cmd_pos - p))
                ref_done = True
            else:
                tgt_arr = np.array(tgt, dtype=float)
                if self._ref_tgt != tgt:   # new WP: start the leg from the current position, at rest
                    self._ref_tgt = tgt
                    self._leg_start = p.copy()
                    self._leg_prof = None
                # Jerk-limited (S-curve) rest-to-rest reference along the straight leg start -> target:
                # speed <= vmax, |accel| <= a_ref, |jerk| <= j_ref. Reference time advances by the
                # measured step, clamped to 2 control periods so an RPC stall does not jump it.
                d_leg = tgt_arr - self._leg_start
                L = float(np.linalg.norm(d_leg))
                u = (d_leg / L) if L > eps else zeros3
                if self._leg_prof is None:
                    uz = abs(float(u[2]))
                    k = min(1.0, self._vz_ref / (self._vmax * uz)) if uz > eps else 1.0
                    ka = min(1.0, self._az_ref / (self._a_ref * uz)) if uz > eps else 1.0
                    self._leg_prof = SCurve(L, self._vmax * k, self._a_ref * ka, self._j_ref * ka)
                    self._leg_tr = 0.0
                else:
                    self._leg_tr += min(time.monotonic() - t_prev_ref, 2.0 * dt) if t_prev_ref else dt
                s_ref, v_ref, a_cmd = self._leg_prof.sample(self._leg_tr)
                cmd_pos = self._leg_start + u * s_ref
                cmd_vel = u * v_ref
                cmd_acc = u * a_cmd
                ref_done = (self._leg_tr >= self._leg_prof.T)
                dist = float(np.linalg.norm(tgt_arr - p))
            t_prev_ref = time.monotonic()

            # Settle gate: report the WP once the drone rests level at the target.
            # Before the first WP the start hover is reported once (id -1, kind init) for the first map frame.
            _init_gate = (tgt is None and not self._init_settled and self._hold_pos is not None)
            if (tgt is None and self._init_settled and self._wp_count == 0
                    and t0 - self._init_report_t > 3.0):
                self._report_init(p)   # no WP yet: repeat (first report may precede the bridge subscription)
            if (tgt is not None and not self._settled_sent) or _init_gate:
                _tilt = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (o.x_val ** 2 + o.y_val ** 2))))
                _w = st.angular_velocity
                _omega = math.sqrt(_w.x_val ** 2 + _w.y_val ** 2 + _w.z_val ** 2)
                _ok = (ref_done and dist < self._settle_pos
                       and float(np.linalg.norm(v)) < self._settle_vel
                       and _tilt < self._settle_tilt and _omega < self._settle_omega)
                self._settle_cnt = self._settle_cnt + 1 if _ok else 0
                if ref_done and self._ref_done_t is None:
                    self._ref_done_t = t0
                # Timeout fallback: only when the drone is essentially on the target but keeps failing
                # the level/rest gate (a settle problem). If it is still far away or fast (flight
                # problem: RPC stall, collision nudge, obstacle), capturing would produce a frame
                # taken in motion — keep flying instead; the stuck timer below bounds the leg.
                _near_rest = (dist < 1.5 and float(np.linalg.norm(v)) < 0.5)
                _late = (self._ref_done_t is not None and t0 - self._ref_done_t > self._settle_timeout
                         and _near_rest)
                if _init_gate:
                    if self._settle_cnt >= self._settle_steps or _late:
                        self._init_settled = True
                        self._report_init(p)
                elif self._cur_target_ned != tgt:
                    pass   # a new WP arrived during this step; evaluate it next step
                else:
                    _stuck = (t0 - self._leg_t0 > 20.0 + 3.0 * (self._leg_len / max(self._vmax, 0.1)
                                                                 + self._vmax / max(self._a_ref, 0.1)))
                    if self._settle_cnt >= self._settle_steps or _late or _stuck:
                        if not (self._settle_cnt >= self._settle_steps):
                            rospy.logwarn("[airsim_drone_controller] settle %s: dist=%.2fm |v|=%.2f "
                                          "tilt=%.2fdeg omega=%.1fdeg/s, reporting WP anyway",
                                          'timeout' if _late else 'stuck', dist,
                                          float(np.linalg.norm(v)), math.degrees(_tilt),
                                          math.degrees(_omega))
                        self._report_settled(t0, dist, float(np.linalg.norm(v)), _tilt, _omega)

            roll, pitch, yaw_rate, throttle = self._so3.update(
                p, v, yaw_ned, cmd_pos, cmd_vel, cmd_acc, yaw_lock_rad, 0.0)
            try:
                c.moveByRollPitchYawrateThrottleAsync(
                    roll, pitch, yaw_rate, throttle, dt * 3.0, vehicle_name=self.vehicle)
            except Exception as e:
                rospy.logwarn_throttle(2.0, "[airsim_drone_controller] RPYrateThrottle err: %s", e)

            if self._cmd_stamp > 0:
                ages.append((t0 - self._cmd_stamp) * 1000.0)
            if log_w is not None:
                log_w.writerow([
                    "%.4f" % t0, "%.3f" % p[0], "%.3f" % p[1], "%.3f" % p[2],
                    "%.3f" % v[0], "%.3f" % v[1], "%.3f" % v[2], "%.4f" % yaw_ned,
                    ("%.3f" % tgt[0]) if tgt is not None else "",
                    ("%.3f" % tgt[1]) if tgt is not None else "",
                    ("%.3f" % tgt[2]) if tgt is not None else "", "%.3f" % dist,
                    "%.4f" % roll, "%.4f" % pitch, "%.4f" % yaw_rate, "%.4f" % throttle,
                    "1" if collided else "0",
                    "%.3f" % cmd_pos[0], "%.3f" % cmd_pos[1], "%.3f" % cmd_pos[2],
                    "%.3f" % cmd_vel[0], "%.3f" % cmd_vel[1], "%.3f" % cmd_vel[2],
                    "%.3f" % float(np.linalg.norm(cmd_acc)),
                    "%.4f" % math.atan2(2.0 * (o.w_val * o.x_val + o.y_val * o.z_val),
                                        1.0 - 2.0 * (o.x_val ** 2 + o.y_val ** 2)),
                    "%.4f" % math.asin(max(-1.0, min(1.0, 2.0 * (o.w_val * o.y_val - o.z_val * o.x_val)))),
                    "%d" % self._settle_cnt])
            time.sleep(max(0, dt - (time.monotonic() - t0)))
        if ages:
            a = np.asarray(ages); iv = np.asarray(intervals) if intervals else np.array([0.0])
            rospy.loginfo(
                "[airsim_drone_controller] ctrl timing: cmd age mean=%.0f p95=%.0fms | "
                "loop interval mean=%.1f p95=%.1fms (target %.1f)",
                a.mean(), np.percentile(a, 95), iv.mean(), np.percentile(iv, 95), dt * 1000)
        if self._ctrl_log_fh is not None:
            try:
                self._ctrl_log_fh.close()
            except Exception:
                pass

    def _place_still(self, x_ned, y_ned, z_ned):
        """Place the drone level at (x, y, z) NED with zero velocity, then hold altitude with the
        firmware until the SO3 loop takes over (an armed drone without a command falls ~2 m/s)."""
        self.client.simSetVehiclePose(
            airsim.Pose(airsim.Vector3r(x_ned, y_ned, z_ned), airsim.to_quaternion(0, 0, 0)),
            True, self.vehicle)
        k = airsim.KinematicsState()
        k.position = airsim.Vector3r(x_ned, y_ned, z_ned)
        k.orientation = airsim.Quaternionr(0.0, 0.0, 0.0, 1.0)
        try:
            self.client.simSetKinematics(k, ignore_collision=True, vehicle_name=self.vehicle)
        except Exception:
            pass
        self.client.moveByVelocityZAsync(0, 0, z_ned, 30.0, vehicle_name=self.vehicle)

    def _report_init(self, p):
        """Start hover is at rest: ask the bridge for the first map frame (wp_id -2 = init)."""
        ps = PointStamped()
        self._init_report_t = time.monotonic()
        ps.header = Header(stamp=rospy.Time.now(), frame_id="nan;nan;nan;-2;0")
        ps.point.x, ps.point.y, ps.point.z = float(p[0]), float(p[1]), float(p[2])
        self._settled_pub.publish(ps)
        rospy.loginfo("[airsim_drone_controller] start hover settled @ NED (%.1f,%.1f,%.1f) "
                      "→ first capture", p[0], p[1], p[2])

    def _report_settled(self, t_now, dist, speed, tilt, omega):
        """Send the current WP (with its id) to the bridge as 'at rest, capture now'."""
        self._settled_sent = True
        self._settled_t = t_now
        tgt, meta = self._cur_target_ned, self._cur_wp_meta
        if tgt is None or meta is None:
            return
        ps = PointStamped()
        ps.header = Header(stamp=rospy.Time.now(),
                           frame_id="%s;%s;%s;%d;%d" % (meta[0], meta[1], meta[2], meta[3], meta[4]))
        ps.point.x, ps.point.y, ps.point.z = tgt
        self._settled_pub.publish(ps)
        self._arrived = True
        self._arrived_pub.publish(Bool(True))
        rospy.loginfo("[airsim_drone_controller] settled wp id=%d: dist=%.2fm |v|=%.2fm/s tilt=%.2fdeg "
                      "omega=%.1fdeg/s leg=%.1fm in %.1fs",
                      meta[3], dist, speed, math.degrees(tilt), math.degrees(omega),
                      self._leg_len, t_now - self._leg_t0)

    def _busy_cb(self, msg):
        was = self._bridge_busy
        self._bridge_busy = bool(msg.data)
        if self._bridge_busy and not was:
            self._bridge_busy_since = time.time()

    def _wp_worker(self):
        """Teleport worker: wait until the bridge is idle, then teleport (avoids moving during capture).

        Hysteresis: the busy=True message reaches the controller with ~30 ms latency, so a
        teleport right after the first busy=False could collide with the next bridge tick
        (simSetVehiclePose concurrent with simGetImages). After busy=False, sleep
        `busy_hysteresis` s and re-check; if busy again, put the wp back and retry.
        """
        while not rospy.is_shutdown():
            time.sleep(0.02)
            with self._pending_lock:
                wp = self._pending_wp_enu
                self._pending_wp_enu = None
            if wp is None:
                continue
            # wait for bridge idle (bounded, so a stuck bridge does not block teleport forever)
            t0 = time.time()
            while self._bridge_busy and not rospy.is_shutdown():
                if time.time() - t0 > self._max_busy_wait:
                    rospy.logwarn_throttle(5.0,
                        "[airsim_drone_controller] busy wait timeout %.1fs, teleport anyway",
                        self._max_busy_wait)
                    break
                time.sleep(0.01)
            # hysteresis: re-check after a short wait
            if self._busy_hysteresis > 0 and not rospy.is_shutdown():
                time.sleep(self._busy_hysteresis)
                if self._bridge_busy:
                    # bridge busy again: put the wp back and retry
                    with self._pending_lock:
                        if self._pending_wp_enu is None:
                            self._pending_wp_enu = wp
                    continue
            self._do_teleport(*wp)

    def _do_teleport(self, x_ned, y_ned, z_ned, x_enu, y_enu, z_enu):
        """Teleport (called from the worker thread when the bridge is idle).

        simSetVehiclePose only sets the transform; the drone keeps its linear/angular velocity
        and PID would tilt and drift it, so simSetKinematics also zeroes the velocity.

        teleport_freeze_mode (drone disarmed, enableApiControl(False), permanently paused):
          1. simSetVehiclePose: set the transform (the RT does not follow while paused)
          2. simSetKinematics: zero velocity
          3. simContinueForFrames(N): advance N frames so the panorama RT reflects the new
             transform. The RPC unpauses for N frames, but with PID/motors off the drone does
             not move (one frame of gravity is ~1 mm).
        """
        with self._lock:
            try:
                # 1. set pose (identity orientation, level)
                pose = airsim.Pose(
                    airsim.Vector3r(x_ned, y_ned, z_ned),
                    airsim.Quaternionr(0.0, 0.0, 0.0, 1.0),
                )
                self.client.simSetVehiclePose(pose, True, vehicle_name=self.vehicle)
                # 2. zero velocity so the drone keeps no momentum
                k = airsim.KinematicsState()
                k.position = airsim.Vector3r(x_ned, y_ned, z_ned)
                k.orientation = airsim.Quaternionr(0.0, 0.0, 0.0, 1.0)
                # linear_velocity / angular_velocity / linear_acceleration default to 0
                try:
                    self.client.simSetKinematics(k, ignore_collision=True,
                                                 vehicle_name=self.vehicle)
                except Exception:
                    pass  # simSetKinematics may be missing or fail in some AirSim versions
                if self.teleport_freeze_mode:
                    # 3. advance N frames so the RenderThread applies the new transform to the panorama
                    # RT, then pause again; otherwise the bridge would capture with the old transform.
                    try:
                        self.client.simContinueForFrames(self.teleport_continue_frames)
                    except Exception as e:
                        rospy.logwarn_throttle(10.0,
                            "[airsim_drone_controller] simContinueForFrames err: %s", e)
                else:
                    # non-freeze mode: hoverAsync so PID holds the new position (uses sim_pause toggling)
                    self.client.hoverAsync(vehicle_name=self.vehicle)
                self._cur_target_ned = (x_ned, y_ned, z_ned)
            except Exception as e:
                rospy.logwarn_throttle(2.0, "[airsim_drone_controller] teleport err: %s", e)
                return
        self._wp_count += 1
        if self._wp_count % 10 == 0:
            try:
                s = self.client.getMultirotorState(vehicle_name=self.vehicle)
                p = s.kinematics_estimated.position
                rospy.loginfo(
                    "[airsim_drone_controller] wp #%d (teleport): target NED (%.1f,%.1f,%.1f) "
                    "← ENU (%.1f,%.1f,%.1f); drone NED (%.1f,%.1f,%.1f)",
                    self._wp_count, x_ned, y_ned, z_ned, x_enu, y_enu, z_enu,
                    p.x_val, p.y_val, p.z_val)
            except Exception:
                pass

    def way_cb(self, msg):
        # ENU (PAR) → NED (AirSim)
        x_enu, y_enu, z_enu = msg.point.x, msg.point.y, msg.point.z
        x_ned = float(y_enu)
        y_ned = float(x_enu)
        z_ned = float(-z_enu)

        # WP-id handshake: the planner puts "...|wpid=N" in the /way_point frame_id; it is passed to the
        #   bridge (4th field of the pending_wp_ned frame_id), which replies /par/wp_captured(N) after capture.
        wp_id = -1
        is_interp = 0   # interpolated WP: planner frame_id "...|interp=1" is passed through; bridge saves it as mid
        try:
            _fid = msg.header.frame_id or ''
            if 'wpid=' in _fid:
                wp_id = int(_fid.split('wpid=')[1].split(';')[0].split('|')[0])
            if 'interp=1' in _fid:
                is_interp = 1
        except Exception:
            wp_id = -1

        # teleport_freeze mode: the bridge performs the teleport; the controller only forwards the NED wp
        if self._delegate_to_bridge and self._wp_ned_pub is not None:
            ps = PointStamped()
            ps.header = Header(stamp=rospy.Time.now(),
                              frame_id=f"{x_enu};{y_enu};{z_enu};{wp_id};{is_interp}")  # ENU values + wp_id + is_interp
            ps.point.x = x_ned
            ps.point.y = y_ned
            ps.point.z = z_ned
            self._wp_ned_pub.publish(ps)
            self._wp_count += 1
            if self._wp_count % 10 == 0:
                rospy.loginfo(
                    "[airsim_drone_controller] wp #%d (delegated): NED (%.1f,%.1f,%.1f) ← ENU (%.1f,%.1f,%.1f)",
                    self._wp_count, x_ned, y_ned, z_ned, x_enu, y_enu, z_enu)
            return

        if self.teleport_mode:
            # queue until the bridge is idle, then teleport (worker thread)
            with self._pending_lock:
                self._pending_wp_enu = (x_ned, y_ned, z_ned, x_enu, y_enu, z_enu)
            return

        # geometric mode: way_cb only stores the NED target; _control_loop (50 Hz) flies
        if self._geometric:
            with self._lock:
                same = (self._cur_wp_meta is not None and wp_id >= 0
                        and self._cur_wp_meta[3] == wp_id)
                if same:
                    # planner heartbeat resend of the pending WP: keep flying; if it was already
                    # reported, report again (the first report or the capture reply may have been lost)
                    if self._settled_sent and time.monotonic() - self._settled_t > 1.0:
                        self._report_settled(time.monotonic(), 0.0, 0.0, 0.0, 0.0)
                    return
                p_now = self._cur_target_ned
                self._cur_target_ned = (x_ned, y_ned, z_ned)
                self._cur_wp_meta = (x_enu, y_enu, z_enu, wp_id, is_interp)
                self._settled_sent = False
                self._settle_cnt = 0
                self._ref_done_t = None
                self._leg_t0 = time.monotonic()
                _from = p_now if p_now is not None else self._start_ned
                self._leg_len = (float(np.linalg.norm(np.subtract((x_ned, y_ned, z_ned), _from)))
                                 if _from is not None else 0.0)
            self._cmd_stamp = time.monotonic()
            self._arrived = False
            self._wp_count += 1
            rospy.loginfo(
                "[airsim_drone_controller] geom wp #%d id=%d: target NED (%.1f,%.1f,%.1f) "
                "← ENU (%.1f,%.1f,%.1f), leg %.1fm",
                self._wp_count, wp_id, x_ned, y_ned, z_ned, x_enu, y_enu, z_enu, self._leg_len)
            return

        # physical flight: moveToPositionAsync + yaw lock + collision nudge
        self._arrived = False  # new WP, not arrived yet
        _yaw = airsim.YawMode(is_rate=False, yaw_or_rate=self._yaw_lock_deg)
        with self._lock:
            if self._cur_future is not None:
                try:
                    self._cur_future.cancel()
                except Exception:
                    pass

            try:
                ci = self.client.simGetCollisionInfo(vehicle_name=self.vehicle)
                if ci.has_collided:
                    s = self.client.getMultirotorState(vehicle_name=self.vehicle)
                    p = s.kinematics_estimated.position
                    nx, ny, nz = ci.normal.x_val, ci.normal.y_val, ci.normal.z_val
                    nudge_x = float(p.x_val + nx * 1.5)
                    nudge_y = float(p.y_val + ny * 1.5)
                    nudge_z = float(p.z_val + nz * 1.5)
                    rospy.logwarn(
                        "[airsim_drone_controller] collision @ %s, nudge NED "
                        "(%.1f,%.1f,%.1f) → (%.1f,%.1f,%.1f)",
                        ci.object_name, p.x_val, p.y_val, p.z_val,
                        nudge_x, nudge_y, nudge_z)
                    try:
                        self.client.moveToPositionAsync(
                            nudge_x, nudge_y, nudge_z, self.speed,
                            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                            yaw_mode=_yaw,
                            vehicle_name=self.vehicle).join()
                    except Exception:
                        pass
            except Exception as e:
                rospy.logwarn_throttle(5.0, "[airsim_drone_controller] collision check err: %s", e)

            try:
                self._cur_future = self.client.moveToPositionAsync(
                    x_ned, y_ned, z_ned, self.speed,
                    drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                    yaw_mode=_yaw,
                    vehicle_name=self.vehicle)
                self._cur_target_ned = (x_ned, y_ned, z_ned)
            except Exception as e:
                rospy.logwarn_throttle(2.0, "[airsim_drone_controller] moveToPosition err: %s", e)
                return

        self._wp_count += 1
        if self._wp_count % 10 == 0:
            try:
                s = self.client.getMultirotorState(vehicle_name=self.vehicle)
                p = s.kinematics_estimated.position
                rospy.loginfo(
                    "[airsim_drone_controller] wp #%d: target NED (%.1f,%.1f,%.1f) ← ENU (%.1f,%.1f,%.1f); "
                    "drone NED (%.1f,%.1f,%.1f)",
                    self._wp_count, x_ned, y_ned, z_ned, x_enu, y_enu, z_enu,
                    p.x_val, p.y_val, p.z_val)
            except Exception:
                pass

    def cleanup(self):
        rospy.loginfo("[airsim_drone_controller] shutdown")
        try:
            if self._cur_future is not None:
                try: self._cur_future.cancel()
                except: pass
            # teleport_freeze_mode paused the sim permanently and disarmed the drone;
            # simPause(False) lets the sim continue. No landing, the drone is disarmed.
            if self.teleport_mode and self.teleport_freeze_mode:
                try:
                    self.client.simPause(False)
                    rospy.loginfo("[airsim_drone_controller] simPause(False) for shutdown")
                except Exception:
                    pass
            if (not self.teleport_mode):
                # land only in physical flight; in teleport mode the drone is disarmed
                try: self.client.landAsync(vehicle_name=self.vehicle).join()
                except Exception: pass
            try: self.client.armDisarm(False, self.vehicle)
            except Exception: pass
            try: self.client.enableApiControl(False, self.vehicle)
            except Exception: pass
        except Exception as e:
            rospy.logwarn("[airsim_drone_controller] cleanup err: %s", e)


def main():
    AirSimDroneController()
    rospy.spin()


if __name__ == "__main__":
    main()
