"""SO3 (px4ctrl-style) geometric controller: position_cmd -> attitude + throttle.

Single file, no dependencies beyond numpy.

moveByVelocity / moveToPosition go through SimpleFlight's outer velocity loop, which
is conservatively tuned (steady-state velocity error 0.3-0.9 m/s, yaw lag up to 80 deg
in turns). This controller bypasses that loop and uses pos/vel/acc/yaw/yaw_dot of
position_cmd directly:
    a_des = a_ff + Kp*e_p + Kv*e_v  ->  (roll, pitch, yaw_rate, throttle)
sent via moveByRollPitchYawrateThrottleAsync to the attitude/rate loop (px4ctrl-style
acceleration-to-attitude mapping, small-coupling approximation, accurate for tilt
up to ~25 deg).

Conventions:
  Inputs are in the NED world frame (yaw_ned clockwise from north).
  Outputs follow the AirSim low-level API FLU convention: +pitch = move forward,
  +roll = move right, +yaw_rate = turn left (CCW), so the NED yaw rate is negated.
  throttle: hover_throttle is the calibrated hover throttle (SimpleFlight default
  vehicle ~0.588 = mg/T_max).
"""
import math
import numpy as np

G = 9.81


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class SCurve(object):
    """Rest-to-rest jerk-limited (S-curve) profile along a straight leg of length L.

    Limits: speed v_max, acceleration a_max, jerk j_max. The acceleration ramps linearly instead of
    jumping, so the commanded tilt never steps faster than the attitude loop can follow (a step
    from +a to -a at the start of braking is what made the drone overshoot the target).
    The profile is integrated once at construction (1 ms steps) and sampled by elapsed time.
    """

    def __init__(self, L, v_max, a_max, j_max, h=1e-3):
        self.L = float(max(L, 0.0))
        v_p = self._peak_speed(self.L, v_max, a_max, j_max)
        t_acc = self._acc_time(v_p, a_max, j_max)
        d_acc = 0.5 * v_p * t_acc
        t_cru = max(0.0, (self.L - 2.0 * d_acc) / v_p) if v_p > 1e-9 else 0.0
        self.T = 2.0 * t_acc + t_cru
        n = int(math.ceil(self.T / h)) + 1
        t = np.arange(n) * h
        a = np.array([self._acc(ti, t_acc, t_cru, v_p, a_max, j_max) for ti in t])
        v = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * h)])
        s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * h)])
        if s[-1] > 1e-9:   # remove the integration residue so the profile ends exactly at L
            s *= self.L / s[-1]
        self._h, self._s, self._v, self._a = h, s, np.maximum(v, 0.0), a

    @staticmethod
    def _acc_time(v, a_max, j_max):
        # time to go from rest to v with limits a_max, j_max (symmetric jerk ramps)
        if v >= a_max * a_max / j_max:
            return v / a_max + a_max / j_max
        return 2.0 * math.sqrt(max(v, 0.0) / j_max)

    @classmethod
    def _peak_speed(cls, L, v_max, a_max, j_max):
        # largest v <= v_max whose accel + decel distance (2 * v * t_acc / 2) fits in L
        if v_max * cls._acc_time(v_max, a_max, j_max) <= L:
            return v_max
        lo, hi = 0.0, v_max
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if mid * cls._acc_time(mid, a_max, j_max) <= L:
                lo = mid
            else:
                hi = mid
        return lo

    @staticmethod
    def _acc(t, t_acc, t_cru, v_p, a_max, j_max):
        # acceleration at time t: accel phase on [0, t_acc], cruise, mirrored decel phase
        def ramp(tau):   # acceleration of the 0 -> v_p phase at time tau in [0, t_acc]
            a_p = min(a_max, math.sqrt(v_p * j_max))
            tj = a_p / j_max
            if tau < tj:
                return j_max * tau
            if tau < t_acc - tj:
                return a_p
            return max(0.0, j_max * (t_acc - tau))
        if t <= t_acc:
            return ramp(t)
        if t <= t_acc + t_cru:
            return 0.0
        tau = t - t_acc - t_cru
        return -ramp(tau) if tau <= t_acc else 0.0

    def sample(self, t):
        """(s, v, a) at elapsed time t; holds (L, 0, 0) after the end."""
        if t >= self.T:
            return self.L, 0.0, 0.0
        i = min(int(t / self._h), len(self._s) - 1)
        return float(self._s[i]), float(self._v[i]), float(self._a[i])


class So3Controller:
    def __init__(self, kp=(3.0, 3.0, 4.0), kv=(3.0, 3.0, 3.5), k_yaw=2.0,
                 hover_throttle=0.588, tilt_max=0.35, yaw_rate_max=1.5,
                 a_xy_max=4.0, a_z_max=4.0):
        # Limits: tilt_max (0.35 rad, ~20 deg) bounds camera pitch, since the camera is rigidly
        # mounted. a_xy_max 4.0 ~ g*tan(tilt_max) + feedback margin; it must be >= the
        # reference deceleration, otherwise the drone overshoots the target and pulls back.
        self.kp = np.asarray(kp, dtype=float)
        self.kv = np.asarray(kv, dtype=float)
        self.k_yaw = float(k_yaw)
        self.hover_throttle = float(hover_throttle)
        self.tilt_max = float(tilt_max)
        self.yaw_rate_max = float(yaw_rate_max)
        self.a_xy_max = float(a_xy_max)
        self.a_z_max = float(a_z_max)

    def update(self, pos_ned, vel_ned, yaw_ned,
               cmd_pos, cmd_vel, cmd_acc, cmd_yaw_ned, cmd_yawrate_ned=0.0):
        """One control step. Returns (roll, pitch, yaw_rate_flu, throttle)."""
        e_p = np.asarray(cmd_pos, float) - np.asarray(pos_ned, float)
        e_v = np.asarray(cmd_vel, float) - np.asarray(vel_ned, float)
        a_des = self.kp * e_p + self.kv * e_v + np.asarray(cmd_acc, float)

        # acceleration limit (gentle start on large errors)
        axy = float(np.linalg.norm(a_des[:2]))
        if axy > self.a_xy_max:
            a_des[:2] *= self.a_xy_max / axy
        a_des[2] = float(np.clip(a_des[2], -self.a_z_max, self.a_z_max))

        # world NED -> body (by current yaw): forward/right acceleration
        cy, sy = math.cos(yaw_ned), math.sin(yaw_ned)
        a_fwd = a_des[0] * cy + a_des[1] * sy
        a_rgt = -a_des[0] * sy + a_des[1] * cy
        f_up = max(G - a_des[2], 1.0)        # required vertical specific force (NED z positive down)

        # acceleration -> attitude (px4ctrl small-coupling mapping): +pitch forward, +roll right (API FLU convention)
        pitch = float(np.clip(math.atan2(a_fwd, f_up), -self.tilt_max, self.tilt_max))
        roll = float(np.clip(math.atan2(a_rgt, f_up), -self.tilt_max, self.tilt_max))

        # thrust magnitude -> throttle (linear in hover throttle)
        thrust_pm = math.sqrt(a_fwd ** 2 + a_rgt ** 2 + f_up ** 2)
        throttle = float(np.clip(self.hover_throttle * thrust_pm / G, 0.05, 0.95))

        # yaw: NED desired rate (feedforward + P), negated for FLU (+CCW)
        rate_ned = cmd_yawrate_ned + self.k_yaw * wrap_pi(cmd_yaw_ned - yaw_ned)
        yaw_rate_flu = float(np.clip(-rate_ned, -self.yaw_rate_max, self.yaw_rate_max))
        return roll, pitch, yaw_rate_flu, throttle
