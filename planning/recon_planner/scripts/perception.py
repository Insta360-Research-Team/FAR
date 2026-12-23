"""perception.py — probabilistic voxel map (Layer 1 of the planner).

Occupancy is a tri-state voxel grid driven by OctoMap-style log-odds
accumulation:

    hit  (surface / scan point) : log_odds += L_HIT , > L_OCC_THRESH → OCCUPIED
    miss (carved free evidence) : log_odds += L_MISS, < L_FREE_THRESH → FREE
    unseen                      : UNKNOWN (key absent)

Free and occupied evidence come from the SAME source — the bridge reprojects
the full-resolution panoramic depth as a per-voxel z-buffer test, so voxels
behind surfaces are structurally never carved (no ray through walls):
  * integrate_free_voxels ← /registered_free_voxels (empty-space voxels → miss)
  * integrate_occ_voxels   ← /registered_occ_voxels (surface shell voxels → hit)
  * integrate_scan          ← /registered_scan (forward point cloud; voxelised
                            point counting supplies occ when occ_from_scan=True)
For every OCCUPIED voxel the unit viewing directions are recorded to maintain a
distinct-view count (>=30 deg apart), which feeds coverage accounting and the
A-class frontier. Voxels once OCCUPIED but eroded back to FREE can be latched
out of frontier candidacy (_latch_ever_occ, see frontier_voxel.py).

Data structures are sparse dicts keyed by (ix, iy, iz); UNKNOWN is encoded by
key absence. A flat-hash-grid C++ core with identical semantics is switchable
via the FAR_CORE environment variable (see planning/far_core/).
"""
import numpy as np
from collections import defaultdict


class VoxelGrid:
    """
    Rolling 3D voxel grid (sparse dict implementation).
    Coordinates are integer voxel indices: ix = floor(x / resolution).
    The world frame is the ROS map frame.
    """

    OCCUPIED = 2
    FREE = 1
    UNKNOWN = 0  # absent key means UNKNOWN

    def __init__(self, resolution=1.0):
        """
        :param resolution: voxel edge length (m)
        """
        self.resolution = float(resolution)
        # dict[(ix, iy, iz)] -> OCCUPIED/FREE
        self.state = {}
        # dict[(ix, iy, iz)] -> list of unit viewing directions; OCCUPIED voxels only
        self.viewing_dirs = defaultdict(list)
        # Incremental distinct-view count: a new viewing dir >30 deg from all selected ones increments it.
        self.distinct_count = {}      # dict[(ix,iy,iz)] → int
        self._distinct_selected = {}  # dict[(ix,iy,iz)] → list of (float,float,float)
        self._distinct_cos_thresh = float(np.cos(np.radians(30.0)))
        # Overhead coverage (off by default): _overhead_seen holds OCC voxels observed from
        # above (viewing_dir z > _overhead_z_min); see frontier_voxel.py.
        self._overhead_coverage = False
        self._overhead_z_min = 0.2            # z threshold for "seen from above" (~11.5 deg elevation)
        self._overhead_seen = set()           # OCC voxels seen from above

        # Observation-quality statistics only (not used by planning): per OCC voxel, distinct
        # directions >30 deg apart, capped at 20. good_obs_pct = share of OCC with >= 2.
        self._obs_stat_dirs = {}      # dict[(ix,iy,iz)] -> selected distinct directions
        self._obs_stat_cap = 20       # max distinct directions per voxel
        self._n_obs_ge2 = 0           # number of OCC voxels with distinct >= 2
        # OCC-only key set
        self.occ_keys = set()
        self._distinct_target = 2      # distinct-view target (set by node)
        # View budget: a voxel observed in >= budget scans without reaching the distinct target
        # is marked exhausted (e.g. self-occluding foliage) and dropped from frontier candidates.
        # 0 disables. Set by node.
        self._view_budget = 0
        self.exhausted = set()         # exhausted voxel indices
        self._n_exhausted = 0
        self._view_attempts = {}       # idx -> number of scans that observed it
        self._last_attempt_scan = {}   # idx -> scan_seq of the last counted observation
        self._scan_seq = 0             # incremented by every integrate_scan
        # counters
        self._n_occupied = 0
        self._n_free = 0
        # isolated-voxel filter: revert OCC voxels with no occupied neighbor in two consecutive passes
        self._isolated_prev = set()

        # ===== log-odds occupancy (OctoMap style) =====
        # Surfaces accumulate hits across frames; spurious voxels later seen through receive
        # misses and erode back to FREE. OCC<->FREE transitions keep occ_keys/distinct
        # bookkeeping in sync (_commit_occupied/_revert_occupied).
        # Reprojection carving: free evidence comes from the bridge's per-voxel z-buffer test,
        # the same source as the OCC shell, so spurious OCC is eroded by apply_miss.
        self._erode_range = 0.0            # max voxel-drone distance (m) at which misses erode OCC; 0 = unlimited
        self._last_scan_origin = None      # last sensor origin (world ENU), used for viewing_dir of occ voxels
        # diagnostic counters of OCC removals: miss = eroded, prune = isolated
        self._n_revert_miss = 0
        self._n_revert_prune = 0
        # occ latch: voxels that were OCC and eroded back to FREE go into _ever_occ_reverted and
        # are permanently excluded from class-B frontier candidates (prevents OCC<->FREE
        # flicker on porous structure). They stay FREE and traversable.
        self._latch_ever_occ = False
        self._ever_occ_reverted = set()
        self.log_odds = {}                 # dict[idx] -> float (absent = 0, p = 0.5)
        # Defaults; node.py overrides them from launch params (~log_odds_*).
        self.L_HIT = 0.85                  # hit increment (p~0.7)
        self.L_MISS = -0.85                # miss decrement (cancels a single grazing hit)
        self.L_MIN = -2.0                  # lower clamp
        self.L_MAX = 3.5                   # upper clamp
        self.L_OCC_THRESH = 0.8            # > this -> OCCUPIED
        self.L_FREE_THRESH = -0.5          # < this -> FREE
        # occ source (~occ_from_scan): True = voxelized point counting of the forward scan;
        # False = occ from the surface shell only.
        self._occ_from_scan = False
        self._occ_min_points = 1

    # ========== coordinates ==========
    def world_to_index(self, p):
        """(x, y, z) -> (ix, iy, iz)"""
        return (int(np.floor(p[0] / self.resolution)),
                int(np.floor(p[1] / self.resolution)),
                int(np.floor(p[2] / self.resolution)))

    def index_to_world(self, idx):
        """(ix, iy, iz) -> voxel center (x, y, z)"""
        return (idx[0] * self.resolution + self.resolution / 2.0,
                idx[1] * self.resolution + self.resolution / 2.0,
                idx[2] * self.resolution + self.resolution / 2.0)

    # ========== queries ==========
    def is_occupied(self, idx):
        return self.state.get(idx) == self.OCCUPIED

    def is_free(self, idx):
        return self.state.get(idx) == self.FREE

    # ========== updates ==========
    def _commit_occupied(self, idx):
        """Mark OCCUPIED and update occ_keys / counters (viewing dirs untouched)."""
        prev = self.state.get(idx)
        if prev == self.OCCUPIED:
            return
        if prev == self.FREE:
            self._n_free -= 1
        self._n_occupied += 1
        self.state[idx] = self.OCCUPIED
        self.occ_keys.add(idx)

    def _revert_occupied(self, idx):
        """Erode OCCUPIED -> FREE and undo all bookkeeping of _commit_occupied and distinct views."""
        if self.state.get(idx) != self.OCCUPIED:
            return
        self._n_occupied -= 1
        self.occ_keys.discard(idx)
        self.state[idx] = self.FREE
        self._n_free += 1
        if idx in self.exhausted:
            self.exhausted.discard(idx)
            self._n_exhausted -= 1
        # clear distinct / view caches (rebuilt if it becomes OCC again)
        self.viewing_dirs.pop(idx, None)
        self.distinct_count.pop(idx, None)
        self._distinct_selected.pop(idx, None)
        self._overhead_seen.discard(idx)   # clear overhead record
        self._view_attempts.pop(idx, None)
        self._last_attempt_scan.pop(idx, None)
        # keep observation-quality stats in sync
        _osel = self._obs_stat_dirs.pop(idx, None)
        if _osel is not None and len(_osel) >= 2:
            self._n_obs_ge2 -= 1
        # occ latch: exclude from class-B frontier from now on
        if self._latch_ever_occ:
            self._ever_occ_reverted.add(idx)

    def _record_view(self, idx, viewing_dir):
        """Record a viewing direction for an OCCUPIED voxel and update its distinct count."""
        if len(self.viewing_dirs[idx]) < 8:
            self.viewing_dirs[idx].append(viewing_dir)
        self._update_distinct_cache(idx, viewing_dir)

    def _record_obs_stat(self, idx, viewing_dir):
        """Observation-quality statistic, independent of planning: count distinct (>30 deg)
        directions up to the cap; _n_obs_ge2 increments when a voxel reaches 2."""
        sel = self._obs_stat_dirs.get(idx)
        v0 = float(viewing_dir[0]); v1 = float(viewing_dir[1]); v2 = float(viewing_dir[2])
        if sel is None:
            self._obs_stat_dirs[idx] = [(v0, v1, v2)]   # first direction (distinct = 1)
            return
        if len(sel) >= self._obs_stat_cap:
            return
        cos_thresh = self._distinct_cos_thresh
        for s in sel:
            if (v0 * s[0] + v1 * s[1] + v2 * s[2]) >= cos_thresh:
                return   # within 30 deg of a selected direction
        old_len = len(sel)
        sel.append((v0, v1, v2))
        if old_len == 1:      # 1 -> 2
            self._n_obs_ge2 += 1

    def good_obs_pct(self):
        """Percentage of OCC voxels observed from >= 2 distinct (>30 deg) directions."""
        n = self._n_occupied
        return (100.0 * self._n_obs_ge2 / n) if n > 0 else 0.0

    def obs_hist(self):
        """Histogram of length cap+1: h[k] = number of OCC voxels with exactly k distinct directions."""
        h = np.zeros(self._obs_stat_cap + 1, dtype=np.int64)
        cap = self._obs_stat_cap
        for idx in self.occ_keys:
            c = len(self._obs_stat_dirs.get(idx, ()))
            h[c if c <= cap else cap] += 1
        return h

    def apply_hit(self, idx, viewing_dir=None):
        """Hit: log_odds += L_HIT, clipped to L_MAX; above L_OCC_THRESH -> OCCUPIED; record view if OCC."""
        lo = min(self.L_MAX, self.log_odds.get(idx, 0.0) + self.L_HIT)
        self.log_odds[idx] = lo
        if lo > self.L_OCC_THRESH and self.state.get(idx) != self.OCCUPIED:
            self._commit_occupied(idx)
        if viewing_dir is not None and self.state.get(idx) == self.OCCUPIED:
            # planning distinct count: stop recording once the target is reached
            if self.distinct_count.get(idx, 0) < self._distinct_target:
                self._record_view(idx, viewing_dir)
            # observation-quality stats (not capped by the planning target)
            self._record_obs_stat(idx, viewing_dir)
            # overhead coverage (off by default): vd points to the sensor; z above threshold = seen from above
            if self._overhead_coverage and viewing_dir[2] > self._overhead_z_min:
                self._overhead_seen.add(idx)

    def apply_miss(self, idx):
        """Miss: log_odds += L_MISS, clipped to L_MIN; OCC at or below L_OCC_THRESH erodes to FREE,
        other voxels below L_FREE_THRESH become FREE."""
        lo = max(self.L_MIN, self.log_odds.get(idx, 0.0) + self.L_MISS)
        self.log_odds[idx] = lo
        st = self.state.get(idx)
        if st == self.OCCUPIED:
            if lo <= self.L_OCC_THRESH:
                self._n_revert_miss += 1
                self._revert_occupied(idx)
        elif lo < self.L_FREE_THRESH and st != self.FREE:
            self._n_free += 1
            self.state[idx] = self.FREE

    def _update_distinct_cache(self, idx, viewing_dir):
        """Incrementally update the per-voxel distinct-view count and view budget."""
        cos_thresh = self._distinct_cos_thresh
        selected = self._distinct_selected.get(idx)
        if selected is None:
            v0 = float(viewing_dir[0])
            v1 = float(viewing_dir[1])
            v2 = float(viewing_dir[2])
            self._distinct_selected[idx] = [(v0, v1, v2)]
            self.distinct_count[idx] = 1
            self._view_attempts[idx] = 1
            self._last_attempt_scan[idx] = self._scan_seq
            return
        if len(selected) >= self._distinct_target:
            return
        if idx in self.exhausted:
            return   # exhausted is permanent
        # view budget counts scans, not points
        if self._last_attempt_scan.get(idx) != self._scan_seq:
            self._last_attempt_scan[idx] = self._scan_seq
            self._view_attempts[idx] = self._view_attempts.get(idx, 1) + 1
        v0 = float(viewing_dir[0])
        v1 = float(viewing_dir[1])
        v2 = float(viewing_dir[2])
        is_distinct = True
        for s in selected:
            if (v0 * s[0] + v1 * s[1] + v2 * s[2]) >= cos_thresh:
                is_distinct = False
                break
        if is_distinct:
            selected.append((v0, v1, v2))
            self.distinct_count[idx] = len(selected)
        # budget used up without reaching the target -> exhausted (dropped from frontier candidates)
        if (self._view_budget > 0
                and len(selected) < self._distinct_target
                and self._view_attempts.get(idx, 0) >= self._view_budget):
            self.exhausted.add(idx)
            self._n_exhausted += 1

    def prune_isolated_occ(self):
        """Revert OCC voxels with no occupied 26-neighbor in two consecutive passes.

        The two-pass rule spares new surface voxels whose neighbors have not
        appeared yet. Returns the number of reverted voxels."""
        OCC = self.OCCUPIED
        state_get = self.state.get
        isolated = set()
        for idx in list(self.occ_keys):
            i, j, k = idx
            has_nb = False
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for dk in (-1, 0, 1):
                        if di == 0 and dj == 0 and dk == 0:
                            continue
                        if state_get((i + di, j + dj, k + dk)) == OCC:
                            has_nb = True
                            break
                    if has_nb:
                        break
                if has_nb:
                    break
            if not has_nb:
                isolated.add(idx)
        # isolated in this pass and the previous one
        to_prune = isolated & self._isolated_prev
        for idx in to_prune:
            if self.state.get(idx) == OCC:
                self._n_revert_prune += 1
                self._revert_occupied(idx)
                self.log_odds[idx] = 0.0   # reset to neutral so a real surface recovers on the next hit
        # remaining isolated voxels get one more pass
        self._isolated_prev = isolated - to_prune
        return len(to_prune)

    # ========== scan integration ==========
    def integrate_scan(self, sensor_origin, points, voxel_dedupe=True):
        """Record the sensor origin for this scan; with occ_from_scan, voxelize the
        forward point cloud (float32 divide then floor) and apply_hit voxels with
        at least occ_min_points points. An empty scan still increments scan_seq.

        :param sensor_origin: (3,) sensor position (world ENU)
        :param points: (N, 3) forward point cloud (world frame)
        :param voxel_dedupe: unused, kept for signature compatibility
        """
        self._scan_seq += 1  # view budget counts scans
        if points.shape[0] == 0:
            return
        origin = np.asarray(sensor_origin, dtype=np.float32)
        self._last_scan_origin = origin  # used by integrate_occ_voxels

        # occupancy by point count
        if self._occ_from_scan:
            pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
            idx = np.floor(pts / self.resolution).astype(np.int64)
            uniq, counts = np.unique(idx, axis=0, return_counts=True)
            res = self.resolution
            for v in uniq[counts >= self._occ_min_points]:
                ix, iy, iz = int(v[0]), int(v[1]), int(v[2])
                dx = origin[0] - (ix + 0.5) * res
                dy = origin[1] - (iy + 0.5) * res
                dz = origin[2] - (iz + 0.5) * res
                n = (dx * dx + dy * dy + dz * dz) ** 0.5
                vd = np.array([dx / n, dy / n, dz / n], dtype=np.float32) if n > 1e-3 else None
                self.apply_hit((ix, iy, iz), vd)

    def integrate_free_voxels(self, voxel_centers, drone_pos=None):
        """Reprojection carving: apply_miss to free voxels that passed the bridge's z-buffer test.

        UNKNOWN becomes FREE; OCC voxels seen through erode via log-odds."""
        pts = np.asarray(voxel_centers, dtype=np.float32).reshape(-1, 3)
        if pts.shape[0] == 0:
            return
        idx = np.floor(pts / self.resolution).astype(np.int64)
        OFF = np.int64(1 << 19); B = np.int64(1 << 20)
        packed = (idx[:, 0] + OFF) * B * B + (idx[:, 1] + OFF) * B + (idx[:, 2] + OFF)
        uniq = np.unique(packed)
        ux = (uniq // (B * B)) - OFF
        rem = uniq % (B * B)
        uy = (rem // B) - OFF
        uz = (rem % B) - OFF
        # skip voxels already FREE; only UNKNOWN and OCC need a miss
        state = self.state
        FREE = self.FREE
        OCC = self.OCCUPIED
        res = self.resolution
        # Free marking has no range limit, but eroding OCC is limited to _erode_range
        # (grazing-angle errors grow with distance).
        er2 = None
        if drone_pos is not None and self._erode_range > 0.0:
            er2 = float(self._erode_range) ** 2
            dp0, dp1, dp2 = float(drone_pos[0]), float(drone_pos[1]), float(drone_pos[2])
        for i in range(uniq.shape[0]):
            t = (int(ux[i]), int(uy[i]), int(uz[i]))
            st = state.get(t)
            if st == FREE:
                continue
            if st == OCC and er2 is not None:
                cx = (int(ux[i]) + 0.5) * res; cy = (int(uy[i]) + 0.5) * res; cz = (int(uz[i]) + 0.5) * res
                if (cx - dp0) ** 2 + (cy - dp1) ** 2 + (cz - dp2) ** 2 > er2:
                    continue   # far OCC: do not erode
            self.apply_miss(t)

    def integrate_occ_voxels(self, voxel_centers):
        """apply_hit to surface-shell voxels from the bridge's depth reprojection.

        viewing_dir points from the voxel to the last sensor origin."""
        pts = np.asarray(voxel_centers, dtype=np.float32).reshape(-1, 3)
        if pts.shape[0] == 0:
            return
        idx = np.floor(pts / self.resolution).astype(np.int64)
        OFF = np.int64(1 << 19); B = np.int64(1 << 20)
        uniq = np.unique((idx[:, 0] + OFF) * B * B + (idx[:, 1] + OFF) * B + (idx[:, 2] + OFF))
        ux = (uniq // (B * B)) - OFF
        rem = uniq % (B * B)
        uy = (rem // B) - OFF
        uz = (rem % B) - OFF
        origin = self._last_scan_origin
        res = self.resolution
        for i in range(uniq.shape[0]):
            ix = int(ux[i]); iy = int(uy[i]); iz = int(uz[i])
            vd = None
            if origin is not None:
                dx = origin[0] - (ix + 0.5) * res
                dy = origin[1] - (iy + 0.5) * res
                dz = origin[2] - (iz + 0.5) * res
                n = (dx * dx + dy * dy + dz * dz) ** 0.5
                if n > 1e-3:
                    vd = np.array([dx / n, dy / n, dz / n], dtype=np.float32)
            self.apply_hit((ix, iy, iz), vd)

    # ========== neighbors ==========
    @staticmethod
    def neighbors_6(idx):
        """6-connected (face) neighbors."""
        i, j, k = idx
        return [(i+1, j, k), (i-1, j, k),
                (i, j+1, k), (i, j-1, k),
                (i, j, k+1), (i, j, k-1)]

    # ========== statistics ==========
    @property
    def num_occupied(self):
        return self._n_occupied

    @property
    def num_known(self):
        return self._n_occupied + self._n_free



# ══════════════════════════════════════════════════════════════════════════
# C++ core backend (operator 1), selected by far_backend when FAR_CORE=cxx.
# The C++ core is a bit-equivalent port of VoxelGrid above.
# ══════════════════════════════════════════════════════════════════════════
try:
    import far_core
except ImportError:          # see planning/far_core; far_backend retries after fixing sys.path
    far_core = None

import numpy as _np


class VoxelGridCxx(object):
    """C++-backed VoxelGrid with the same public interface.

    occ_keys is a real CPython set that the C++ core keeps in sync via
    PySet_Add/Discard on commit/revert, so its iteration order matches the
    reference exactly (frontier clustering order depends on this).
    state/log_odds/distinct_count/exhausted/_ever_occ_reverted are read-only views.
    """

    OCCUPIED = 2
    FREE = 1
    UNKNOWN = 0

    # attributes set by node.py -> C++ set_params keys
    _PARAM_MAP = {
        'L_HIT': 'l_hit', 'L_MISS': 'l_miss', 'L_MIN': 'l_min', 'L_MAX': 'l_max',
        'L_OCC_THRESH': 'l_occ_thresh', 'L_FREE_THRESH': 'l_free_thresh',
        '_latch_ever_occ': 'latch', '_erode_range': 'erode',
        '_occ_from_scan': 'occ_scan', '_occ_min_points': 'occ_min',
        '_distinct_target': 'dtarget', '_distinct_cos_thresh': 'dcos',
        '_view_budget': 'budget',
        '_overhead_coverage': 'overhead', '_overhead_z_min': 'ozmin',
    }

    def __init__(self, resolution=1.0):
        global far_core
        if far_core is None:
            import far_backend
            far_core = far_backend._import_far_core()
        self.resolution = float(resolution)
        self._cxx = far_core.VoxelCore(self.resolution)
        self.occ_keys = set()                     # facade holds the strong reference
        self._cxx.attach_occ_set(self.occ_keys)
        self._p = dict(l_hit=0.85, l_miss=-0.85, l_min=-2.0, l_max=3.5,
                       l_occ_thresh=0.8, l_free_thresh=-0.5, latch=False, erode=0.0,
                       occ_scan=False, occ_min=1, dtarget=2,
                       dcos=float(_np.cos(_np.radians(30.0))), budget=0,
                       overhead=False, ozmin=0.2)
        self._push()

    # parameter injection via __setattr__
    def __setattr__(self, k, v):
        object.__setattr__(self, k, v)
        m = getattr(self, '_PARAM_MAP', {}).get(k) if k != '_PARAM_MAP' else None
        if m is not None and hasattr(self, '_p'):
            self._p[m] = v
            self._push()

    def _push(self):
        p = self._p
        self._cxx.set_params(p['l_hit'], p['l_miss'], p['l_min'], p['l_max'],
                             p['l_occ_thresh'], p['l_free_thresh'], p['latch'], p['erode'],
                             p['occ_scan'], p['occ_min'], p['dtarget'], p['dcos'],
                             p['budget'], p['overhead'], p['ozmin'])

    # read-only views / counters
    @property
    def state(self):
        return far_core.make_state_view(self._cxx)

    @property
    def log_odds(self):
        return far_core.make_log_odds_view(self._cxx)

    @property
    def distinct_count(self):
        return far_core.make_distinct_view(self._cxx)

    @property
    def exhausted(self):
        return far_core.make_key_set_view(self._cxx, 0)

    @property
    def _ever_occ_reverted(self):
        return far_core.make_key_set_view(self._cxx, 1)

    @property
    def num_occupied(self):
        return self._cxx.num_occupied

    @property
    def num_known(self):
        return self._cxx.num_known

    @property
    def _scan_seq(self):
        return self._cxx._scan_seq

    @property
    def _n_obs_ge2(self):
        return self._cxx._n_obs_ge2

    @property
    def _n_revert_miss(self):
        return self._cxx._n_revert_miss

    @property
    def _n_revert_prune(self):
        return self._cxx._n_revert_prune

    def good_obs_pct(self):
        return self._cxx.good_obs_pct

    def obs_hist(self):
        return self._cxx.obs_hist()

    # coordinates / neighbors (same Python code as the reference)
    def world_to_index(self, p):
        return (int(_np.floor(p[0] / self.resolution)),
                int(_np.floor(p[1] / self.resolution)),
                int(_np.floor(p[2] / self.resolution)))

    def index_to_world(self, idx):
        return (idx[0] * self.resolution + self.resolution / 2.0,
                idx[1] * self.resolution + self.resolution / 2.0,
                idx[2] * self.resolution + self.resolution / 2.0)

    def is_occupied(self, idx):
        return self.state.get(idx) == self.OCCUPIED

    def is_free(self, idx):
        return self.state.get(idx) == self.FREE

    @staticmethod
    def neighbors_6(idx):
        i, j, k = idx
        return [(i + 1, j, k), (i - 1, j, k),
                (i, j + 1, k), (i, j - 1, k),
                (i, j, k + 1), (i, j, k - 1)]

    # operator 1
    def integrate_scan(self, sensor_origin, points, voxel_dedupe=True):
        pts = _np.asarray(points, dtype=_np.float32).reshape(-1, 3)
        if pts.shape[0] == 0:
            self._cxx.integrate_scan(_np.zeros(3, _np.float32), pts)   # still increments scan_seq
            return
        origin = _np.asarray(sensor_origin, dtype=_np.float32)
        self._cxx.integrate_scan(origin, pts)

    def integrate_free_voxels(self, voxel_centers, drone_pos=None):
        pts = _np.asarray(voxel_centers, dtype=_np.float32).reshape(-1, 3)
        dp = None
        if drone_pos is not None:
            dp = _np.asarray(drone_pos, dtype=_np.float32)
        self._cxx.integrate_free_voxels(pts, dp)

    def integrate_occ_voxels(self, voxel_centers):
        pts = _np.asarray(voxel_centers, dtype=_np.float32).reshape(-1, 3)
        self._cxx.integrate_occ_voxels(pts)

    def prune_isolated_occ(self):
        return int(self._cxx.prune_isolated_occ())

    def apply_hit(self, idx, viewing_dir=None):
        vd = None if viewing_dir is None else tuple(float(x) for x in viewing_dir)
        self._cxx.apply_hit(tuple(idx), vd)

    def apply_miss(self, idx):
        self._cxx.apply_miss(tuple(idx))
