# -*- coding: utf-8 -*-
"""frontier_voxel.py — voxel-level FUEL-style frontier extraction & clustering.

Frontiers live at the finest voxel scale (= voxel_resolution), following FUEL's
frontier_finder:

  A. surface-deficit voxels (coverage-driven): v in occ_keys, v not in exhausted
     and distinct-view count < target — aligns with the true coverage numerator.
  B. structure-anchored boundary frontier voxels (exploration-driven): a FREE
     voxel whose 6-neighbourhood contains both an UNKNOWN and an OCCUPIED voxel
     (default mode 'occ_adj'). Anchoring to occupied structure keeps
     exploration near the target (open ground generates no frontier).

Both classes are clustered by 26-connected BFS; large clusters are recursively
bisected along their XY principal axis (FUEL splitLargeFrontiers) until each
fits `cluster_size`.

Dormant retirement (voxels leave the active set but can resurrect when the map
changes): proximity (drone passed within dormant_radius for dormant_confirm
rounds), invis (within dormant_invis_range for dormant_invis_k rounds), novp
(no admissible viewpoint for dormant_novp_k rounds, driven from fv_planning),
unrsv (visited viewpoint with clear LOS that still does not resolve them,
driven from mark_observed_los). Only active clusters are exposed; the
completion test (eta peak-ratio) reads the active voxel count via
n_active_clusters().
"""
import numpy as np
from collections import deque

_N6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_N26 = tuple((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
             if not (dx == 0 and dy == 0 and dz == 0))


class FrontierVoxelGrid:
    def __init__(self, grid, target_distinct=1, mode='occ_adj', cluster_size=30.0,
                 occ_near_dist=6.0, cluster_min=2, bbox_min=None, bbox_max=None,
                 done_ratio=0.2, dormant_enable=True, dormant_radius=20.0,
                 dormant_confirm=2, bbox_margin_vox=2,
                 dormant_invis_range=0.0, dormant_invis_k=0, dormant_obs_k=0):
        self.grid = grid                       # perception.VoxelGrid
        self.target = int(target_distinct)
        self.mode = mode                       # 'occ_adj' | 'occ_near' | 'free_unknown'
        self.res = float(grid.resolution)
        self.cluster_size = float(cluster_size)
        self.occ_near_vox = max(1, int(round(occ_near_dist / self.res)))
        self.cluster_min = int(cluster_min)
        self.bbox_min = None if bbox_min is None else np.asarray(bbox_min, dtype=np.float64)
        self.bbox_max = None if bbox_max is None else np.asarray(bbox_max, dtype=np.float64)
        self._boundary_clusters = []           # active class-B clusters (dormant excluded): list of {cells, center, n}
        self._deficit_clusters = []            # class-A clusters
        self._unclustered = set()              # frontier voxels in components smaller than cluster_min (viz only)
        # proximity dormant: passed nearby but not resolved (can resurrect)
        self._dormant_enable = bool(dormant_enable)
        self._dormant_radius = float(dormant_radius)   # distance threshold for "passed nearby"
        self._dormant_confirm = int(dormant_confirm)   # rounds within radius before going dormant
        # invis dormant: still a frontier after invis_k rounds with the drone within invis_range
        # (about the viewpoint standoff), i.e. the unknown side is not observable.
        # Disabled if invis_k <= 0 or range <= 0.
        self._dormant_invis_range = float(dormant_invis_range)
        self._dormant_invis_k = int(dormant_invis_k)
        self._invis_count = {}                 # voxel -> rounds within invis_range
        # unrsv: retire voxels still unresolved after the drone reached a committed viewpoint with
        # clear LOS (node.py calls mark_observed_los()). obs_k <= 0 disables (default).
        self._dormant_obs_k = int(dormant_obs_k)
        self._obs_count = {}                   # voxel -> times observed with LOS but still a frontier
        self._last_obs_stats = None
        self._near_count = {}                  # voxel -> rounds within dormant_radius
        self._tried_voxels = set()             # dormant (retired) boundary voxels
        self._dormant_reason = {}
        self._done_ratio = float(done_ratio)  # eta: done when active voxels fall below this fraction of the peak
        self._bbox_margin = float(bbox_margin_vox) * self.res  # min distance of frontier voxels from bbox faces
        self._active_peak = 0.0
        self._cur_active = 0
        self._n_update = 0

    # ---- bbox tests (voxel centers) ----
    def _in_bbox(self, idx):
        if self.bbox_min is None:
            return True
        cx = (idx[0] + 0.5) * self.res
        cy = (idx[1] + 0.5) * self.res
        cz = (idx[2] + 0.5) * self.res
        return (self.bbox_min[0] <= cx <= self.bbox_max[0]
                and self.bbox_min[1] <= cy <= self.bbox_max[1]
                and self.bbox_min[2] <= cz <= self.bbox_max[2])

    def _in_bbox_margin(self, idx):
        """True if the voxel center is at least _bbox_margin inside every bbox face."""
        if self.bbox_min is None:
            return True
        m = self._bbox_margin
        cx = (idx[0] + 0.5) * self.res
        cy = (idx[1] + 0.5) * self.res
        cz = (idx[2] + 0.5) * self.res
        return (self.bbox_min[0] + m <= cx <= self.bbox_max[0] - m
                and self.bbox_min[1] + m <= cy <= self.bbox_max[1] - m
                and self.bbox_min[2] + m <= cz <= self.bbox_max[2] - m)

    # ---- full recomputation ----
    def update(self, drone_xy=None, exit_radius=0.0, drone_z=None, wp_count=None):
        g = self.grid
        state = g.state
        # snapshot: occ_keys may change concurrently from integrate_scan
        occ_keys = list(g.occ_keys)
        distinct = g.distinct_count
        exhausted = g.exhausted
        OCC = g.OCCUPIED
        # occ latch: voxels once OCC and eroded to FREE are excluded from class B
        latch = g._ever_occ_reverted if getattr(g, '_latch_ever_occ', False) else None

        # A. surface-deficit voxels
        A = [v for v in occ_keys
             if v not in exhausted and distinct.get(v, 0) < self.target and self._in_bbox(v)]

        # B. boundary voxels: FREE neighbors of occ voxels that also have an UNKNOWN 6-neighbor.
        Bset = set()
        if self.mode == 'free_unknown':
            # plain FUEL: all FREE voxels (also explores open ground)
            for v, sv in list(state.items()):
                if sv != g.FREE or not self._in_bbox_margin(v):
                    continue
                if latch is not None and v in latch:
                    continue   # occ latch
                if self._has_unknown_neighbor(state, v):
                    Bset.add(v)
        else:
            # occ_adj / occ_near: candidates from the neighborhood of occ voxels
            rad = 1 if self.mode == 'occ_adj' else self.occ_near_vox
            offs = _N6 if rad == 1 else tuple(
                (dx, dy, dz) for dx in range(-rad, rad + 1) for dy in range(-rad, rad + 1)
                for dz in range(-rad, rad + 1) if (dx or dy or dz))
            FREE = g.FREE
            for o in occ_keys:
                for d in offs:
                    v = (o[0] + d[0], o[1] + d[1], o[2] + d[2])
                    if v in Bset:
                        continue
                    # FREE only: UNKNOWN behind a surface is solid interior and never observable.
                    if state.get(v) != FREE or not self._in_bbox_margin(v):
                        continue
                    if latch is not None and v in latch:
                        continue   # occ latch
                    if self._has_unknown_neighbor(state, v):
                        Bset.add(v)

        # proximity dormant: within dormant_radius (3D) for dormant_confirm rounds and still a
        # frontier -> dormant. Resolved voxels drop out below (_tried_voxels &= Bfull).
        Bfull = Bset      # all current frontier voxels, before removing dormant
        _prox_on = self._dormant_enable and self._dormant_radius > 0
        _invis_on = self._dormant_invis_range > 0 and self._dormant_invis_k > 0
        if drone_xy is not None and (_prox_on or _invis_on):
            dr2 = self._dormant_radius * self._dormant_radius
            ir2 = self._dormant_invis_range * self._dormant_invis_range
            nc = self._near_count
            ivc = self._invis_count
            for v in Bfull:
                cx = (v[0] + 0.5) * self.res
                cy = (v[1] + 0.5) * self.res
                # 3D distance when drone_z is given
                d2 = (cx - drone_xy[0]) ** 2 + (cy - drone_xy[1]) ** 2
                if drone_z is not None:
                    cz = (v[2] + 0.5) * self.res
                    d2 += (cz - drone_z) ** 2
                # proximity
                if _prox_on and d2 < dr2:
                    c2 = nc.get(v, 0) + 1
                    nc[v] = c2
                    if c2 >= self._dormant_confirm:
                        if v not in self._tried_voxels:
                            self._dormant_reason[v] = 'prox'
                        self._tried_voxels.add(v)
                # invis
                if _invis_on and d2 < ir2:
                    ic = ivc.get(v, 0) + 1
                    ivc[v] = ic
                    if ic >= self._dormant_invis_k:
                        if v not in self._tried_voxels:
                            self._dormant_reason[v] = 'invis'
                        self._tried_voxels.add(v)
        # resurrect: voxels no longer frontier leave the dormant set and counters
        self._tried_voxels &= Bfull
        if self._near_count:
            self._near_count = {v: c for v, c in self._near_count.items() if v in Bfull}
        if self._invis_count:
            self._invis_count = {v: c for v, c in self._invis_count.items() if v in Bfull}
        if self._obs_count:                                     # unrsv counters
            self._obs_count = {v: c for v, c in self._obs_count.items() if v in Bfull}
        if self._dormant_reason:                                # dormant reasons (diagnostic)
            self._dormant_reason = {v: r for v, r in self._dormant_reason.items() if v in self._tried_voxels}
        Bset = Bfull - self._tried_voxels
        # Overhead coverage (off by default): upward-facing OCC voxels (FREE directly above) not
        # yet seen from above join the active set, forcing viewpoints above them.
        if getattr(g, '_overhead_coverage', False):
            oseen = g._overhead_seen
            # overhead targets also respect the occ latch
            latch = g._ever_occ_reverted if getattr(g, '_latch_ever_occ', False) else None
            FREE = g.FREE
            for o in occ_keys:
                if o in oseen or o in self._tried_voxels or not self._in_bbox_margin(o):
                    continue
                if latch is not None and o in latch:
                    continue   # occ latch
                if state.get((o[0], o[1], o[2] + 1)) == FREE:   # FREE above = upward-facing surface
                    Bset.add(o)
        self._deficit_clusters = self._cluster(set(A))
        self._boundary_clusters = self._cluster(Bset)   # active (non-dormant) only
        # frontier voxels dropped by cluster_min (viz)
        clustered = set()
        for c in self._boundary_clusters:
            clustered.update(c['cells'])
        self._unclustered = Bset - clustered
        self._cur_active = sum(c['n'] for c in self._boundary_clusters)
        self._active_peak = max(self._active_peak, self._cur_active)
        self._n_update += 1

    # ---- unrsv retirement (called by node.py after reaching and capturing a committed viewpoint) ----
    def mark_observed_los(self, vp_pos, max_range):
        """Retire voxels that remain frontier after being observed from a reached viewpoint.

        The served cluster is the active boundary cluster nearest to vp_pos.
        Each of its voxels within max_range and with clear LOS increments a
        counter; at _dormant_obs_k it becomes dormant ('unrsv'). Counters reset
        when the voxel stops being a frontier. Disabled if obs_k <= 0."""
        k = self._dormant_obs_k
        if k <= 0 or vp_pos is None:
            return
        clusters = list(self._boundary_clusters)     # snapshot against concurrent update()
        if not clusters:
            return
        vx0, vy0, vz0 = float(vp_pos[0]), float(vp_pos[1]), float(vp_pos[2])
        best, bestd = None, float('inf')
        for cl in clusters:
            c = cl['center']
            d = (c[0] - vx0) ** 2 + (c[1] - vy0) ** 2 + (c[2] - vz0) ** 2
            if d < bestd:
                bestd, best = d, cl
        if best is None:
            return
        g = self.grid
        OCC = g.OCCUPIED
        sget = g.state.get
        res = self.res
        vx, vy, vz = vx0 / res, vy0 / res, vz0 / res
        rng_vox = float(max_range) / res
        oc = self._obs_count
        st = {'center': best['center'], 'n': best['n'], 'los': 0, 'retired': 0}
        self._last_obs_stats = st   # diagnostic stats logged by node
        for v in best['cells']:
            if v in self._tried_voxels:
                continue
            dx = (v[0] + 0.5) - vx
            dy = (v[1] + 0.5) - vy
            dz = (v[2] + 0.5) - vz
            d = (dx * dx + dy * dy + dz * dz) ** 0.5
            if d > rng_vox or d < 1e-6:
                continue
            # LOS: unit steps along the ray; OCC before the target means not observed
            n = int(d)
            ux, uy, uz = dx / d, dy / d, dz / d
            blocked = False
            for step in range(1, n):
                if sget((int(vx + ux * step), int(vy + uy * step), int(vz + uz * step))) == OCC:
                    blocked = True
                    break
            if blocked:
                continue
            st['los'] += 1
            c2 = oc.get(v, 0) + 1
            oc[v] = c2
            if c2 >= k:
                self._dormant_reason[v] = 'unrsv'
                self._tried_voxels.add(v)
                st['retired'] += 1

    @staticmethod
    def _neighbor_has(state, v, want_state):
        """True if any 6-neighbor of v has state want_state (UNKNOWN = 0 = missing key)."""
        for d in _N6:
            n = (v[0] + d[0], v[1] + d[1], v[2] + d[2])
            if state.get(n, 0) == want_state:
                return True
        return False

    def _has_unknown_neighbor(self, state, v):
        """True if v has an UNKNOWN 6-neighbor inside the bbox margin."""
        bb = self.bbox_min is not None
        for d in _N6:
            n = (v[0] + d[0], v[1] + d[1], v[2] + d[2])
            if state.get(n, 0) != 0:
                continue
            if bb and not self._in_bbox_margin(n):
                continue
            return True
        return False

    # ---- 26-connected BFS clustering + PCA bisection of large clusters ----
    def _cluster(self, vset):
        clusters = []
        seen = set()
        for seed in vset:
            if seed in seen:
                continue
            q = deque((seed,))
            seen.add(seed)
            cells = []
            while q:
                c = q.popleft()
                cells.append(c)
                for d in _N26:
                    n = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
                    if n in vset and n not in seen:
                        seen.add(n)
                        q.append(n)
            if len(cells) < self.cluster_min:
                continue
            for sub in self._split(cells):
                arr = np.asarray(sub, dtype=np.float64)
                ctr = (arr.mean(axis=0) + 0.5) * self.res
                clusters.append({'cells': sub, 'center': tuple(ctr.tolist()), 'n': len(sub)})
        return clusters

    def _split(self, cells):
        if len(cells) < 4:
            return [cells]
        arr = np.asarray(cells, dtype=np.float64) * self.res
        span = arr.max(axis=0) - arr.min(axis=0)
        if max(span[0], span[1]) <= self.cluster_size:
            return [cells]
        xy = arr[:, :2] - arr[:, :2].mean(axis=0)
        cov = xy.T @ xy
        w, V = np.linalg.eigh(cov)
        axis = V[:, int(np.argmax(w))]
        proj = xy @ axis
        med = float(np.median(proj))
        left = [c for c, p in zip(cells, proj) if p <= med]
        right = [c for c, p in zip(cells, proj) if p > med]
        if not left or not right:
            return [cells]
        return self._split(left) + self._split(right)

    # ---- queries ----
    def n_active_clusters(self):
        """Number of active boundary clusters; 0 means exploration is complete.

        Also returns 0 once the active voxel count drops below done_ratio times
        its peak (the remainder is hard-to-observe residue)."""
        n = len(self._boundary_clusters)
        if n == 0:
            return 0
        # peak-ratio completion test
        if self._active_peak > 0 and self._cur_active < self._active_peak * self._done_ratio:
            return 0
        return n

    def summary(self):
        nb = sum(c['n'] for c in self._boundary_clusters)
        na = sum(c['n'] for c in self._deficit_clusters)
        return ("fvox[%s] boundary=%dcl/%dvox deficit=%dcl/%dvox upd=%d"
                % (self.mode, len(self._boundary_clusters), nb,
                   len(self._deficit_clusters), na, self._n_update))

    def dormant_summary(self):
        """Dormant summary string: total, count per reason, z range."""
        n = len(self._tried_voxels)
        if n == 0:
            return "dormant=0"
        from collections import Counter
        cnt = Counter(self._dormant_reason.get(v, '?') for v in self._tried_voxels)
        zs = sorted((v[2] + 0.5) * self.res for v in self._tried_voxels)
        zmed = zs[len(zs) // 2]
        by = " ".join("%s=%d" % (k, cnt[k]) for k in sorted(cnt))
        return "dormant=%d(%s) z[%.0f..%.0f]med%.0f" % (n, by, zs[0], zs[-1], zmed)

    def dormant_counts(self):
        """Counter of dormant voxels per reason (prox/invis/novp/unrsv; '?' if unknown)."""
        from collections import Counter
        return Counter(self._dormant_reason.get(v, '?') for v in self._tried_voxels)


# ══════════════════════════════════════════════════════════════════════════
# C++ core backend (operator 2), selected by far_backend when FAR_CORE includes frontier.
# Candidate scan, dormant handling, BFS and CPython set construction order are in
# planning/far_core; PCA splitting and dict assembly stay in Python, so output is bit-equivalent.
# ══════════════════════════════════════════════════════════════════════════
try:
    import far_core
except ImportError:
    far_core = None


class _UnclusteredLen(object):
    """Lightweight stand-in for _unclustered that only supports len()."""
    __slots__ = ('_n',)

    def __init__(self, n):
        self._n = int(n)

    def __len__(self):
        return self._n


class FrontierVoxelGridCxx(FrontierVoxelGrid):
    """FrontierVoxelGrid with update() on the C++ core; everything else is inherited.

    Falls back to the Python update when mode != 'occ_adj' or overhead coverage
    is on. Requires a C++ VoxelGridCxx grid.
    """

    def __init__(self, grid, *args, **kw):
        global far_core
        super().__init__(grid, *args, **kw)
        import far_backend
        if far_core is None:
            far_core = far_backend._import_far_core()
        self._cxx_grid = grid._cxx
        mode_int = {'occ_near': 0, 'occ_adj': 1, 'free_unknown': 2}[self.mode]
        bmin = self.bbox_min if self.bbox_min is not None else np.array([-1e9, -1e9, -1e9])
        bmax = self.bbox_max if self.bbox_max is not None else np.array([1e9, 1e9, 1e9])
        self._fc = far_core.FrontierCore(self._cxx_grid)
        self._fc.set_params(float(grid.resolution), int(self.target), mode_int,
                            float(self.cluster_size), int(self.occ_near_vox), int(self.cluster_min),
                            float(bmin[0]), float(bmax[0]), float(bmin[1]), float(bmax[1]),
                            float(bmin[2]), float(bmax[2]),
                            float(self._done_ratio), bool(self._dormant_enable),
                            float(self._dormant_radius), int(self._dormant_confirm),
                            float(self._bbox_margin), float(self._dormant_invis_range),
                            int(self._dormant_invis_k), int(self._dormant_obs_k))
        self._fc.attach(self._tried_voxels, self._obs_count, self._dormant_reason)

    def update(self, drone_xy=None, drone_z=None, wp_count=None):
        import far_backend
        if (not far_backend.use_cxx('frontier') or self.mode != 'occ_adj'
                or getattr(self.grid, '_overhead_coverage', False)):
            return super().update(drone_xy=drone_xy, drone_z=drone_z, wp_count=wp_count)
        dz = None if drone_z is None else float(drone_z)
        a_groups, b_groups, uncl, n_uncl = self._fc.update(drone_xy, dz)
        self._unclustered = {tuple(int(v) for v in row) for row in np.asarray(uncl).reshape(-1, 3)}
        res = self.res
        # Build into locals and assign once: n_active_clusters() is read without the update lock
        # (termination check), and a half-built list would read as "no frontier" -> false completion.
        deficit = []
        for arr in a_groups:
            cells = [tuple(int(v) for v in row) for row in np.asarray(arr)]
            for sub in self._split(cells):
                a = np.asarray(sub, dtype=np.float64)
                ctr = (a.mean(axis=0) + 0.5) * res
                deficit.append({'cells': sub, 'center': tuple(ctr.tolist()), 'n': len(sub)})
        boundary = []
        for arr in b_groups:
            cells = [tuple(int(v) for v in row) for row in np.asarray(arr)]
            for sub in self._split(cells):
                a = np.asarray(sub, dtype=np.float64)
                ctr = (a.mean(axis=0) + 0.5) * res
                boundary.append({'cells': sub, 'center': tuple(ctr.tolist()), 'n': len(sub)})
        self._deficit_clusters = deficit
        self._boundary_clusters = boundary
        self._cur_active = sum(c['n'] for c in self._boundary_clusters)
        self._active_peak = max(self._active_peak, self._cur_active)
        self._n_update += 1
