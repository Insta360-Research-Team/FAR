"""transit_geom.py — collision geometry + transit A* (GeometryMixin)

Pure geometry / collision primitives over the occupancy grid:

  _is_clear_by_raycast : 14-direction (6 axes + 8 diagonals) ray test deciding
                         whether a candidate position is enclosed by
                         structure (used by viewpoint clearance AND transit
                         point snapping);
  _segment_blocked      : line-of-sight test along a segment (voxel stepping;
                         transit_strict mode uses an exact 3D DDA voxel
                         traversal);
  _astar_clear_path     : 26-connected A* on FREE voxels with an occupancy
                         inflation ring (astar_inflate) and UNKNOWN treated as
                         hard obstacles; searches the full drone→target path in
                         one shot and string-pulls the furthest directly
                         reachable vertex for a transit hop.

Reads self.grid / voxel_resolution / _astar_inflate / _wp_max_step /
gt_bbox_min/max / drone_pose / rc_clearance_*; no __init__ of its own.
"""
import heapq
import numpy as np


# Raycast clearance: cast rays in 14 directions (6 axes + 8 body diagonals) and
# reject the position if the number of blocked directions reaches the threshold.
# Used by viewpoint clearance and transit point snapping.
_RAYCAST_DIRS_14 = (
    ( 1,  0,  0), (-1,  0,  0),
    ( 0,  1,  0), ( 0, -1,  0),
    ( 0,  0,  1), ( 0,  0, -1),
    ( 1,  1,  1), ( 1,  1, -1), ( 1, -1,  1), ( 1, -1, -1),
    (-1,  1,  1), (-1,  1, -1), (-1, -1,  1), (-1, -1, -1),
)


def _is_clear_by_raycast(pos, voxel_grid, max_steps, blocked_thresh):
    """Return True if pos is not enclosed by OCC (fewer than blocked_thresh of 14 rays blocked); early exit."""
    import far_backend
    if far_backend.use_cxx('visib') and hasattr(voxel_grid, '_cxx'):
        far_core = far_backend._import_far_core()
        return bool(far_core.is_clear_by_raycast(
            voxel_grid._cxx, np.asarray(pos, dtype=np.float64),
            int(max_steps), int(blocked_thresh)))
    ox, oy, oz = voxel_grid.world_to_index(pos)
    state_get = voxel_grid.state.get
    OCC = voxel_grid.OCCUPIED
    n_blocked = 0
    n_dirs = len(_RAYCAST_DIRS_14)
    for i, (dx, dy, dz) in enumerate(_RAYCAST_DIRS_14):
        blocked = False
        for step in range(1, max_steps + 1):
            if state_get((ox + dx * step, oy + dy * step, oz + dz * step)) == OCC:
                blocked = True
                break
        if blocked:
            n_blocked += 1
            if n_blocked >= blocked_thresh:
                return False
        if n_blocked + (n_dirs - i - 1) < blocked_thresh:
            return True
    return n_blocked < blocked_thresh


class GeometryMixin:
    """Collision geometry and transit obstacle avoidance (mixin for PanoramicActiveReconNode)."""

    def _traverse_voxels(self, p0, p1):
        """All voxels crossed by segment p0->p1, inclusive (3D DDA, Amanatides-Woo).

        Used in transit_strict mode; uniform sampling can skip one-voxel-thick
        walls on diagonal segments. On tMax ties at edges/corners axes advance
        one at a time, so both neighboring voxels are visited (conservative)."""
        res = float(self.voxel_resolution)
        a = np.asarray(p0, dtype=np.float64) / res
        b = np.asarray(p1, dtype=np.float64) / res
        idx = [int(np.floor(a[i])) for i in range(3)]
        end = [int(np.floor(b[i])) for i in range(3)]
        d = b - a
        stp, tmax, tdel = [0, 0, 0], [np.inf] * 3, [np.inf] * 3
        for i in range(3):
            if d[i] > 0:
                stp[i] = 1
                tmax[i] = (idx[i] + 1 - a[i]) / d[i]
                tdel[i] = 1.0 / d[i]
            elif d[i] < 0:
                stp[i] = -1
                tmax[i] = (a[i] - idx[i]) / -d[i]
                tdel[i] = -1.0 / d[i]
        out = [tuple(idx)]
        for _ in range(sum(abs(end[i] - idx[i]) for i in range(3)) + 3):
            if idx == end:
                break
            ax = int(np.argmin(tmax))
            if tmax[ax] > 1.0:
                break
            idx[ax] += stp[ax]
            tmax[ax] += tdel[ax]
            out.append(tuple(idx))
        return out

    def _segment_blocked(self, p0, p1):
        """Line-of-sight test: True if segment p0->p1 is blocked.

        Default: step along the segment at voxel resolution, blocked if any
        step hits OCCUPIED. transit_strict: exact voxel traversal with the same
        criterion as A* (any non-FREE voxel blocks, endpoints exempt), so
        string-pulling is never looser than A*."""
        g = self.grid
        if getattr(self, '_transit_strict', False):
            vox = self._traverse_voxels(p0, p1)
            sget = g.state.get
            FREE = g.FREE
            return any(sget(v, 0) != FREE for v in vox[1:-1])
        seg = np.asarray(p1, dtype=np.float32) - np.asarray(p0, dtype=np.float32)
        L = float(np.linalg.norm(seg))
        if L < 1e-3:
            return False
        n = int(np.ceil(L / max(self.voxel_resolution, 1e-3)))
        step = seg / n
        state_get = g.state.get
        OCC = g.OCCUPIED
        # start at step 1 (skip the drone's own voxel)
        for k in range(1, n + 1):
            pt = np.asarray(p0, dtype=np.float32) + step * k
            if state_get(g.world_to_index(pt)) == OCC:
                return True
        return False

    def _segment_probe(self, p0, p1):
        """Diagnostic segment probe: count OCC/UNKNOWN/FREE steps along p0->p1.

        A segment with no OCC but many UNKNOWN steps passes _segment_blocked
        while crossing unobserved structure. Returns (n_occ, n_unk, n_free)."""
        g = self.grid
        if g is None:
            return (0, 0, 0)
        if getattr(self, '_transit_strict', False):   # exact traversal (skip start voxel, include end)
            sget = g.state.get
            n_occ = n_unk = n_free = 0
            for v in self._traverse_voxels(p0, p1)[1:]:
                st = sget(v, 0)
                if st == g.OCCUPIED:
                    n_occ += 1
                elif st == g.FREE:
                    n_free += 1
                else:
                    n_unk += 1
            return (n_occ, n_unk, n_free)
        p0 = np.asarray(p0, dtype=np.float32)
        p1 = np.asarray(p1, dtype=np.float32)
        seg = p1 - p0
        L = float(np.linalg.norm(seg))
        if L < 1e-3:
            return (0, 0, 0)
        n = int(np.ceil(L / max(self.voxel_resolution, 1e-3)))
        step = seg / n
        sget = g.state.get
        OCC = g.OCCUPIED
        FREE = g.FREE
        n_occ = n_unk = n_free = 0
        for k in range(1, n + 1):
            st = sget(g.world_to_index(p0 + step * k), 0)
            if st == OCC:
                n_occ += 1
            elif st == FREE:
                n_free += 1
            else:
                n_unk += 1
        return (n_occ, n_unk, n_free)

    def _pos_near_occ(self, pos, k):
        """True if any OCC voxel lies within Chebyshev distance k of pos (world). Always False for k<=0."""
        g = self.grid
        if g is None or k <= 0:
            return False
        import far_backend
        if far_backend.use_cxx('visib') and hasattr(g, '_cxx'):
            far_core = far_backend._import_far_core()
            return bool(far_core.pos_near_occ(
                g._cxx, np.asarray(pos, dtype=np.float64), int(k)))
        sget = g.state.get
        OCC = g.OCCUPIED
        cx, cy, cz = g.world_to_index(pos)
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                for dz in range(-k, k + 1):
                    if sget((cx + dx, cy + dy, cz + dz), 0) == OCC:
                        return True
        return False

    def _astar_clear_path(self, p0, p1):
        """Transit path search: 26-connected A* on the observed grid from drone (p0) to target (p1).

        A voxel is traversable if it is FREE and no OCC lies within
        astar_inflate voxels; UNKNOWN is a hard obstacle. The goal is exempt
        from inflation (viewpoints sit at standoff distance). The search domain
        is the drone/target bounding box plus inflation and margin, solved in
        one shot. If the expansion cap is hit, the expanded node closest to the
        goal is used. Ties in the heap break by (f, g, (ix, iy, iz)).

        Returns (path as world-coordinate list, reached_goal), or None if the
        drone cannot expand a single step."""
        g = self.grid
        if g is None:
            return None
        import far_backend
        if far_backend.use_cxx('astar') and hasattr(g, '_cxx'):
            far_core = far_backend._import_far_core()
            path, reached, expanded = far_core.astar_clear_path(
                g._cxx, np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64),
                int(self._astar_inflate), bool(getattr(self, '_transit_strict', False)),
                float(getattr(self, '_astar_margin_m', 0.0)),
                float(getattr(self, '_astar_unknown_cost', 4.0)))
            self._astar_last_expanded = int(expanded)
            if path is None:
                return None
            pa = np.asarray(path, dtype=np.float32)
            return [pa[i].copy() for i in range(pa.shape[0])], bool(reached)
        res = float(self.voxel_resolution)
        OCC = g.OCCUPIED
        FREE = g.FREE
        UNKNOWN = g.UNKNOWN
        sget = g.state.get
        s = g.world_to_index(p0)
        t = g.world_to_index(p1)
        if s == t:
            return ([np.asarray(p0, dtype=np.float32), np.asarray(p1, dtype=np.float32)], True)
        NB26 = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                if not (dx == 0 and dy == 0 and dz == 0)]
        # transit_strict corner rule: a diagonal step requires all axis-aligned intermediate
        # voxels (proper subsets of its nonzero components; 2 for 2-axis, 6 for 3-axis) to be
        # traversable, so the path cannot slip between OCC voxels sharing only an edge/corner.
        strict = getattr(self, '_transit_strict', False)
        CORNER = {}
        if strict:
            for m in NB26:
                nz = [i for i in range(3) if m[i] != 0]
                mids = []
                for mask in range(1, (1 << len(nz)) - 1):
                    v = [0, 0, 0]
                    for j, ax in enumerate(nz):
                        if mask >> j & 1:
                            v[ax] = m[ax]
                    mids.append(tuple(v))
                CORNER[m] = mids
        k = max(0, self._astar_inflate)
        INFL = [(dx, dy, dz) for dx in range(-k, k + 1) for dy in range(-k, k + 1)
                for dz in range(-k, k + 1) if not (dx == 0 and dy == 0 and dz == 0)]
        # UNKNOWN is traversable at a cost penalty (optimistic planning): the segment check that
        # gates dispatch (_segment_blocked) already treats UNKNOWN as passable, so a FREE-only
        # search can declare "no path" where the drone is merely at the edge of the observed map
        # (huge outdoor scenes: most of the air is still UNKNOWN). OCC stays a hard obstacle with
        # inflation; transit_strict keeps the old FREE-only semantics.
        unk_cost = float(getattr(self, '_astar_unknown_cost', 4.0))
        unk_ok = (not strict) and unk_cost > 0.0

        def blocked(idx):
            st = sget(idx, 0)
            if st != FREE and not (st == UNKNOWN and unk_ok):
                return True                       # OCC always; UNKNOWN unless optimistic mode
            for dx, dy, dz in INFL:               # OCC inflation by astar_inflate voxels
                if sget((idx[0] + dx, idx[1] + dy, idx[2] + dz), 0) == OCC:
                    return True
            return False

        # Search domain: drone/target bounding box + margin. astar_margin_m > 0 sets a metric
        # lower bound on the margin (k+4 voxels can be too small with fine voxels indoors).
        marg = max(k + 4, int(np.ceil(float(getattr(self, '_astar_margin_m', 0.0)) / res)))
        lo = (min(s[0], t[0]) - marg, min(s[1], t[1]) - marg, min(s[2], t[2]) - marg)
        hi = (max(s[0], t[0]) + marg, max(s[1], t[1]) + marg, max(s[2], t[2]) + marg)
        CAP = 60000                            # expansion cap (performance guard; falls back to best)

        def heur(a):
            return ((a[0] - t[0]) ** 2 + (a[1] - t[1]) ** 2 + (a[2] - t[2]) ** 2) ** 0.5

        openq = [(heur(s), 0.0, s)]
        came = {}
        gsc = {s: 0.0}
        best = s
        best_h = heur(s)
        local = None
        n = 0
        while openq:
            n += 1
            if n > CAP:
                break                              # over cap -> use best (closest to goal)
            _, gc, cur = heapq.heappop(openq)
            if gc > gsc.get(cur, 1e18):
                continue                           # stale heap entry
            hc = heur(cur)
            if hc < best_h:
                best_h = hc
                best = cur
            if cur == t:
                local = t
                break
            for dx, dy, dz in NB26:
                nx = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                if nx[0] < lo[0] or nx[0] > hi[0] or nx[1] < lo[1] or nx[1] > hi[1] \
                        or nx[2] < lo[2] or nx[2] > hi[2]:
                    continue
                if nx != t and blocked(nx):        # goal exempt from inflation/UNKNOWN
                    continue
                if strict and any(blocked((cur[0] + a, cur[1] + b, cur[2] + c))
                                  for a, b, c in CORNER[(dx, dy, dz)]):
                    continue                           # corner cutting through a thin wall
                mult = unk_cost if (unk_ok and sget(nx, 0) == UNKNOWN) else 1.0
                ng = gc + mult * (dx * dx + dy * dy + dz * dz) ** 0.5
                if ng < gsc.get(nx, 1e18):
                    gsc[nx] = ng
                    came[nx] = cur
                    heapq.heappush(openq, (ng + heur(nx), ng, nx))
        if local is None:
            local = best                           # goal not reached -> closest expanded node
        self._astar_last_expanded = n              # diagnostic: <=1 means the drone itself is boxed in
        if local == s:
            return None                            # no expansion: drone fully enclosed by OCC/UNKNOWN
        idxpath = [local]
        c = local
        while c != s:
            c = came[c]
            idxpath.append(c)
        idxpath.reverse()
        path = [np.asarray(g.index_to_world(i), dtype=np.float32) for i in idxpath]
        path[0] = np.asarray(p0, dtype=np.float32)      # exact endpoints instead of voxel centers
        if local == t:
            path[-1] = np.asarray(p1, dtype=np.float32)
        return (path, local == t)

    def _near_unreach(self, p):
        """transit_strict: True if p is within 2 voxels of a target already found unreachable by A*."""
        u = getattr(self, '_unreach_pts', None)
        if not u:
            return False
        r2 = (2.0 * float(self.voxel_resolution)) ** 2
        p = np.asarray(p, dtype=np.float32)
        return any(float(np.sum((p - q) ** 2)) < r2 for q in u)

    def _nearest_free_escape(self, p, max_r=4):
        """transit_strict: escape point when the drone is boxed in (A* cannot expand).

        Searches Chebyshev shells outward (up to max_r voxels) for the nearest
        FREE voxel with at least one FREE 6-neighbor. Returns its center or None."""
        g = self.grid
        sget = g.state.get
        FREE = g.FREE
        ox, oy, oz = g.world_to_index(p)
        res = float(self.voxel_resolution)
        N6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
        for r in range(1, max_r + 1):
            best, bestd = None, 1e18
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        if max(abs(dx), abs(dy), abs(dz)) != r:
                            continue
                        idx = (ox + dx, oy + dy, oz + dz)
                        if sget(idx, 0) != FREE:
                            continue
                        if not any(sget((idx[0] + a, idx[1] + b, idx[2] + c), 0) == FREE for a, b, c in N6):
                            continue
                        dd = dx * dx + dy * dy + dz * dz
                        if dd < bestd:
                            bestd, best = dd, idx
            if best is not None:
                return np.array([(best[0] + 0.5) * res, (best[1] + 0.5) * res, (best[2] + 0.5) * res],
                                dtype=np.float32)
        return None

    def _interp_path_between(self, p0, p1):
        """Flight polyline p0->p1 for waypoint interpolation (list of float32[3]).

        Straight line if _segment_blocked is False, otherwise the A* path;
        falls back to [p0, p1] if A* fails."""
        p0 = np.asarray(p0, dtype=np.float32)
        p1 = np.asarray(p1, dtype=np.float32)
        if not self._segment_blocked(p0, p1):
            return [p0, p1]
        ap = self._astar_clear_path(p0, p1)
        if ap is not None:
            return ap[0]
        return [p0, p1]

    def _clear_transit_point(self, p):
        """Snap a transit point to clear space.

        If p is inside structure or enclosed (14-ray test, same as viewpoint
        clearance), search Chebyshev shells outward for the nearest clear voxel
        center in any direction; otherwise back off along drone->p. A point is
        clear if it is inside the bbox, not OCC and passes _is_clear_by_raycast.
        Returns None if nothing is found (caller flies to the real target)."""
        grid = self.grid
        p = np.asarray(p, dtype=np.float32)
        if grid is None:
            return p
        res = float(self.voxel_resolution)
        OCC = grid.OCCUPIED
        sget = grid.state.get
        bmin = self.gt_bbox_min
        bmax = self.gt_bbox_max
        # 14-ray enclosure test, same rc_clearance parameters as viewpoints
        rc_r = float(getattr(self, 'rc_clearance_radius', 0.0))
        rc_on = rc_r > 0 and int(getattr(self, 'rc_clearance_blocked_thresh', 0)) > 0
        ms = max(2, int(np.ceil(rc_r / res))) if rc_on else 0
        bt = int(getattr(self, 'rc_clearance_blocked_thresh', 8)) if rc_on else 0

        # Only the observed grid is used, never ground truth, to avoid scene priors.
        def occ(idx):
            return sget(idx) == OCC

        def inbb(q):
            if bmin is None or bmax is None:
                return True
            return bool((q[0] >= bmin[0]) and (q[1] >= bmin[1]) and (q[2] >= bmin[2])
                        and (q[0] <= bmax[0]) and (q[1] <= bmax[1]) and (q[2] <= bmax[2]))

        def clear(q, idx):
            if not inbb(q) or occ(idx):
                return False
            if rc_on and not _is_clear_by_raycast(q, grid, ms, bt):
                return False   # enclosed by structure
            return True

        idx0 = grid.world_to_index(p)
        if clear(p, idx0):
            return p                                    # already clear (common case)
        # shell search, radius <= wp_max_step/3 (in voxels), nearest first
        ox, oy, oz = idx0
        R = max(1, int(np.ceil((self._wp_max_step / 3.0) / res)))
        for r in range(1, R + 1):
            best, bestd = None, 1e18
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        if max(abs(dx), abs(dy), abs(dz)) != r:   # current shell only
                            continue
                        idx = (ox + dx, oy + dy, oz + dz)
                        q = np.array([(idx[0] + 0.5) * res, (idx[1] + 0.5) * res,
                                      (idx[2] + 0.5) * res], dtype=np.float32)
                        dd = dx * dx + dy * dy + dz * dz
                        if dd < bestd and clear(q, idx):
                            bestd, best = dd, q
            if best is not None:
                return best
        # fallback: back off along drone->p
        drone = np.asarray(self.drone_pose, dtype=np.float32)
        for frac in (0.75, 0.5, 0.25):
            q = drone + (p - drone) * frac
            if clear(q, grid.world_to_index(q)):
                return q
        return None   # no clear point; caller flies to the real target
