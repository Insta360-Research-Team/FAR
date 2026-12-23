"""fv_planning.py — frontier viewpoint planning (FrontierPlanMixin)

Two-layer viewpoint planning over the active boundary clusters (FUEL-style):

  global layer : a heading-continuity greedy order over ALL cluster centres
                 (_heading_order, cheap — no viewpoint sampling);
  local layer  : the first vp_refined_num clusters (or within
                 vp_refined_radius) are viewpoint-sampled
                 (_fv_cluster_viewpoints → sampling.generate_frontier_anchored),
                 scored by visible frontier cells (FUEL countVisibleCells with
                 panoramic rays, no yaw), and committed through a layered DP
                 that minimises total travel (_fv_refine_dp).

Failure mode: when no admissible viewpoint exists the tour is empty and
_fv_no_observable is raised (consumed by the termination test); a single-step
fallback (_fv_pick_target) flies one safe step toward the nearest cluster so
the next tick can re-sample after new terrain is revealed.

Reads self._frontier_voxel / sampling_gen / _vp_* / drone_pose /
visited_positions; uses GeometryMixin._pos_near_occ / _clear_transit_point via
self.  No __init__ of its own.
"""
import numpy as np
import rospy
from transit_geom import _is_clear_by_raycast


class FrontierPlanMixin:
    """Frontier viewpoint planning (mixin for PanoramicActiveReconNode)."""

    def _fv_pick_target(self):
        """Single-step fallback when _fv_build_viewpoint_tour finds no viewpoint.

        Returns one safe target toward the nearest active cluster without
        filling _fv_tour, so the next tick re-plans after new space is revealed.
        Target = cluster center xy with z raised to
        max(center_z + z_off_min, min_cruise_z) and kept above the bbox floor,
        then passed through _clear_transit_point. If no clear point is found the
        raised point is used as is."""
        fv = self._frontier_voxel
        if fv is None or self.drone_pose is None:
            return None
        clusters = list(fv._boundary_clusters)   # dormant voxels already excluded
        if not clusters:
            return None
        drone = np.asarray(self.drone_pose, dtype=np.float32)
        centers = [np.asarray(cl['center'], dtype=np.float32) for cl in clusters]
        # transit_strict: nearest first, skipping clusters whose target is known unreachable
        order = np.argsort([float(np.linalg.norm(c - drone)) for c in centers])
        for di in (order if self._transit_strict else order[:1]):
            c = centers[int(di)]
            # z floor
            zf = max(float(c[2]) + self._vp_z_off_min, self._gr_min_cruise_z)
            if self.gt_bbox_min is not None:
                zf = max(zf, float(self.gt_bbox_min[2]) + self.voxel_resolution)
            tgt = np.array([c[0], c[1], zf], dtype=np.float32)
            cleared = self._clear_transit_point(tgt)   # None if no clear point
            pick = cleared if cleared is not None else tgt
            if self._transit_strict and self._near_unreach(pick):
                continue
            return pick
        return None

    # ====================================================================
    #  frontier viewpoint tour
    # ====================================================================
    def _fv_build_viewpoint_tour(self):
        """Two-layer FUEL-style viewpoint tour.

        Global layer: heading-continuity order over all active cluster centers
        (no viewpoint sampling). Coarse stage: walk that order and sample
        viewpoints for up to vp_refined_num + vp_coarse_extra clusters that
        have admissible viewpoints; clusters without any accumulate novp counts.
        Fine stage: reorder candidates by their top viewpoint, keep the first
        vp_refined_num, and pick one viewpoint per cluster with a layered DP
        minimizing travel. Adjacent committed viewpoints closer than
        vp_min_spacing are dropped.

        Returns the committed viewpoint list [(x, y, z)]; returns [] and sets
        _fv_no_observable when no cluster has an admissible viewpoint."""
        fv = self._frontier_voxel
        self._fv_no_observable = False
        self._fv_viz_cands = []      # scored samples for the heat-map viz
        if fv is None or self.drone_pose is None:
            return []
        clusters = list(fv._boundary_clusters)   # dormant voxels already excluded
        if not clusters:
            self._fv_no_observable = True
            return []
        # Global layer (FUEL findGlobalTour): order cluster centers only; viewpoint sampling is
        # limited to the few clusters refined below.
        drone = np.asarray(self.drone_pose, dtype=np.float32)
        novp = self._fv_novp
        centers = [np.asarray(cl['center'], dtype=np.float32) for cl in clusters]
        order = self._heading_order(centers)             # global order over centers
        self._fv_global_tour = [centers[i] for i in order]  # viz
        # Coarse stage: sample viewpoints for the first K clusters along the global order that have
        # admissible viewpoints. Stop early beyond vp_refined_radius once at least 2 are found.
        # Clusters without viewpoints accumulate novp counts (dormant after dormant_novp_k).
        K = self._vp_refined_num + self._vp_coarse_extra
        cand = []   # [(top viewpoints, best viewpoint position)]
        for i in order:
            if len(cand) >= K:
                break
            dc = float(np.linalg.norm(centers[i] - drone))
            if dc > self._vp_refined_radius and len(cand) >= 2:
                break
            cl = clusters[i]
            vps = self._fv_cluster_viewpoints(cl)
            if vps:
                cand.append((vps[:self._vp_top_view_num],
                             np.asarray(vps[0]['position'], dtype=np.float32)))
                # heat-map samples are collected inside _fv_cluster_viewpoints
                for v in cl['cells']:        # reset novp counters
                    if v in novp:
                        del novp[v]
            elif self._dormant_novp_k > 0:
                # novp dormant: no admissible viewpoint for dormant_novp_k rounds (can resurrect)
                n_new = 0
                for v in cl['cells']:
                    c2 = novp.get(v, 0) + 1
                    novp[v] = c2
                    if c2 >= self._dormant_novp_k:
                        if v not in fv._tried_voxels:
                            fv._dormant_reason[v] = 'novp'   # diagnostic reason
                            n_new += 1
                        fv._tried_voxels.add(v)
                if n_new:
                    c = cl['center']
                    rospy.loginfo("[DIAG novp] f=%d c=(%.1f,%.1f,%.1f) n=%d retired=%d drone=(%.1f,%.1f,%.1f) %s",
                                  len(self.visited_positions or []), c[0], c[1], c[2], cl['n'], n_new,
                                  drone[0], drone[1], drone[2], getattr(self, '_fv_last_vp_stats', {}))
        if not cand:
            self._fv_no_observable = True   # nothing observable; handled by termination / fallback
            return []
        # Fine stage: reorder by each cluster's best viewpoint (center order can alternate between
        # inner and outer walls), then run the layered DP on the first vp_refined_num clusters.
        vp_order = self._heading_order([c[1] for c in cand])
        refined = [cand[j][0] for j in vp_order[:self._vp_refined_num]]
        seq = self._fv_refine_dp(drone, refined)   # one viewpoint per cluster
        # Drop committed viewpoints closer than vp_min_spacing to the previous one (one panorama
        # already covers both). Distance to the drone is handled by wp_min_step at dispatch.
        spaced = []
        for p in seq:
            p = np.asarray(p, dtype=np.float32)
            if spaced and float(np.linalg.norm(p - spaced[-1])) < self._vp_min_spacing:
                continue
            spaced.append(p)
        if not spaced and seq:           # keep at least one
            spaced = [np.asarray(seq[0], dtype=np.float32)]
        self._fv_committed = list(spaced)  # viz
        return [tuple(p.tolist()) for p in spaced]

    def _heading_order(self, positions):
        """Greedy order with heading continuity, starting at the drone.

        Cost = d_xy * (1 + dir_weight * (1 - cos(target dir, heading)) / 2)
        + z_weight * |dz|. The heading starts as last visited point -> drone and
        updates after each step, so the order avoids doubling back."""
        n = len(positions)
        if n <= 1:
            return list(range(n))
        cur = np.asarray(self.drone_pose, dtype=np.float32)[:2]
        # initial heading: last visited point -> drone (none without history: plain nearest neighbor)
        h = None
        if self.visited_positions:
            v = cur - np.asarray(self.visited_positions[-1], dtype=np.float32)[:2]
            nv = float(np.linalg.norm(v))
            if nv > 1e-3:
                h = v / nv
        w = self._vp_dir_weight
        wz = self._vp_z_weight
        curz = float(self.drone_pose[2])
        pos2 = [np.asarray(p, dtype=np.float32)[:2] for p in positions]
        posz = [float(p[2]) for p in positions]
        remaining = list(range(n))
        order = []
        while remaining:
            best_i, best_c = remaining[0], float('inf')
            for i in remaining:
                dv = pos2[i] - cur
                d = float(np.linalg.norm(dv))                  # horizontal distance
                if h is not None and d > 1e-3:
                    align = float(np.dot(dv / d, h))           # 1 = ahead, -1 = behind
                    base = d * (1.0 + w * (1.0 - align) * 0.5) # penalize targets behind
                else:
                    base = d
                c = base + wz * abs(posz[i] - curz)            # z penalty (as in EPIC)
                if c < best_c:
                    best_c, best_i = c, i
            nxt = pos2[best_i]
            dv = nxt - cur
            nd = float(np.linalg.norm(dv))
            if nd > 1e-3:
                h = dv / nd                                    # update heading
            cur = nxt
            curz = posz[best_i]
            order.append(best_i)
            remaining.remove(best_i)
        return order

    def _fv_count_visible(self, vp, cells):
        """Viewpoint visibility score (FUEL countVisibleCells, panoramic so no yaw).

        Counts frontier cells within vp_max_range whose ray from vp is not
        blocked by OCC. Large clusters are subsampled to vp_downsample_cap cells."""
        import far_backend
        if far_backend.use_cxx('visib') and hasattr(self.grid, '_cxx'):
            far_core = far_backend._import_far_core()
            arr = np.asarray([tuple(c) for c in cells], dtype=np.int64).reshape(-1, 3)
            return int(far_core.count_visible(
                self.grid._cxx, np.asarray(vp, dtype=np.float64), arr,
                float(self._vp_max_range), int(self._vp_downsample_cap)))
        g = self.grid
        res = g.resolution
        sget = g.state.get
        OCC = g.OCCUPIED
        vx, vy, vz = float(vp[0]) / res, float(vp[1]) / res, float(vp[2]) / res
        rng_vox = self._vp_max_range / res
        n_cells = len(cells)
        step = max(1, n_cells // max(1, self._vp_downsample_cap))
        vis = 0
        for ci in range(0, n_cells, step):
            cell = cells[ci]
            dx = (cell[0] + 0.5) - vx
            dy = (cell[1] + 0.5) - vy
            dz = (cell[2] + 0.5) - vz
            d = (dx * dx + dy * dy + dz * dz) ** 0.5
            if d > rng_vox or d < 1e-6:
                continue
            n = int(d)
            blocked = False
            for k in range(1, n):       # skip the endpoint (the frontier voxel itself)
                t = k / n
                ix = int(vx + dx * t)
                iy = int(vy + dy * t)
                iz = int(vz + dz * t)
                if sget((ix, iy, iz)) == OCC:
                    blocked = True
                    break
            if not blocked:
                vis += 1
        return vis

    def _fv_cluster_viewpoints(self, cl):
        """Sample viewpoints around a cluster, score and filter them.

        Candidates on concentric rings (sampling.generate_frontier_anchored)
        are scored with _fv_count_visible, then filtered by vp_min_visib, the
        14-ray clearance test and vp_min_occ_clear. Returns
        [{position, visib}] sorted by visib (descending); empty means no
        admissible viewpoint. Per-filter rejection counts go to _fv_last_vp_stats."""
        st = {}
        self._fv_last_vp_stats = st
        cands = self.sampling_gen.generate_frontier_anchored(
            [cl['center']], self.drone_pose, self.visited_positions,
            r_min=self._vp_r_min, r_max=self._vp_r_max,
            z_off_min=self._vp_z_off_min, z_off_max=self._vp_z_off_max,
            z_layers=self._vp_z_layers, rnum=self._vp_rnum, dphi_deg=self._vp_dphi_deg, stats=st,
            radii=self._vp_radii)
        if self._transit_strict and self._unreach_pts:   # skip targets A* already found unreachable
            n0 = len(cands)
            cands = [c for c in cands if not self._near_unreach(c['position'])]
            st['unreach'] = n0 - len(cands)
        if not cands:
            return []
        cells = cl['cells']
        # Enclosure test: the sampler only checks local freeness, so reject candidates enclosed by
        # OCC in many of 14 ray directions. Run after the visibility filter since it is costlier.
        rc_r = getattr(self, 'rc_clearance_radius', 0.0)
        rc_on = rc_r > 0 and getattr(self, 'rc_clearance_blocked_thresh', 0) > 0
        _ms = max(2, int(np.ceil(rc_r / self.voxel_resolution))) if rc_on else 0
        _bt = self.rc_clearance_blocked_thresh if rc_on else 0
        scored = []
        for c in cands:
            v = self._fv_count_visible(c['position'], cells)
            # every sample goes to the heat map, including rejected ones
            self._fv_viz_cands.append({'position': c['position'],
                                       'score': v, 'source': 'frontier_vp'})
            if v < self._vp_min_visib:
                st['visib'] = st.get('visib', 0) + 1
                continue
            if rc_on and not _is_clear_by_raycast(c['position'], self.grid, _ms, _bt):
                st['rc'] = st.get('rc', 0) + 1
                continue   # enclosed by structure
            if self._pos_near_occ(c['position'], self._vp_min_occ_clear):
                st['occclr'] = st.get('occclr', 0) + 1
                continue   # OCC within vp_min_occ_clear voxels
            # rank by visib only
            scored.append({'position': c['position'], 'visib': v})
        scored.sort(key=lambda x: x['visib'], reverse=True)
        return scored

    def _fv_refine_dp(self, start, layers):
        """Layered DP (FUEL refineLocalTour, no yaw): pick one viewpoint per layer (cluster) from start
        to minimize total cost. layers = [[vp, ...], ...] in tour order. Returns chosen positions."""
        if not layers:
            return []
        wz = self._vp_z_weight
        def _c3(a, b):  # cost = d_xy + wz * |dz|
            return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5) + wz * abs(float(a[2] - b[2]))
        prev_cost = None
        prev_pts = None
        chosen_back = []     # backpointers per layer
        for li, layer in enumerate(layers):
            pts = [np.asarray(vp['position'], dtype=np.float32) for vp in layer]
            if li == 0:
                cost = [_c3(p, start) for p in pts]
                back = [-1] * len(pts)
            else:
                cost = []
                back = []
                for p in pts:
                    best_k, best_c = -1, float('inf')
                    for k, pp in enumerate(prev_pts):
                        c = prev_cost[k] + _c3(p, pp)
                        if c < best_c:
                            best_c, best_k = c, k
                    cost.append(best_c)
                    back.append(best_k)
            chosen_back.append(back)
            prev_cost, prev_pts = cost, pts
        # backtrack from the cheapest last-layer node
        j = int(np.argmin(prev_cost))
        seq_idx = [0] * len(layers)
        for li in range(len(layers) - 1, -1, -1):
            seq_idx[li] = j
            j = chosen_back[li][j]
        return [np.asarray(layers[li][seq_idx[li]]['position'], dtype=np.float32)
                for li in range(len(layers))]
