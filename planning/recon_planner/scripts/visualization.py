"""RViz visualization and evaluation dumps (mixin for PanoramicActiveReconNode).

Publishes the waypoint (with WP-id handshake), overlay text, voxel map layers,
frontier markers and trajectory markers, and writes metrics CSV / final npz dumps.
"""
import time
import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2
from geometry_msgs.msg import PointStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header, ColorRGBA

try:
    from jsk_rviz_plugins.msg import OverlayText
    _HAS_OVERLAY = True
except ImportError:
    _HAS_OVERLAY = False


def make_pointcloud(points_xyz, frame_id, stamp, intensities=None):
    """Convert an (N, 3) array to PointCloud2; with intensities (N,) the cloud is XYZI."""
    points_xyz = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    header = Header(stamp=stamp, frame_id=frame_id)
    if intensities is None:
        return point_cloud2.create_cloud_xyz32(header, points_xyz.tolist())
    intensities = np.asarray(intensities, dtype=np.float32).reshape(-1, 1)
    pts = np.concatenate([points_xyz, intensities], axis=1).tolist()
    from sensor_msgs.msg import PointField
    fields = [
        PointField('x', 0, PointField.FLOAT32, 1),
        PointField('y', 4, PointField.FLOAT32, 1),
        PointField('z', 8, PointField.FLOAT32, 1),
        PointField('intensity', 12, PointField.FLOAT32, 1),
    ]
    return point_cloud2.create_cloud(header, fields, pts)


def _catmull_rom_seg(p0, p1, p2, p3, n, alpha):
    """Centripetal Catmull-Rom segment p1->p2 (Barry-Goldman recursion).

    Returns (n+1, 3) samples including both ends. Knot spacing |d|**alpha avoids
    cusps and overshoot; a 1e-6 floor keeps denominators positive."""
    def _knot(ti, pi, pj):
        d = float(np.linalg.norm(np.asarray(pj, dtype=np.float64) - np.asarray(pi, dtype=np.float64)))
        return ti + max(d, 1e-6) ** alpha
    t0 = 0.0
    t1 = _knot(t0, p0, p1)
    t2 = _knot(t1, p1, p2)
    t3 = _knot(t2, p2, p3)
    t = np.linspace(t1, t2, n + 1).reshape(-1, 1)
    a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
    a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
    a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
    b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
    b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
    return (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2


def catmull_rom_chain(points, n_per_seg=12, alpha=0.5):
    """Smooth polyline through all control points (centripetal Catmull-Rom).

    points: (N, 3) ENU metres; returns (M, 3) float32, M ~ (N-1)*n_per_seg+1.
    Reflected virtual end points make the curve pass through the first and last
    points. N<2 is returned as-is; N==2 gives a straight line. Used for display only."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(P)
    if n < 2:
        return P.astype(np.float32)
    if n == 2:
        t = np.linspace(0.0, 1.0, n_per_seg + 1).reshape(-1, 1)
        return ((1.0 - t) * P[0] + t * P[1]).astype(np.float32)
    p_first = 2.0 * P[0] - P[1]
    p_last = 2.0 * P[-1] - P[-2]
    Q = np.vstack([p_first[None, :], P, p_last[None, :]])          # (n+2, 3) with virtual end points
    segs = []
    for i in range(1, n):                                          # segment P[i-1] -> P[i]
        seg = _catmull_rom_seg(Q[i - 1], Q[i], Q[i + 1], Q[i + 2], n_per_seg, alpha)
        segs.append(seg[:-1] if i < n - 1 else seg)                # drop the last sample to avoid duplicating the next segment start
    return np.vstack(segs).astype(np.float32)


class VisualizationMixin:
    """RViz publishing methods, mixed into PanoramicActiveReconNode."""

    def _publish_waypoint(self, target, is_tour_head=False, is_transit=False, is_fallback=False, is_global=False, is_interp=False):
        # WP-id handshake: each new target (>1 m from the pending one, or none pending)
        # gets a monotonically increasing wp_id; resends of the same target reuse it.
        # The id travels in the /way_point frame_id ("wpid=N") through the controller to
        # the capture bridge, which captures once per id and echoes it on /par/wp_captured.
        # Only then does the node record the viewpoint and advance the tour.
        t = np.asarray(target, dtype=np.float32)
        if getattr(self, '_arrival_driven', False):
            last = getattr(self, '_pending_wp_pos', None)
            if self._pending_wp_id is None or last is None or float(np.linalg.norm(t - last)) > 1.0:
                self._wp_id_counter += 1
                self._pending_wp_id = self._wp_id_counter
                self._pending_wp_pos = t
                self._pending_is_tour_head = bool(is_tour_head)
                self._pending_is_transit = bool(is_transit)
                self._pending_is_fallback = bool(is_fallback)
                self._pending_is_global = bool(is_global)
                self._pending_is_interp = bool(is_interp)
                # [LOOP] timing log: first publish of each wp_id
                try:
                    rospy.loginfo("[LOOP] ev=pub id=%d t=%.3f kind=%s", self._pending_wp_id, time.time(),
                                  'interp' if is_interp else 'transit' if is_transit else
                                  'fallback' if is_fallback else 'tour' if is_tour_head else 'other')
                except Exception:
                    pass
            wp_id = self._pending_wp_id
        else:
            wp_id = 0
        msg = PointStamped()
        msg.header.stamp = rospy.Time.now()
        if is_interp:
            msg.header.frame_id = "%s|wpid=%d|interp=1" % (self.world_frame, wp_id)
        else:
            msg.header.frame_id = "%s|wpid=%d" % (self.world_frame, wp_id)
        msg.point.x, msg.point.y, msg.point.z = float(t[0]), float(t[1]), float(t[2])
        self.way_pub.publish(msg)

    def _publish_overlay(self, plan_stats=None, plan_dt=None, best=None):
        """Publish key planner statistics as an RViz OverlayText."""
        if self.overlay_pub is None or not _HAS_OVERLAY:
            return
        runtime_s = time.time() - self._t_start
        runtime_str = f"{int(runtime_s // 60):d}:{int(runtime_s % 60):02d}"
        # Freeze the displayed runtime once exploration is done.
        if self.exploration_done and self.done_runtime_str is None:
            self.done_runtime_str = runtime_str
        if self.exploration_done and self.done_runtime_str is not None:
            runtime_str = self.done_runtime_str + " [LOCKED]"
        observed = self.grid.num_occupied
        gt_count = len(self.gt_occupied_idx_set) if self.gt_occupied_idx_set else 0
        cov_str = (f"{100.0 * observed / max(gt_count, 1):.1f}%"
                   if gt_count > 100 else "n/a")
        n_visited = len(self.visited_positions)
        peak = getattr(self, 'peak_score', 0.0)
        plan_time_str = (f"{plan_dt:.2f}s" if plan_dt is not None
                         else f"{self._last_plan_time_sec:.2f}s")
        if plan_dt is not None:
            self._last_plan_time_sec = float(plan_dt)
        best_str = "n/a"
        best_src = "n/a"
        if best is not None and isinstance(best, dict):
            p = best.get('position')
            if p is not None and len(p) >= 3:
                best_str = f"({p[0]:+.1f},{p[1]:+.1f},{p[2]:+.1f})"
            best_src = best.get('source', 'n/a')
        done_marker = "  [DONE]" if self.exploration_done else ""
        if self.plan_dt_count > 0:
            avg_plan_time_ms = 1000.0 * self.plan_dt_sum / self.plan_dt_count
            avg_plan_time_str = f"{avg_plan_time_ms:.0f}ms"
        else:
            avg_plan_time_str = "n/a"
        # Per-stage planning time breakdown.
        t_samp = (plan_stats.get('t_sampling', 0.0) * 1000) if plan_stats else 0
        t_fil = (plan_stats.get('t_filter', 0.0) * 1000) if plan_stats else 0
        t_sco = (plan_stats.get('t_scoring', 0.0) * 1000) if plan_stats else 0
        t_pos = (plan_stats.get('t_post', 0.0) * 1000) if plan_stats else 0
        prof_str = (f"samp={t_samp:.0f} fil={t_fil:.0f} "
                    f"sco={t_sco:.0f} post={t_pos:.0f} ms"
                    if plan_stats else "n/a")
        # Path length from the flown trajectory (path_history), consistent with metrics.
        # Summing waypoint gaps would miss transit and intermediate points.
        total_path_len = self._actual_path_len()

        if getattr(self, '_frontier_only', False):
            # frontier_only overlay: step timings, WP counts by type, active /
            # dormant (blue) / scatter (red) frontier voxels, and planner state.
            fv = self._frontier_voxel
            n_active_cl = len(fv._boundary_clusters) if fv is not None else 0
            n_active_vox = int(getattr(fv, '_cur_active', 0)) if fv is not None else 0
            n_peak = int(getattr(fv, '_active_peak', 0)) if fv is not None else 0
            n_blue = len(getattr(fv, '_tried_voxels', ())) if fv is not None else 0
            n_red = len(getattr(fv, '_unclustered', ())) if fv is not None else 0
            # Dormant voxel counts by retirement reason.
            dcnt = fv.dormant_counts() if fv is not None and hasattr(fv, 'dormant_counts') else {}
            d_prox = dcnt.get('prox', 0); d_invis = dcnt.get('invis', 0)
            d_novp = dcnt.get('novp', 0); d_unrsv = dcnt.get('unrsv', 0)
            d_win = dcnt.get('win', 0)
            pend = self._pending_wp_id if self._pending_wp_id is not None else '-'
            fo_state = getattr(self, '_fo_state', '-')
            n_vp = getattr(self, '_wp_n_viewpoint', 0)
            n_fb = getattr(self, '_wp_n_fallback', 0)
            n_tr = getattr(self, '_wp_n_transit', 0)
            n_ip = getattr(self, '_wp_n_interp', 0)   # interpolated WPs (do not trigger planning)
            # Cumulative OCC reverts: miss = cleared by see-through rays, prune = isolated voxel removed.
            g_rm = int(getattr(self.grid, '_n_revert_miss', 0))
            g_rp = int(getattr(self.grid, '_n_revert_prune', 0))
            text = (
                f"FAR frontier{done_marker}    total_runtime={runtime_str}\n"
                f"observed={observed:,}vox  path={total_path_len:.0f}m\n"
                f"WP total={n_visited}   viewpoint={n_vp}  fallback={n_fb}  transit={n_tr}  interp={n_ip}   (precap: bridge)\n"
                f"frontier: active={n_active_cl}cl/{n_active_vox}vox (peak {n_peak})"
                f"  dormant(blue)={n_blue}  scatter(red)={n_red}\n"
                f"dormant by: prox={d_prox} invis={d_invis} novp={d_novp} unrsv={d_unrsv} win={d_win}\n"
                f"OCC revert: miss={g_rm} prune={g_rp}\n"
                f"step timings(ms): integrate={self._t_integrate_ms:.0f} prune={self._t_prune_ms:.0f} "
                f"fvox.update={self._fo_t_update_ms:.0f} tourbuild={self._t_tourbuild_ms:.0f} "
                f"dispatch/A*={self._t_dispatch_ms:.0f}\n"
                f"    manage={self._fo_t_manage_ms:.0f} publish={self._t_publish_ms:.0f} "
                f"plan_total={self._fo_t_total_ms:.0f}\n"
                f"plan #{self.n_replan_called}  avg={avg_plan_time_str}"
                f"   state={fo_state}  pending_wp={pend}"
            )
        else:
            text = (
                f"FAR{done_marker}  runtime={runtime_str}\n"
                f"plan #{self.n_replan_called}: {plan_time_str}  avg={avg_plan_time_str}\n"
                f"observed={observed:,}  WP N={n_visited}  path={total_path_len:.0f}m\n"
                f"profile: {prof_str}\n"
                f"best={best_str} src={best_src}"
            )
        msg = OverlayText()
        msg.action = OverlayText.ADD
        msg.left = 10
        msg.top = 10
        msg.width = 580
        msg.height = 285
        msg.text_size = 12.0
        msg.line_width = 2
        msg.font = "DejaVu Sans Mono"
        msg.text = text
        msg.fg_color = ColorRGBA(0.95, 0.95, 0.95, 1.0)
        msg.bg_color = ColorRGBA(0.0, 0.0, 0.0, 0.55)
        try:
            self.overlay_pub.publish(msg)
        except Exception:
            pass

    def _publish_map_viz(self, _evt=None):
        """Publish the heavy voxel-map layers (occ, three-state, unobserved) on their own timer.

        Runs outside the planning thread so map refresh does not block planning.
        Reads snapshots of occ_keys / distinct / exhausted only (GIL-protected).
        After exploration is done the markers are published once (the map is frozen),
        but this callback keeps driving _maybe_dump_final, which may defer until the
        last in-flight WP is recorded."""
        if getattr(self, 'exploration_done', False):
            if getattr(self, '_map_viz_done_published', False):
                # Final markers already sent: only keep retrying the final dump.
                try:
                    _occ = list(self.grid.occ_keys)
                    if _occ:
                        self._maybe_dump_final(_occ, self.grid.distinct_count,
                                               getattr(self, 'pn_target_distinct', 2))
                except Exception as e:
                    rospy.logwarn_throttle(5.0, "[PAR] done-dump retry err: %s", e)
                return
            self._map_viz_done_published = True
        try:
            stamp = rospy.Time.now()
            observed_occ_list = list(self.grid.occ_keys)        # atomic snapshot
            if not observed_occ_list:
                return
            target_d = getattr(self, 'pn_target_distinct', 2)
            distinct_cache = self.grid.distinct_count
            exhausted = getattr(self.grid, 'exhausted', set())
            res = self.grid.resolution

            occ_list = observed_occ_list
            if len(occ_list) > self.viz_max_voxels:
                stride = max(1, len(occ_list) // self.viz_max_voxels)
                occ_list = occ_list[::stride]
            # Voxel centre = (idx + 0.5) * res
            occ_arr = np.asarray(occ_list, dtype=np.float32)
            centers = (occ_arr + 0.5) * res                     # (N,3)
            self.occ_pub.publish(make_pointcloud(centers, self.world_frame, stamp))
            # Display only: exhausted voxels (dropped by view_budget) are shown yellow on their own
            # topic; voxel_status shows green (satisfied) / red (pending).
            rest_idx = [idx for idx in occ_list if idx not in exhausted]
            yellow_idx = [idx for idx in occ_list if idx in exhausted]
            if rest_idx:
                rest_centers = (np.asarray(rest_idx, dtype=np.float32) + 0.5) * res
                inten = np.fromiter(
                    (1.0 if distinct_cache.get(idx, 0) >= target_d else 0.0 for idx in rest_idx),
                    dtype=np.float32, count=len(rest_idx))
                self.voxel_status_pub.publish(
                    make_pointcloud(rest_centers, self.world_frame, stamp, intensities=inten))
            yellow_centers = ((np.asarray(yellow_idx, dtype=np.float32) + 0.5) * res
                              if yellow_idx else np.zeros((0, 3), dtype=np.float32))
            if hasattr(self, 'exhausted_pub'):
                self.exhausted_pub.publish(make_pointcloud(yellow_centers, self.world_frame, stamp))
            rospy.loginfo_throttle(5.0,
                "[PAR-VOXEL] green(satisfied)=%d red(pursuing)=%d yellow(view_budget)=%d / shown=%d (actual occ=%d)"
                % (int((inten >= 1.0).sum()) if rest_idx else 0,
                   int((inten == 0.0).sum()) if rest_idx else 0,
                   len(yellow_idx), len(occ_list), len(observed_occ_list)))

            # Unobserved occupied = GT - observed
            if self.gt_occupied_idx_set is not None:
                unexp_idx_list = list(self.gt_occupied_idx_set - set(observed_occ_list))
                if len(unexp_idx_list) > self.viz_max_voxels:
                    stride = max(1, len(unexp_idx_list) // self.viz_max_voxels)
                    unexp_idx_list = unexp_idx_list[::stride]
                if unexp_idx_list:
                    unexp_centers = (np.asarray(unexp_idx_list, dtype=np.float32) + 0.5) * res
                    self.unexp_pub.publish(make_pointcloud(unexp_centers, self.world_frame, stamp))

            # Three-state diagnostic: FREE voxels and UNKNOWN voxels (in bbox but not in state),
            # to check whether structure interiors are wrongly marked FREE.
            if getattr(self, '_free_unknown_viz', False):
                FREE = self.grid.FREE
                state = self.grid.state
                free_idx = [k for k, v in list(state.items()) if v == FREE]
                if len(free_idx) > self.viz_max_voxels:
                    free_idx = free_idx[::max(1, len(free_idx) // self.viz_max_voxels)]
                free_centers = ((np.asarray(free_idx, dtype=np.float32) + 0.5) * res
                                if free_idx else np.zeros((0, 3), dtype=np.float32))
                self.free_pub.publish(make_pointcloud(free_centers, self.world_frame, stamp))
                # UNKNOWN = all bbox voxels minus known ones. The bbox is shrunk by a margin
                # because its outer shell is always UNKNOWN (display only).
                if self.gt_bbox_min is not None and self.gt_bbox_max is not None:
                    mg = float(getattr(self, '_unknown_viz_margin', 0.0))
                    bmin = self.gt_bbox_min + mg; bmax = self.gt_bbox_max - mg
                    r0 = (int(np.floor(bmin[0] / res)), int(np.floor(bmin[1] / res)),
                          int(np.floor(bmin[2] / res)))
                    r1 = (int(np.ceil(bmax[0] / res)), int(np.ceil(bmax[1] / res)),
                          int(np.ceil(bmax[2] / res)))
                    known = set(state.keys())
                    unk = [(ix, iy, iz)
                           for ix in range(r0[0], r1[0])
                           for iy in range(r0[1], r1[1])
                           for iz in range(r0[2], r1[2])
                           if (ix, iy, iz) not in known]
                    if len(unk) > self.viz_max_voxels:
                        unk = unk[::max(1, len(unk) // self.viz_max_voxels)]
                    unk_centers = ((np.asarray(unk, dtype=np.float32) + 0.5) * res
                                   if unk else np.zeros((0, 3), dtype=np.float32))
                    self.unknown_pub.publish(make_pointcloud(unk_centers, self.world_frame, stamp))

            # Lightweight markers and bbox refresh at the same rate as the voxel layers.
            self._publish_nbv_path(stamp)
            self._publish_bbox_viz(stamp)
            # Coverage vs path-length time series (off by default).
            self._log_metrics(observed_occ_list, distinct_cache, target_d)
        except Exception as e:
            rospy.logwarn_throttle(5.0, "[PAR] _publish_map_viz err: %s", e)

    def _actual_path_len(self):
        """Length (m) of the flown trajectory, summed over path_history (odom deduplicated at 1 m).

        Used for metrics instead of the WP sequence so runs without planned WPs stay comparable."""
        ph = getattr(self, 'path_history', None)
        if not ph:
            return 0.0
        total = 0.0
        for i in range(1, len(ph)):
            total += float(np.linalg.norm(np.asarray(ph[i]) - np.asarray(ph[i - 1])))
        return total

    def _log_metrics(self, observed_occ_list, distinct_cache, target_d):
        """Append a (true coverage, path length) row to metrics_csv.

        true_cov = |GT shell & {distinct >= target}| / |GT shell|, where the GT shell is a
        pre-voxelised shell (idx + res) or a surface point cloud voxelised at the map
        resolution by the node. Unvisited GT voxels count against coverage: this is a
        progress signal, not the official score (scripts/eval_coverage.py scores the run
        from its cloud dump). O(|GT|), runs in the viz thread, never in plan_cb.
        Off by default.
        """
        gt = self._scene_gt_shell
        # Periodic occupancy dump (idx npz) for coordinate checks.
        if self._obs_dump_file:
            try:
                arr = np.asarray(observed_occ_list, dtype=np.int32)
                np.savez(self._obs_dump_file, idx=arr)
            except Exception:
                pass
        if not self._metrics_csv_path:
            return
        # Observation quality statistic: share of OCC seen from >=2 views >30 deg apart.
        _gobs = float(self.grid.good_obs_pct())
        if gt is None:
            # No GT: record path only and dump final voxels for offline rescoring; GT columns are 0.
            row = "%.2f,%d,%.2f,%d,%d,0,0,0,0,0,0,0,%.4f\n" % (
                time.time() - self._metrics_t0, len(self.visited_positions),
                self._actual_path_len(), int(getattr(self.grid, '_scan_seq', 0)),
                len(observed_occ_list), _gobs)
            mode = 'a' if self._metrics_header_written else 'w'
            with open(self._metrics_csv_path, mode) as f:
                if not self._metrics_header_written:
                    f.write("t_rel,wp,path_len_m,capture_seq,n_occ,green,green_in_gt,obs_in_gt,true_cov,cov_obs,n_gt,err_rate,good_obs\n")
                    self._metrics_header_written = True
                f.write(row)
            self._maybe_dump_final(observed_occ_list, distinct_cache, target_d)
            return
        occ_set = set(observed_occ_list)
        green_in_gt = 0   # GT voxels with distinct >= target
        obs_in_gt = 0     # GT voxels observed at all
        for idx in gt:
            if idx in occ_set:
                obs_in_gt += 1
                if distinct_cache.get(idx, 0) >= target_d:
                    green_in_gt += 1
        n_gt = float(max(1, len(gt)))
        true_cov = green_in_gt / n_gt
        cov_obs = obs_in_gt / n_gt
        green_total = sum(1 for idx in observed_occ_list if distinct_cache.get(idx, 0) >= target_d)
        # Error rate = satisfied voxels outside GT / |GT|
        err_rate = (green_total - green_in_gt) / n_gt
        row = "%.2f,%d,%.2f,%d,%d,%d,%d,%d,%.4f,%.4f,%d,%.4f,%.4f\n" % (
            time.time() - self._metrics_t0,
            len(self.visited_positions),
            self._actual_path_len(),
            int(getattr(self.grid, '_scan_seq', 0)),
            len(observed_occ_list),
            green_total,
            green_in_gt,
            obs_in_gt,
            true_cov,
            cov_obs,
            len(gt),
            err_rate,
            _gobs)
        mode = 'a' if self._metrics_header_written else 'w'
        with open(self._metrics_csv_path, mode) as f:
            if not self._metrics_header_written:
                f.write("t_rel,wp,path_len_m,capture_seq,n_occ,green,green_in_gt,obs_in_gt,true_cov,cov_obs,n_gt,err_rate,good_obs\n")
                self._metrics_header_written = True
            f.write(row)
        # Final voxel dump on completion, plus periodic overwrites, for offline rescoring.
        self._maybe_dump_final(observed_occ_list, distinct_cache, target_d)

    def _maybe_dump_final(self, observed_occ_list, distinct_cache, target_d):
        """Dump global voxels to ~final_dump_file (npz: occ and satisfied set, voxel indices).

        Written once on exploration_done and every 40 calls before that (in case the run is
        killed). Allows offline coverage/error computation against any GT."""
        fp = getattr(self, '_final_dump_file', '')
        if not fp:
            return
        self._final_dump_n = getattr(self, '_final_dump_n', 0) + 1
        done = bool(getattr(self, 'exploration_done', False))
        # Periodic overwrites only before done; after done exactly one dump is written, so the
        # final map is never replaced by a later one.
        # At done the last WP may still be in flight; its arrival is recorded later in plan_cb.
        # Wait until _pending_wp_id clears, up to 30 ticks, then dump anyway.
        if done and not getattr(self, '_final_dumped', False) and getattr(self, '_pending_wp_id', None) is not None:
            self._done_dump_defer = getattr(self, '_done_dump_defer', 0) + 1
            if self._done_dump_defer <= 30:
                return
        if not ((done and not getattr(self, '_final_dumped', False))
                or (not done and self._final_dump_n % 40 == 0)):
            return
        try:
            occ = np.asarray(observed_occ_list, dtype=np.int32)
            sat = np.asarray([idx for idx in observed_occ_list if distinct_cache.get(idx, 0) >= target_d],
                             dtype=np.int32).reshape(-1, 3)
            # Observation quality statistic (not used by planning).
            _gobs = float(self.grid.good_obs_pct())
            _nge2 = int(getattr(self.grid, '_n_obs_ge2', 0))
            np.savez(fp, occ=occ, satisfied=sat, res=np.float64(self.grid.resolution),
                     done=np.int32(1 if done else 0),
                     good_obs_pct=np.float64(_gobs), n_obs_ge2=np.int32(_nge2),
                     obs_hist=self.grid.obs_hist())
            if done:
                self._final_dumped = True
                rospy.loginfo("[PAR] eval: final global voxels dumped (occ=%d satisfied=%d well-observed ≥2 views=%d=%.1f%%) -> %s",
                              len(occ), len(sat), _nge2, _gobs, fp)
        except Exception:
            pass
        # On completion also save dormant voxels with reasons, and FREE voxels, for diagnosis.
        if done and not getattr(self, '_dormant_dumped', False) and fp.endswith('.npz'):
            try:
                fv = self._frontier_voxel
                tv = list(fv._tried_voxels) if fv is not None else []
                rs = [fv._dormant_reason.get(v, '?') for v in tv]
                g = self.grid
                free = [v for v, s in list(g.state.items()) if s == g.FREE]
                np.savez(fp[:-4] + '_dormant.npz', idx=np.asarray(tv, dtype=np.int32).reshape(-1, 3),
                         reason=np.asarray(rs, dtype='U8'), free=np.asarray(free, dtype=np.int32).reshape(-1, 3),
                         res=np.float64(g.resolution))
                self._dormant_dumped = True
            except Exception as e:
                rospy.logwarn("[PAR] dormant dump err: %s", e)
        # Dense accumulated point cloud (ENU metres), saved once on completion.
        cfp = getattr(self, '_cloud_dump_file', '')
        if cfp and done and not getattr(self, '_cloud_saved', False):
            try:
                chunks = getattr(self, '_accum_chunks', None)
                if chunks:
                    r = self._cloud_accum_res
                    # Deduplicate across all per-frame chunks at dump time.
                    uniq = np.unique(np.vstack(chunks), axis=0)
                    pts = (uniq.astype(np.float32) + 0.5) * r
                    np.savez(cfp, points=pts, accum_res=np.float64(r))
                    self._cloud_saved = True
                    rospy.loginfo("[PAR] eval: dense accumulated cloud dumped (%d pts @%.2fm) -> %s", len(pts), r, cfp)
            except Exception as e:
                rospy.logwarn("[PAR] cloud dump err: %s", e)
        # Trajectory dump: viewpoint poses (ENU m), cumulative path, sensor metadata.
        tfp = getattr(self, '_traj_dump_file', '')
        if tfp and done and not getattr(self, '_traj_saved', False):
            try:
                vp = getattr(self, 'visited_positions', None)
                if vp:
                    poses = np.asarray(vp, dtype=np.float32).reshape(-1, 3)   # (K, 3) ENU m, viewpoints in visit order, excluding take-off
                    seg = np.linalg.norm(np.diff(poses, axis=0), axis=1) if len(poses) > 1 else np.zeros(0)
                    cum = np.concatenate([[0.0], np.cumsum(seg)]).astype(np.float32)  # (K,) cumulative path between viewpoints
                    # Add the take-off leg (spawn -> first viewpoint).
                    # total_path_m = take-off leg + inter-viewpoint path. poses/cum hold viewpoints only
                    # (N = len(poses)); evaluation reads total_path_m.
                    start = getattr(self, '_spawn_pose', None)
                    if start is None:
                        ph = getattr(self, 'path_history', None)
                        start = np.asarray(ph[0], dtype=np.float32) if ph else poses[0].copy()
                    start = np.asarray(start, dtype=np.float32).reshape(3)
                    takeoff = float(np.linalg.norm(poses[0] - start)) if len(poses) else 0.0
                    total_path = takeoff + (float(cum[-1]) if len(cum) else 0.0)
                    np.savez(tfp, poses=poses, cum_path=cum,
                             start_pose=start, total_path_m=np.float32(total_path),
                             takeoff_leg_m=np.float32(takeoff),
                             sensor_range_m=np.float32(getattr(self, '_vp_max_range', 100.0)),
                             sensor_fov=np.str_('omnidirectional_360x180_equirect'),
                             frame=np.str_('world_ENU_meters'))
                    self._traj_saved = True
                    rospy.loginfo("[PAR] eval: trajectory dumped (%d viewpoints, total path %.0fm = first leg %.0fm + between viewpoints %.0fm) -> %s",
                                  len(poses), total_path, takeoff, float(cum[-1]) if len(cum) else 0.0, tfp)
            except Exception as e:
                rospy.logwarn("[PAR] traj dump err: %s", e)

    def _publish_viz(self, all_cands, best):
        # Called from plan_cb: cache the latest result; the 2 Hz timer publishes it.
        self._viz_best = best
        self._viz_all_cands = all_cands

    def _publish_nbv_path(self, stamp):
        """Publish selected NBV, visited viewpoints with labels, and path markers (2 Hz timer)."""
        best = getattr(self, '_viz_best', None)
        all_cands = getattr(self, '_viz_all_cands', None)
        # Sampling candidates and score heat map from the cached plan.
        if all_cands:
            samp_pts = [c['position'] for c in all_cands if c['source'] == 'sampling']
            if samp_pts:
                self.sc_pub.publish(make_pointcloud(np.asarray(samp_pts), self.world_frame, stamp))
            pts = np.asarray([c['position'] for c in all_cands], dtype=np.float32)
            scores = np.asarray([c.get('score', 0.0) for c in all_cands], dtype=np.float32)
            self.scored_pub.publish(make_pointcloud(pts, self.world_frame, stamp, intensities=scores))
        # Selected NBV (orange sphere)
        ma = MarkerArray()
        if best is not None:
            m = Marker()
            m.header.frame_id = self.world_frame
            m.header.stamp = stamp
            m.ns = "selected"
            m.id = 0
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(best['position'][0])
            m.pose.position.y = float(best['position'][1])
            m.pose.position.z = float(best['position'][2])
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 3.0 * self.viz_marker_scale
            m.color = ColorRGBA(1.0, 0.5, 0.0, 0.9)  # orange
            ma.markers.append(m)
        self.sel_pub.publish(ma)

        # Visited viewpoints with index labels
        vma = MarkerArray()
        m_clear = Marker()
        m_clear.action = Marker.DELETEALL
        m_clear.ns = "visited_waypoints"
        vma.markers.append(m_clear)
        m_clear_text = Marker()
        m_clear_text.action = Marker.DELETEALL
        m_clear_text.ns = "visited_waypoints_text"
        vma.markers.append(m_clear_text)
        for i, p in enumerate(self.visited_positions):
            m_vp = Marker()
            m_vp.header.frame_id = self.world_frame
            m_vp.header.stamp = stamp
            m_vp.ns = "visited_waypoints"
            m_vp.id = i + 1
            m_vp.type = Marker.SPHERE
            m_vp.action = Marker.ADD
            m_vp.pose.position.x = float(p[0])
            m_vp.pose.position.y = float(p[1])
            m_vp.pose.position.z = float(p[2])
            m_vp.pose.orientation.w = 1.0
            m_vp.scale.x = m_vp.scale.y = m_vp.scale.z = 2.4 * self.viz_marker_scale
            # Colour by type: transit = green, global guidance = small red, interp = small yellow,
            # local viewpoint = blue.
            if i in getattr(self, '_transit_wp_idx', ()):
                m_vp.color = ColorRGBA(0.10, 0.85, 0.20, 0.9)
            elif i in getattr(self, '_global_wp_idx', ()):
                m_vp.color = ColorRGBA(0.95, 0.10, 0.10, 0.95)
                m_vp.scale.x = m_vp.scale.y = m_vp.scale.z = 1.5 * self.viz_marker_scale
            elif i in getattr(self, '_interp_wp_idx', ()):
                m_vp.color = ColorRGBA(0.95, 0.75, 0.10, 0.9)
                m_vp.scale.x = m_vp.scale.y = m_vp.scale.z = 1.2 * self.viz_marker_scale
            else:
                m_vp.color = ColorRGBA(0.10, 0.40, 1.00, 0.9)
            vma.markers.append(m_vp)
            # Index label above the sphere
            mt = Marker()
            mt.header.frame_id = self.world_frame
            mt.header.stamp = stamp
            mt.ns = "visited_waypoints_text"
            mt.id = i + 1
            mt.type = Marker.TEXT_VIEW_FACING
            mt.action = Marker.ADD
            mt.pose.position.x = float(p[0])
            mt.pose.position.y = float(p[1])
            mt.pose.position.z = float(p[2]) + 2.8 * self.viz_marker_scale
            mt.pose.orientation.w = 1.0
            mt.scale.z = 2.4 * self.viz_marker_scale
            mt.text = str(i + 1)
            mt.color = ColorRGBA(1.0, 1.0, 1.0, 0.95)
            vma.markers.append(mt)
        self.visited_pub.publish(vma)

        # Flown path as 3D cylinders
        self._publish_path_history_tube(stamp)

        # Smoothed waypoint curve
        self._publish_wp_curve(stamp)

    def _publish_wp_curve(self, stamp):
        """Publish visited_positions as a smoothed Catmull-Rom LINE_STRIP on /recon_planner/wp_curve.

        Display only: the curve does not represent the real trajectory. Colour goes from dark
        red (oldest) to bright pink (newest), with spheres at both ends."""
        ma = MarkerArray()
        clr = Marker()
        clr.action = Marker.DELETEALL
        clr.ns = 'wp_curve'
        ma.markers.append(clr)
        pts = getattr(self, 'visited_positions', None)
        if pts is not None and len(pts) >= 2:
            ctrl = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
            curve = catmull_rom_chain(ctrl, n_per_seg=12, alpha=0.5)
            m = Marker()
            m.header.frame_id = self.world_frame
            m.header.stamp = stamp
            m.ns = 'wp_curve'
            m.id = 0
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = 1.2 * self.viz_marker_scale            # line width (m)
            m.lifetime = rospy.Duration(0)
            denom = max(len(curve) - 1, 1)
            for k, p in enumerate(curve):
                m.points.append(Point(float(p[0]), float(p[1]), float(p[2])))
                f = k / denom                                  # 0 = oldest, 1 = newest
                # Dark red -> pink; these hues are absent from the viridis colormap of the
                # accumulated cloud, so the curve never blends in.
                m.colors.append(ColorRGBA(0.71 + 0.29 * f, 0.41 * f,
                                          0.16 + 0.55 * f, 0.95))
            ma.markers.append(m)
            # End markers match the gradient ends (green is avoided: it clashes with viridis).
            for idx, col, nsid in ((0, (0.71, 0.00, 0.16, 1.0), 'wp_curve_end0'),
                                   (-1, (1.00, 0.41, 0.71, 1.0), 'wp_curve_end1')):
                e = Marker()
                e.header.frame_id = self.world_frame
                e.header.stamp = stamp
                e.ns = nsid
                e.id = 0
                e.type = Marker.SPHERE
                e.action = Marker.ADD
                q = ctrl[idx]
                e.pose.position.x = float(q[0])
                e.pose.position.y = float(q[1])
                e.pose.position.z = float(q[2])
                e.pose.orientation.w = 1.0
                e.scale.x = e.scale.y = e.scale.z = 3.2 * self.viz_marker_scale
                e.color = ColorRGBA(*col)
                e.lifetime = rospy.Duration(0)
                ma.markers.append(e)
        self.wp_curve_pub.publish(ma)

    def _publish_path_history_tube(self, stamp):
        """Draw the flown path as CYLINDER markers (visible from any angle)."""
        ma = MarkerArray()
        m_clear = Marker()
        m_clear.action = Marker.DELETEALL
        m_clear.ns = "path_history_tube"
        ma.markers.append(m_clear)
        if len(self.path_history) < 2:
            self.path_tube_pub.publish(ma)
            return
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        for i in range(len(self.path_history) - 1):
            p0 = np.asarray(self.path_history[i], dtype=np.float32)
            p1 = np.asarray(self.path_history[i + 1], dtype=np.float32)
            diff = p1 - p0
            length = float(np.linalg.norm(diff))
            if length < 0.05:
                continue
            midpoint = (p0 + p1) * 0.5
            direction = diff / length
            # Cylinders point along z; rotate z_axis onto direction.
            cos_a = float(np.dot(z_axis, direction))
            if cos_a > 0.9999:
                qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
            elif cos_a < -0.9999:
                qx, qy, qz, qw = 1.0, 0.0, 0.0, 0.0
            else:
                axis = np.cross(z_axis, direction)
                axis_n = axis / float(np.linalg.norm(axis))
                angle = float(np.arccos(np.clip(cos_a, -1.0, 1.0)))
                s = float(np.sin(angle * 0.5))
                qx, qy, qz = float(axis_n[0] * s), float(axis_n[1] * s), float(axis_n[2] * s)
                qw = float(np.cos(angle * 0.5))
            m = Marker()
            m.header.frame_id = self.world_frame
            m.header.stamp = stamp
            m.ns = "path_history_tube"
            m.id = i + 1
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = float(midpoint[0])
            m.pose.position.y = float(midpoint[1])
            m.pose.position.z = float(midpoint[2])
            m.pose.orientation.x = qx
            m.pose.orientation.y = qy
            m.pose.orientation.z = qz
            m.pose.orientation.w = qw
            m.scale.x = m.scale.y = 0.70 * self.viz_marker_scale  # cylinder diameter
            m.scale.z = length
            m.color = ColorRGBA(0.85, 0.15, 0.15, 0.85)  # red
            ma.markers.append(m)
        self.path_tube_pub.publish(ma)

    def _publish_bbox_viz(self, stamp):
        """Draw the planning bbox (gt_bbox_min/max) as 12 green edges, to spot WPs outside it."""
        lo = getattr(self, 'gt_bbox_min', None)
        hi = getattr(self, 'gt_bbox_max', None)
        if lo is None or hi is None or getattr(self, 'bbox_pub', None) is None:
            return
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        c = [[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
             [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]]
        e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        m = Marker()
        m.header.frame_id = self.world_frame
        m.header.stamp = stamp
        m.ns = "plan_bbox"
        m.id = 0
        m.type = Marker.LINE_LIST
        m.action = Marker.ADD
        m.scale.x = 0.6 * self.viz_marker_scale
        m.pose.orientation.w = 1.0
        m.color = ColorRGBA(0.1, 1.0, 0.3, 0.9)   # green
        for a, b in e:
            m.points.append(Point(x=float(c[a][0]), y=float(c[a][1]), z=float(c[a][2])))
            m.points.append(Point(x=float(c[b][0]), y=float(c[b][1]), z=float(c[b][2])))
        m.lifetime = rospy.Duration(0)
        self.bbox_pub.publish(m)


    def _publish_frontier_voxel(self, _evt=None):
        """Frontier markers (own low-rate timer).

        Orange = active frontier; red = unclustered fragments; blue = dormant;
        cyan line = global ATSP tour; green spheres + line = committed local sequence."""
        fv = self._frontier_voxel
        if fv is None:
            return
        # After done the map is frozen, so skip the full update and publish once.
        if getattr(self, 'exploration_done', False):
            if getattr(self, '_fvox_viz_done_published', False):
                return
            self._fvox_viz_done_published = True
        else:
            try:
                self._fv_update_locked()
            except Exception as e:
                rospy.logwarn_throttle(10.0, "[PAR] frontier_voxel update err: %s", e)
                return
            rospy.loginfo_throttle(5.0, "[PAR] %s", fv.summary())
        if getattr(self, 'frontier_voxel_pub', None) is None:
            return
        res = self.voxel_resolution
        now = rospy.Time.now()
        ma = MarkerArray()
        clr = Marker()
        clr.header.frame_id = self.world_frame
        clr.action = Marker.DELETEALL
        ma.markers.append(clr)

        def _cubes(ns, clusters, rgba):
            m = Marker()
            m.header.frame_id = self.world_frame
            m.header.stamp = now
            m.ns = ns
            m.id = 0
            m.type = Marker.CUBE_LIST
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = res
            m.color = ColorRGBA(*rgba)
            for cl in clusters:
                for v in cl['cells']:
                    m.points.append(Point((v[0] + 0.5) * res, (v[1] + 0.5) * res, (v[2] + 0.5) * res))
            return m

        # Active frontier: orange
        mb = _cubes('fvox_boundary', fv._boundary_clusters, (1.0, 0.5, 0.0, 0.6))
        if mb.points:
            ma.markers.append(mb)
        def _voxset_cubes(ns, vset, rgba):
            m = Marker()
            m.header.frame_id = self.world_frame
            m.header.stamp = now
            m.ns = ns
            m.id = 0
            m.type = Marker.CUBE_LIST
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = res
            m.color = ColorRGBA(*rgba)
            for v in vset:
                m.points.append(Point((v[0] + 0.5) * res, (v[1] + 0.5) * res, (v[2] + 0.5) * res))
            return m

        # Red = unclustered fragments (component < cluster_min); blue = dormant
        mr = _voxset_cubes('fvox_discarded', getattr(fv, '_unclustered', set()), (1.0, 0.1, 0.1, 0.7))
        if mr.points:
            ma.markers.append(mr)
        mdorm = _voxset_cubes('fvox_dormant', getattr(fv, '_tried_voxels', set()), (0.1, 0.3, 1.0, 0.7))
        if mdorm.points:
            ma.markers.append(mdorm)
        def _line(ns, pts, rgba, width):
            m = Marker()
            m.header.frame_id = self.world_frame
            m.header.stamp = now
            m.ns = ns
            m.id = 0
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = width
            m.color = ColorRGBA(*rgba)
            for p in pts:
                m.points.append(Point(float(p[0]), float(p[1]), float(p[2])))
            return m

        # Cyan = global ATSP tour (drone -> top viewpoint of each cluster)
        gt = list(self._fv_global_tour)
        if gt and self.drone_pose is not None:
            gl = _line('fvox_global_tour', [self.drone_pose] + gt, (0.0, 0.9, 0.9, 0.8), res * 0.4)
            if len(gl.points) >= 2:
                ma.markers.append(gl)
        # Green = committed local sequence (DP-refined viewpoints to fly)
        cm = list(self._fv_committed)
        if cm and self.drone_pose is not None:
            cl_line = _line('fvox_committed', [self.drone_pose] + cm, (0.1, 1.0, 0.2, 0.9), res * 0.6)
            if len(cl_line.points) >= 2:
                ma.markers.append(cl_line)
            ms = Marker()
            ms.header.frame_id = self.world_frame
            ms.header.stamp = now
            ms.ns = 'fvox_committed_pts'
            ms.id = 0
            ms.type = Marker.SPHERE_LIST
            ms.action = Marker.ADD
            ms.pose.orientation.w = 1.0
            ms.scale.x = ms.scale.y = ms.scale.z = res * 1.2
            ms.color = ColorRGBA(0.1, 1.0, 0.2, 0.9)
            for p in cm:
                ms.points.append(Point(float(p[0]), float(p[1]), float(p[2])))
            ma.markers.append(ms)
        self.frontier_voxel_pub.publish(ma)
