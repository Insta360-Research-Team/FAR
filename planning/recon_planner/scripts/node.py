"""
node.py — PanoramicActiveReconNode: ROS I/O, main loop, waypoint dispatch.

The planner subscribes to the bridge's per-capture outputs (registered scan
points, carved free/occupied voxel clouds) and maintains a probabilistic voxel
map (perception.VoxelGrid). Frontier targets are extracted from that map
(frontier_voxel.FrontierVoxelGrid) and visited through sampled panoramic
viewpoints (fv_planning / sampling). All scale parameters are derived from the
task bounding box via Eq.(5) — see scripts/far_params.py; this node only reads
rosparams.

Modules:
  entry point     panoramic_active_recon_node.py
  perception      voxel grid + log-odds occupancy + carving
  frontier_voxel  frontier extraction / clustering / dormant retirement
  fv_planning     viewpoint sampling & tour planning (frontier layer)
  transit_geom    collision geometry + transit A*
  termination     eta-peak-ratio completion test
  visualization   RViz publishers + eval dumps
"""
import os
import sys
import time
import threading
# Make sibling modules (perception, sampling, ...) importable; __file__ resolves to
# scripts/ even under the catkin install wrapper.
_THIS_DIR = os.path.dirname(os.path.realpath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, PointStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header, ColorRGBA, Bool, Int32
import far_backend
from far_backend import make_voxel_grid, make_frontier_grid
from sampling import SamplingCandidateGenerator
from frontier_voxel import FrontierVoxelGrid
from visualization import VisualizationMixin, make_pointcloud, _HAS_OVERLAY
from termination import TerminationMixin
from transit_geom import GeometryMixin # collision geometry + transit A*
from fv_planning import FrontierPlanMixin # frontier viewpoint planning

try:
    from jsk_rviz_plugins.msg import OverlayText
except ImportError:
    OverlayText = None



# ============================ Main Node ============================
class PanoramicActiveReconNode(VisualizationMixin, TerminationMixin,
                               GeometryMixin, FrontierPlanMixin):
    def __init__(self):
        rospy.init_node('panoramic_active_recon_node')

        # ============== Parameters ==============
        self.world_frame = rospy.get_param('~world_frame_id', 'map')
        self.voxel_resolution = float(rospy.get_param('~voxel_resolution', 1.0))
        self.plan_rate = float(rospy.get_param('~plan_rate', 1.0))  # main planning loop rate (Hz)
        # Viewpoint sampling: flight height band and distance bounds to visited viewpoints
        self.height_min = float(rospy.get_param('~height_min', 20.0))
        self.height_max = float(rospy.get_param('~height_max', 80.0))
        self.sfm_min = float(rospy.get_param('~sfm_overlap_min', 3.0))
        self.sfm_max = float(rospy.get_param('~sfm_overlap_max', 30.0))
        # Visualization downsampling (keeps RViz responsive)
        self.viz_max_voxels = int(rospy.get_param('~viz_max_voxels', 20000))
        self.viz_marker_scale = float(rospy.get_param('~viz_marker_scale', 1.0))  # marker size scale (smaller indoors); display only

        # ============== Core modules ==============
        self.grid = make_voxel_grid(resolution=self.voxel_resolution)
        # Max drone distance (m) at which miss rays may erode OCC; 0 = unlimited.
        # Grazing-ray false erosion grows with distance, so far surfaces are kept.
        self.grid._erode_range = float(rospy.get_param('~reproj_erode_range', 0.0))
        # occ-latch: voxels that were OCC and later eroded back to FREE are
        # permanently excluded from frontier candidacy (prevents OCC-FREE churn
        # on hollow structures). Default True.
        self.grid._latch_ever_occ = bool(rospy.get_param('~frontier_latch_ever_occ', True))
        # overhead-coverage (gated, off by default): upward-facing OCC faces
        # must be viewed from above before they stop driving exploration
        # (for thin tall statues).
        self.grid._overhead_coverage = bool(rospy.get_param('~overhead_coverage', False))
        self.grid._overhead_z_min = float(rospy.get_param('~overhead_z_min', 0.2))  # min viewing_dir z component that counts as viewed from above
        # Log-odds occupancy. With occ_thresh=0.8 and hit=0.85 one hit makes a voxel OCC;
        # raise occ_thresh to require several consistent hits.
        self.grid.L_HIT = float(rospy.get_param('~log_odds_hit', 0.85))
        self.grid.L_MISS = float(rospy.get_param('~log_odds_miss', -0.85))
        self.grid.L_MIN = float(rospy.get_param('~log_odds_min', -2.0))
        self.grid.L_MAX = float(rospy.get_param('~log_odds_max', 3.5))
        self.grid.L_OCC_THRESH = float(rospy.get_param('~log_odds_occ_thresh', 0.8))
        self.grid.L_FREE_THRESH = float(rospy.get_param('~log_odds_free_thresh', -0.5))
        # OCC sources: occ_from_scan counts scan points per voxel; occ_shell_enable consumes the
        # bridge's back-projected shell on /registered_occ_voxels. Both may be enabled together.
        self.grid._occ_from_scan = bool(rospy.get_param('~occ_from_scan', False))
        self.grid._occ_min_points = int(rospy.get_param('~occ_min_points', 1))
        self._occ_shell_enable = bool(rospy.get_param('~occ_shell_enable', True))
        _occ_src = ('shell' if self._occ_shell_enable else 'no-shell') + ('+scan-count' if self.grid._occ_from_scan else '')
        rospy.loginfo("[PAR] log-odds: hit=%.2f miss=%.2f occ_thr=%.2f free_thr=%.2f [%.1f,%.1f] | occ_src=%s(min_pts=%d)",
                      self.grid.L_HIT, self.grid.L_MISS, self.grid.L_OCC_THRESH,
                      self.grid.L_FREE_THRESH, self.grid.L_MIN, self.grid.L_MAX,
                      _occ_src, self.grid._occ_min_points)

        # Raycast clearance: 14 rays test whether a point is enclosed by OCC (sampling and transit).
        self.rc_clearance_radius = float(rospy.get_param('~raycast_clearance_radius', 5.0))
        self.rc_clearance_blocked_thresh = int(rospy.get_param('~raycast_clearance_blocked_thresh', 8))
        # Viewpoint sampler (uses grid, height band, distance bounds, safety_margin).
        sampling_gen = SamplingCandidateGenerator(
            self.grid,
            height_min=self.height_min,
            height_max=self.height_max,
            sfm_overlap_min=self.sfm_min,
            sfm_overlap_max=self.sfm_max,
        )
        self.sampling_gen = sampling_gen
        # Distinct-view statistics (bookkeeping and overlay).
        self.pn_target_distinct = int(rospy.get_param('~pn_target_distinct_views', 3))
        self.pn_view_angle_thresh = float(rospy.get_param('~pn_view_angle_threshold_deg', 30.0))

        # ============== State ==============
        self.drone_pose = None  # np.array(3,)
        self.current_target = None  # current waypoint target
        self.visited_positions = []  # visited waypoints
        self._transit_wp_idx = set()  # viz: indices of transit WPs in visited_positions
        self._global_wp_idx = set()   # viz: indices of global far-lead goals
        self.path_history = []  # flown trajectory (odom, deduplicated)
        self._spawn_pose = None  # first odom = take-off point, for the take-off leg in the traj dump
        self.n_replan_called = 0
        self.last_plan_time = 0.0
        # GT occupied voxels from csv_pano_bridge (unexplored display and bbox)
        self.gt_occupied_idx_set = None  # set of (ix, iy, iz)
        self.gt_occupied_centers = None  # np.ndarray (N, 3)
        # GT bbox bounds exploration (keeps the drone out of empty space around the scene)
        self.gt_bbox_min = None  # np.array(3,)
        self.gt_bbox_max = None
        self.bbox_margin = float(rospy.get_param('~bbox_margin', 5.0))  # bbox expansion (m)
        # Cached obstacle set (avoids rebuilding a large set every plan)
        self._cached_obstacle_set = None
        self._obstacle_cache_age = 999
        self._obstacle_cache_interval = int(rospy.get_param('~obstacle_cache_interval', 5))
        # peak_score is for the overlay only, not used for termination
        self.peak_score = 0.0
        self.exploration_done = False     # termination flag
        # Overlay statistics
        self.n_plan_sampling = 0
        self.plan_dt_sum = 0.0
        self.plan_dt_count = 0
        self.done_runtime_str = None  # runtime frozen at exploration_done

        # ============== Evaluation ==============
        # True-coverage denominator: GT surface shell in world ENU. Two accepted formats:
        #   idx + res  a pre-voxelised shell (one voxel per row)
        #   points     a surface point cloud (benchmark_gt/*.npz); voxelised here at the
        #              planner's own resolution with the map's convention (floor(p / res)),
        #              so the online number counts the same cells the map counts
        self._scene_gt_shell = None
        self._scene_gt_points = None
        _gt_file = rospy.get_param('~scene_gt_file', '')
        if _gt_file and os.path.exists(_gt_file):
            try:
                _d = np.load(_gt_file, allow_pickle=False)
                if 'idx' in _d:
                    self._scene_gt_shell = set(map(tuple, _d['idx'].tolist()))
                    _gt_res = float(_d['res']) if 'res' in _d else -1.0
                    _gt_src = 'voxel shell'
                elif 'points' in _d:
                    _p = np.asarray(_d['points'], dtype=np.float64).reshape(-1, 3)
                    if len(_p) == 0:
                        raise ValueError("'points' is empty")
                    self._scene_gt_points = _p.astype(np.float32)
                    _i = np.floor(_p / float(self.grid.resolution)).astype(np.int64)
                    self._scene_gt_shell = set(map(tuple, np.unique(_i, axis=0).tolist()))
                    _gt_res = float(self.grid.resolution)
                    _gt_src = 'surface points'
                else:
                    raise KeyError("neither 'idx'+'res' nor 'points'")
                rospy.loginfo("[PAR] eval: loaded scene GT shell %d voxels (res=%.2f, from %s) <- %s",
                              len(self._scene_gt_shell), _gt_res, _gt_src, _gt_file)
                if _gt_res > 0 and abs(_gt_res - self.grid.resolution) > 1e-6:
                    rospy.logwarn("[PAR] eval:GT res=%.2f != voxel_resolution=%.2f → voxel indices misaligned, "
                                  "true_cov will be wrong! Regenerate the shell at %.2f m",
                                  _gt_res, self.grid.resolution, self.grid.resolution)
            except Exception as _e:
                rospy.logwarn("[PAR] eval: load scene_gt_file failed: %s", _e)
        # Coverage vs path time series CSV, appended by the viz timer (not the planning thread).
        self._metrics_csv_path = rospy.get_param('~metrics_csv', '')
        self._metrics_t0 = time.time()
        self._metrics_header_written = False
        # Periodic occupancy dump (idx npz) for coordinate checks; empty = off
        self._obs_dump_file = rospy.get_param('~obs_dump_file', '')
        # Final voxel dump (occ + satisfied set) for offline rescoring; empty = off
        self._final_dump_file = rospy.get_param('~final_dump_file', '')
        # Dense point-cloud dump: registered_scan points deduplicated at cloud_accum_res,
        # saved in ENU metres on completion.
        self._cloud_dump_file = rospy.get_param('~cloud_dump_file', '')
        self._cloud_accum_res = float(rospy.get_param('~cloud_accum_res', 0.5))
        self._accum_chunks = []   # per-frame deduplicated voxel keys (int32 (M,3)); merged at dump time
        self._cloud_saved = False
        # Trajectory dump: viewpoint poses, cumulative path, sensor metadata; empty = off
        self._traj_dump_file = rospy.get_param('~traj_dump_file', '')
        self._traj_saved = False
        # observe_only: integrate and log coverage but publish no waypoints (a baseline drives the drone)
        self._observe_only = bool(rospy.get_param('~observe_only', False))
        if self._observe_only:
            rospy.loginfo("[PAR] OBSERVE-ONLY: sense + log coverage only, no /way_point (baseline drives the route)")

        # ============== Transit / convergence ==============
        # Viewpoint z floor (applied in _fv_pick_target to avoid hugging the ground).
        self._gr_min_cruise_z = float(rospy.get_param('~global_tour_min_cruise_z', 12.0))
        self._frontier_voxel_enable = True     # frontier exploration is the only planning path
        self._frontier_voxel_mode = str(rospy.get_param('~frontier_mode', 'occ_adj'))
        self._frontier_voxel_cluster_size = float(rospy.get_param('~frontier_cluster_size', 30.0))
        self._frontier_voxel_occ_near = float(rospy.get_param('~frontier_occ_near_dist', 6.0))
        self._frontier_voxel_rate = float(rospy.get_param('~frontier_voxel_rate', 0.5))
        self._frontier_voxel = None
        self._fv_target = None     # current fallback cluster centre
        self._fv_tour = []         # committed viewpoint sequence from _fv_build_viewpoint_tour
        self._fv_tour_is_fallback = False  # True if _fv_tour holds fallback cluster centres, not sampled viewpoints (WP counting)
        # Frontier-only mode: frontiers are the only target source from the first frame. Sample
        # panoramic viewpoints around boundary clusters, score, take top-K and commit a sequence;
        # one viewpoint may cover several clusters.
        self._frontier_only = True
        # Concentric-ring sampling (FUEL sampleViewpoints), z = cluster_z + z_offset
        self._vp_r_min = float(rospy.get_param('~vp_r_min', 20.0))
        self._vp_r_max = float(rospy.get_param('~vp_r_max', 40.0))
        # Explicit radius list, comma-separated (e.g. "0.5,1.5,3"); empty = rnum radii in [r_min, r_max]
        _rs = str(rospy.get_param('~vp_radii', '')).strip()
        self._vp_radii = [float(x) for x in _rs.split(',') if x.strip()] if _rs else None
        # Multi-height sampling (EPIC): z_layers layers with z = cluster_z + [z_off_min, z_off_max]
        self._vp_z_off_min = float(rospy.get_param('~vp_z_off_min', 10.0))
        self._vp_z_off_max = float(rospy.get_param('~vp_z_off_max', 40.0))
        self._vp_z_layers = int(rospy.get_param('~vp_z_layers', 4))
        self._vp_min_spacing = float(rospy.get_param('~vp_min_spacing', 18.0))     # min spacing between committed viewpoints
        self._vp_dir_weight = float(rospy.get_param('~vp_dir_weight', 1.0))        # heading-continuity penalty weight (discourages back-tracking)
        self._vp_z_weight = float(rospy.get_param('~vp_z_weight', 1.0))            # height-change penalty weight
        self._vp_rnum = int(rospy.get_param('~vp_rnum', 3))               # number of radius rings
        self._vp_dphi_deg = float(rospy.get_param('~vp_dphi_deg', 30.0))  # FUEL candidate_dphi
        # Viewpoint score = frontier cells visible from it (FUEL countVisibleCells, raycast)
        self._vp_min_visib = int(rospy.get_param('~vp_min_visib', 3))     # FUEL min_visib_num: drop viewpoints seeing fewer cells
        # Viewpoint clearance: reject if any OCC within N voxels; 0 = off
        self._vp_min_occ_clear = int(rospy.get_param('~vp_min_occ_clear_voxel', 2))
        self._vp_max_range = float(rospy.get_param('~score_max_range', 100.0))
        self._vp_downsample_cap = int(rospy.get_param('~vp_downsample_cap', 8))  # max cells checked per visibility test
        # Local refinement (FUEL refineLocalTour): first refined_num clusters (or within refined_radius),
        # top_view_num viewpoints each, refined by Dijkstra
        self._vp_refined_num = int(rospy.get_param('~vp_refined_num', 5))        # FUEL refined_num
        self._vp_refined_radius = float(rospy.get_param('~vp_refined_radius', 50.0))  # FUEL refined_radius
        self._vp_top_view_num = int(rospy.get_param('~vp_top_view_num', 5))      # FUEL top_view_num
        self._vp_coarse_extra = int(rospy.get_param('~vp_coarse_extra', 4))      # extra coarse-ranked clusters (K = refined_num + this), re-ranked after viewpoint sampling
        # Max step between consecutive WPs (m); 0 = off. Farther targets are approached through
        # transit WPs that are captured but do not advance the tour, so consecutive captures stay
        # within wp_max_step. Transit WPs are counted separately (_wp_n_transit).
        self._wp_max_step = float(rospy.get_param('~wp_max_step', 60.0))
        # Min step (m): skip tour heads closer than this to the drone (redundant captures), keeping
        # at least one so the tour never empties. 0 = off.
        self._wp_min_step = float(rospy.get_param('~wp_min_step', 15.0))
        # Interpolated WPs (off by default): n extra capture points evenly spaced along each leg.
        # They are integrated but do not trigger planning, and bypass the step limits.
        self._interp_enable = bool(rospy.get_param('~interp_wp_enable', False))
        self._interp_n = int(rospy.get_param('~interp_wp_n', 2))
        # Collision-free transit: if drone->target crosses OCC/UNKNOWN, detour through transit WPs
        # along an A* path (see _dispatch_capped). astar_inflate_voxel = OCC inflation in voxels.
        self._astar_inflate = int(rospy.get_param('~astar_inflate_voxel', 2))
        self._transit_strict = bool(rospy.get_param('~transit_strict', False))  # thin walls: no corner cutting, FREE-only segment checks, no direct send if A* fails
        self._astar_margin_m = float(rospy.get_param('~astar_margin_m', 0.0))  # min A* search-box margin (m); 0 = k+4 voxels
        self._astar_unknown_cost = float(rospy.get_param('~astar_unknown_cost', 4.0))  # UNKNOWN traversal cost (x step); 0 = UNKNOWN is a wall
        self._unreach_pts = []                 # targets A* could not reach (transit_strict); avoided by sampling and fallback
        self._far_lead_pos = None        # far target currently approached step by step; None if none
        self._fv_no_observable = False   # no valid viewpoint anywhere; used by termination
        self._dormant_novp_k = int(rospy.get_param('~dormant_novp_k', 3))  # rounds without a viewpoint before a cluster turns dormant
        self._dormant_obs_k = int(rospy.get_param('~dormant_obs_k', 0))    # unresolved-after-capture count before dormant (unrsv); 0 = off
        # Retirement reference point: False = live pose (teleport); True = last capture point (physical flight)
        self._dormant_at_capture = bool(rospy.get_param('~dormant_at_capture', False))
        self._dormant_cnt_wp = -1   # capture count at the last counted retirement round
        self._fv_novp = {}               # cluster voxel -> consecutive rounds without viewpoint
        self._frontier_max_wp = int(rospy.get_param('~frontier_max_wp', 0))      # >0: WP cap for testing
        self._fv_global_tour = []        # viz: global ATSP order (cyan line)
        self._fv_committed = []          # viz: committed local sequence (green)

        # ============== ROS I/O ==============
        # Current drone pose for RViz (PoseStamped, ENU world frame, latched for post-run view).
        # Created before the subscribers so an early odom callback always has the publisher.
        self.drone_pose_pub = rospy.Publisher('/sim_drone_pose', PoseStamped, queue_size=10, latch=True)
        # Subscribers
        self.scan_sub = rospy.Subscriber('/registered_scan', PointCloud2, self.scan_cb,
                                         queue_size=2, buff_size=2**24)
        # Back-projected free voxels (bridge z-buffer occlusion test) -> FREE / apply_miss
        self.free_voxel_sub = rospy.Subscriber('/registered_free_voxels', PointCloud2, self.free_voxel_cb,
                                               queue_size=2, buff_size=2**24)
        # Back-projected surface-shell voxels -> apply_hit (log-odds)
        self.occ_voxel_sub = rospy.Subscriber('/registered_occ_voxels', PointCloud2, self.occ_voxel_cb,
                                               queue_size=2, buff_size=2**24)
        self.odom_sub = rospy.Subscriber('/state_estimation_at_scan', Odometry, self.odom_cb,
                                         queue_size=10)

        # Publishers
        self.way_pub = rospy.Publisher('/way_point', PointStamped, queue_size=1)
        self.occ_pub = rospy.Publisher('/recon_planner/occupied', PointCloud2, queue_size=1, latch=True)
        self.sc_pub = rospy.Publisher('/recon_planner/sampling_cands', PointCloud2, queue_size=1, latch=True)
        self.scored_pub = rospy.Publisher('/recon_planner/scored_cands', PointCloud2, queue_size=1, latch=True)
        self.sel_pub = rospy.Publisher('/recon_planner/selected', MarkerArray, queue_size=1, latch=True)
        # Planning bbox outline
        self.bbox_pub = rospy.Publisher('/recon_planner/plan_bbox', Marker, queue_size=1, latch=True)
        # Unexplored structure (GT occupied minus observed)
        self.unexp_pub = rospy.Publisher('/recon_planner/unexplored_occupied', PointCloud2,
                                          queue_size=1, latch=True)
        # Visited viewpoints (spheres + index labels)
        self.visited_pub = rospy.Publisher('/recon_planner/visited_waypoints', MarkerArray,
                                            queue_size=1, latch=True)
        # Flown path as 3D cylinders
        self.path_tube_pub = rospy.Publisher('/recon_planner/path_history_tube', MarkerArray,
                                              queue_size=1, latch=True)
        # Smoothed waypoint curve (Catmull-Rom), display only
        self.wp_curve_pub = rospy.Publisher('/recon_planner/wp_curve', MarkerArray,
                                            queue_size=1, latch=True)
        # Overlay text (top-left statistics)
        if _HAS_OVERLAY and OverlayText is not None:
            self.overlay_pub = rospy.Publisher('/par_recon/overlay_text', OverlayText,
                                              queue_size=1)
        else:
            self.overlay_pub = None
            rospy.logwarn("[PAR] jsk_rviz_plugins not found, overlay text disabled")
        self._t_start = time.time()
        self._last_plan_time_sec = 0.0
        # Frontier voxel markers
        self.frontier_voxel_pub = rospy.Publisher('/recon_planner/frontier_voxel', MarkerArray,
                                                  queue_size=1, latch=True)
        # Distinct-view status (intensity 1 = distinct >= target, 0 = deficit)
        self.voxel_status_pub = rospy.Publisher('/recon_planner/voxel_distinct_status',
                                                PointCloud2, queue_size=1, latch=True)
        # Exhausted voxels (dropped by view_budget), display only
        self.exhausted_pub = rospy.Publisher('/recon_planner/exhausted_voxels',
                                             PointCloud2, queue_size=1, latch=True)
        # Three-state diagnostic: FREE and UNKNOWN voxels on separate topics; free_unknown_viz=false disables it.
        self._free_unknown_viz = bool(rospy.get_param('~free_unknown_viz', True))
        # UNKNOWN display margin (m): the bbox_margin shell is never observed, so it is not drawn.
        self._unknown_viz_margin = float(rospy.get_param('~unknown_viz_margin_m', 8.0))
        self.free_pub = rospy.Publisher('/recon_planner/free_voxels',
                                        PointCloud2, queue_size=1, latch=True)
        self.unknown_pub = rospy.Publisher('/recon_planner/unknown_voxels',
                                           PointCloud2, queue_size=1, latch=True)

        # Latched GT occupied voxel centres from csv_pano_bridge (sent once)
        self.gt_sub = rospy.Subscriber('/recon_planner/gt_occupied_voxels', PointCloud2,
                                       self.gt_cb, queue_size=1)
        # Scene GT surface point cloud for RViz inspection (display only, latched once)
        self.scene_gt_points_pub = rospy.Publisher('/recon_planner/scene_gt_points',
                                                   PointCloud2, queue_size=1, latch=True)
        if self._scene_gt_points is not None:
            self.scene_gt_points_pub.publish(
                make_pointcloud(self._scene_gt_points, self.world_frame, rospy.Time.now()))
            rospy.loginfo("[PAR] scene GT points: %d -> /recon_planner/scene_gt_points",
                          len(self._scene_gt_points))

        # Arrival-driven replanning: plan only after the current WP is reached and captured
        self._arrival_driven = True   # always on
        self._wp_arrived = True  # no target yet counts as arrived (legacy Bool channel)
        self._last_published_wp = None
        # WP-id handshake: _publish_waypoint assigns _pending_wp_id to each new target; the bridge
        # echoes the id on /par/wp_captured after capturing; plan_cb then records the viewpoint, pops
        # the tour head and allows the next plan.
        self._wp_id_counter = 0
        self._pending_wp_id = None       # id awaiting capture; None = idle
        self._pending_wp_pos = None      # ENU position of the pending WP
        self._pending_is_tour_head = False  # pending is _fv_tour[0] (pop on capture)
        self._pending_is_transit = False # pending is a transit WP (record only, no tour pop)
        self._pending_is_fallback = False # pending is a fallback cluster centre (counted as fallback)
        self._pending_is_global = False  # pending is a global far-lead goal (viz colour only)
        self._pending_is_interp = False  # pending is an interpolated WP
        self._interp_queue = []          # interpolated points still to send; head is next
        self._interp_goal = None         # real goal after the interpolated points
        self._interp_goal_flags = None   # flags (is_tour_head, is_transit, is_fallback, is_global) of the goal
        self._arrived_wp_id = -1         # latest captured id from the bridge
        # Callbacks cache observations under this lock; plan_cb integrates them serially (avoids races).
        self._pending_lock = threading.Lock()
        self._pending_scan_msg = None
        self._pending_occ_msg = None
        self._pending_free_msg = None
        # Overlay: WP counts by type and step timings
        self._wp_n_viewpoint = 0         # WPs from committed tour viewpoints
        self._wp_n_fallback = 0          # WPs from fallback targets
        self._wp_n_transit = 0           # transit WPs inserted by the step limit
        self._wp_n_interp = 0            # interpolated WPs
        self._interp_wp_idx = set()      # viz: indices of interpolated WPs
        self._fo_t_update_ms = 0.0       # last frontier_voxel.update time
        self._fo_t_manage_ms = 0.0       # last _frontier_only_manage time (incl. tour build)
        self._fo_t_total_ms = 0.0        # last plan_cb total time
        # Per-step plan_cb timings
        self._t_integrate_ms = 0.0       # observation integrate
        self._t_prune_ms = 0.0           # isolated-voxel prune
        self._t_tourbuild_ms = 0.0       # _fv_build_viewpoint_tour
        self._t_dispatch_ms = 0.0        # _dispatch_capped (incl. A*)
        self._t_publish_ms = 0.0         # publish viz+overlay
        if self._arrival_driven:
            self._arrival_sub = rospy.Subscriber(
                '/par/wp_arrived', Bool, self._arrival_cb, queue_size=1)
            self._captured_sub = rospy.Subscriber(
                '/par/wp_captured', Int32, self._captured_cb, queue_size=5)
            rospy.loginfo("[PAR] arrival-driven replan ENABLED (WP-id handshake via /par/wp_captured)")

        # Event-driven planning: a matching capture triggers plan_cb immediately (oneshot); plan_rate
        # is a slow heartbeat. A non-blocking lock keeps planning serial, and _replan_pending
        # re-triggers once if a capture arrives while plan_cb is running.
        self._plan_lock = threading.Lock()
        self._replan_pending = False
        # event_driven_replan=false falls back to plan_rate polling only.
        self._event_driven = bool(rospy.get_param('~event_driven_replan', True))
        # Serializes full frontier updates (fv.update): plan_cb refreshes before rebuilding the tour,
        # which can overlap with frontier_voxel_timer.
        self._fv_update_lock = threading.Lock()
        # Heartbeat: covers the first WP, hovering after done, and resends when no capture arrives.
        self.timer = rospy.Timer(rospy.Duration(1.0 / self.plan_rate), self.plan_cb)
        # Voxel-map visualization timer, independent of planning
        self.viz_rate = float(rospy.get_param('~viz_rate', 2.0))
        self.viz_timer = rospy.Timer(rospy.Duration(1.0 / self.viz_rate), self._publish_map_viz)
        # Frontier update + visualization timer (low rate; full recompute is heavy)
        if self._frontier_voxel_enable:
            self.frontier_voxel_timer = rospy.Timer(
                rospy.Duration(1.0 / max(0.1, self._frontier_voxel_rate)),
                self._publish_frontier_voxel)

        rospy.loginfo("[PAR] init done. plan_rate=%.1fHz voxel_res=%.1fm height=[%.0f,%.0f]m sfm=[%.0f,%.0f]m",
                      self.plan_rate, self.voxel_resolution, self.height_min, self.height_max,
                      self.sfm_min, self.sfm_max)

    # ====================== Callbacks ======================
    def _arrival_cb(self, msg):
        """Legacy Bool arrival channel (not used on the frontier path)."""
        if msg.data:
            self._wp_arrived = True

    def _captured_cb(self, msg):
        """WP-id handshake: store the latest captured id from the bridge.

        Progress happens in plan_cb to avoid racing with the planning thread. Ids that do not
        match the pending one (precap, intermediate, -1) are ignored there."""
        wid = int(msg.data)
        self._arrived_wp_id = wid
        # [LOOP] timing log: capture receipt
        rospy.loginfo("[LOOP] ev=cap id=%d t=%.3f", wid, time.time())
        # A capture matching the pending WP means it was reached and captured: trigger plan_cb now
        # instead of waiting for the heartbeat. _replan_pending covers a plan_cb already running.
        if (self._event_driven and self._arrival_driven and self._pending_wp_id is not None
                and wid == self._pending_wp_id):
            self._replan_pending = True
            rospy.Timer(rospy.Duration(0.001), self.plan_cb, oneshot=True)  # 0 would divide by zero in rospy; use 1 ms

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        self.drone_pose = np.array([p.x, p.y, p.z], dtype=np.float32)
        # Republish the odometry pose on the RViz display topic (frame/coords already ENU 'map').
        _ps = PoseStamped()
        _ps.header = msg.header
        _ps.pose = msg.pose.pose
        self.drone_pose_pub.publish(_ps)
        # First odom = take-off point (take-off leg in the traj dump).
        if self._spawn_pose is None:
            self._spawn_pose = self.drone_pose.copy()
        # Accumulate flown trajectory (deduplicated at 1 m)
        if not self.path_history or np.linalg.norm(self.drone_pose - self.path_history[-1]) > 1.0:
            self.path_history.append(self.drone_pose.copy())

    def gt_cb(self, msg):
        """Receive the latched GT occupied voxel centres once and set the exploration bbox."""
        pts = np.asarray(list(point_cloud2.read_points(
            msg, field_names=("x", "y", "z"), skip_nans=True)), dtype=np.float32)
        if pts.size == 0:
            return
        pts = pts.reshape(-1, 3)
        self.gt_occupied_centers = pts
        # Voxel index set for O(1) lookup
        idx = np.floor(pts / self.voxel_resolution).astype(np.int64)
        self.gt_occupied_idx_set = set(map(tuple, idx.tolist()))
        # Exploration bbox = GT extent expanded by bbox_margin
        self.gt_bbox_min = pts.min(axis=0) - self.bbox_margin
        self.gt_bbox_max = pts.max(axis=0) + self.bbox_margin
        rospy.loginfo("[PAR] received GT: %d 1m occupied voxels, exploration bbox: "
                      "X=[%.1f,%.1f] Y=[%.1f,%.1f] Z=[%.1f,%.1f] (margin=%.1fm)",
                      len(self.gt_occupied_idx_set),
                      self.gt_bbox_min[0], self.gt_bbox_max[0],
                      self.gt_bbox_min[1], self.gt_bbox_max[1],
                      self.gt_bbox_min[2], self.gt_bbox_max[2],
                      self.bbox_margin)
        # Distinct-view / view_budget settings for perception
        target_d = int(getattr(self, 'pn_target_distinct', 1))
        self.grid._distinct_target = target_d
        # View-angle threshold for a distinct view
        self.grid._distinct_cos_thresh = float(np.cos(np.radians(
            getattr(self, 'pn_view_angle_thresh', 30.0))))
        # View budget: a voxel still lacking distinct views after N observations is dropped; 0 = off
        self.grid._view_budget = int(rospy.get_param('~pn_view_budget', 10))
        rospy.loginfo("[PAR] view budget: %d frames (0=off)", self.grid._view_budget)

        # Create the frontier grid once the bbox is known
        if self._frontier_voxel_enable and self._frontier_voxel is None:
            self._frontier_voxel = make_frontier_grid(
                self.grid,
                target_distinct=int(getattr(self, 'pn_target_distinct', 1)),
                mode=self._frontier_voxel_mode,
                cluster_size=self._frontier_voxel_cluster_size,
                occ_near_dist=self._frontier_voxel_occ_near,
                # Drop connected frontier components smaller than this (shown as red scatter).
                cluster_min=int(rospy.get_param('~frontier_cluster_min', 2)),
                bbox_min=self.gt_bbox_min, bbox_max=self.gt_bbox_max,
                done_ratio=float(rospy.get_param('~frontier_done_ratio', 0.1)),      # stop ratio eta (relative to peak)
                dormant_enable=bool(rospy.get_param('~dormant_enable', True)),       # retire frontiers the drone has passed near
                dormant_radius=float(rospy.get_param('~dormant_radius', 20.0)),
                dormant_confirm=int(rospy.get_param('~dormant_confirm', 2)),
                bbox_margin_vox=float(rospy.get_param('~frontier_bbox_margin_vox', 2.0)),
                # invis dormant: frontier still present after k rounds within range -> dormant
                dormant_invis_range=float(rospy.get_param('~dormant_invis_range', 0.0)),
                dormant_invis_k=int(rospy.get_param('~dormant_invis_k', 0)),
                dormant_obs_k=self._dormant_obs_k)  # unrsv
            rospy.loginfo("[PAR] frontier_voxel ENABLED mode=%s cluster=%.0fm rate=%.1fHz",
                          self._frontier_voxel_mode, self._frontier_voxel_cluster_size,
                          self._frontier_voxel_rate)

    def scan_cb(self, msg):
        # Cache only the latest message; integration runs serially in plan_cb.
        with self._pending_lock:
            self._pending_scan_msg = msg

    def free_voxel_cb(self, msg):
        """Back-projected free voxels from the bridge z-buffer; cached for plan_cb."""
        with self._pending_lock:
            self._pending_free_msg = msg

    def occ_voxel_cb(self, msg):
        """Back-projected surface-shell voxels from the bridge; cached for plan_cb."""
        with self._pending_lock:
            self._pending_occ_msg = msg

    def _integrate_pending(self):
        """Integrate cached observations serially, before the handshake and planning decisions.

        Collision checks and planning then see the latest frame. Order is scan, occ, free: scan
        sets _last_scan_origin, which occ uses for viewing_dir. Only the latest message per topic
        is kept (one frame per WP in arrival-driven mode)."""
        with self._pending_lock:
            sm = self._pending_scan_msg; self._pending_scan_msg = None
            om = self._pending_occ_msg;  self._pending_occ_msg = None
            fm = self._pending_free_msg; self._pending_free_msg = None
        self._t_ig_scan_ms = self._t_ig_occ_ms = self._t_ig_free_ms = 0.0  # per-stage timings
        if sm is not None:
            try:
                _t = time.time(); self._scan_cb_inner(sm); self._t_ig_scan_ms = (time.time() - _t) * 1000.0
            except Exception as e:
                rospy.logwarn_throttle(10.0, "[PAR] integrate scan err: %s", e)
        if om is not None and self._occ_shell_enable:
            try:
                _t = time.time()
                pts = np.asarray(list(point_cloud2.read_points(
                    om, field_names=("x", "y", "z"), skip_nans=True)), dtype=np.float32)
                if pts.size:
                    self.grid.integrate_occ_voxels(pts.reshape(-1, 3))
                self._t_ig_occ_ms = (time.time() - _t) * 1000.0
            except Exception as e:
                rospy.logwarn_throttle(10.0, "[PAR] integrate occ err: %s", e)
        if fm is not None:
            try:
                _t = time.time()
                pts = np.asarray(list(point_cloud2.read_points(
                    fm, field_names=("x", "y", "z"), skip_nans=True)), dtype=np.float32)
                if pts.size:
                    self.grid.integrate_free_voxels(pts.reshape(-1, 3), drone_pos=self.drone_pose)
                self._t_ig_free_ms = (time.time() - _t) * 1000.0
            except Exception as e:
                rospy.logwarn_throttle(10.0, "[PAR] integrate free err: %s", e)

    def _scan_cb_inner(self, msg):
        if self.drone_pose is None:
            return
        # Time point-cloud parsing separately
        t_parse0 = time.time()
        pts = np.asarray(list(point_cloud2.read_points(
            msg, field_names=("x", "y", "z"), skip_nans=True)), dtype=np.float32)
        t_parse = time.time() - t_parse0
        self._t_ig_parse_ms = t_parse * 1000.0
        if pts.size == 0:
            return
        pts = pts.reshape(-1, 3)
        # Dense cloud accumulation: deduplicate registered_scan points at cloud_accum_res
        _t_ac = time.time()
        if self._cloud_dump_file:
            inv = 1.0 / self._cloud_accum_res
            # Per frame: np.unique + append; global deduplication happens at dump time.
            keys = np.floor(pts * inv).astype(np.int32)
            self._accum_chunks.append(np.unique(keys, axis=0))
        self._t_ig_accum_ms = (time.time() - _t_ac) * 1000.0
        t0 = time.time()
        self.grid.integrate_scan(self.drone_pose, pts)
        dt = time.time() - t0
        self._t_ig_iscan_ms = dt * 1000.0
        if dt > 0.2:
            rospy.logwarn_throttle(5.0, "[PAR] integrate_scan slow: %.2fs (%d pts)", dt, pts.shape[0])



    def _gen_interp_along(self, path, n):
        """Return n points evenly spaced by arc length along a polyline, or None for an empty leg."""
        if path is None or len(path) < 2 or n <= 0:
            return None
        path = np.asarray(path, dtype=np.float32)
        segs = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total = float(segs.sum())
        if total <= 1e-3:
            return None
        cum = np.concatenate([[0.0], np.cumsum(segs)])
        pts = []
        for i in range(1, n + 1):
            s = total * i / (n + 1)
            k = int(np.searchsorted(cum, s, side='right') - 1)
            k = min(max(k, 0), len(segs) - 1)
            frac = (s - cum[k]) / segs[k] if segs[k] > 0 else 0.0
            pts.append(np.asarray(path[k] + frac * (path[k + 1] - path[k]), dtype=np.float32))
        return pts

    def _publish_with_interp(self, target, is_tour_head=False, is_transit=False,
                             is_fallback=False, is_global=False, path=None):
        """Publish a regular WP, optionally preceded by interpolated WPs.

        If enabled and the leg is non-zero, n points along the path are queued and the first is
        sent (is_interp=True); _frontier_only_manage sends the rest, then the goal. Both use
        _publish_waypoint directly, so interpolation never recurses. `path` reuses an A* polyline
        from _dispatch_capped. Otherwise this is a plain _publish_waypoint."""
        if self._interp_enable and self._interp_n > 0 and self.drone_pose is not None:
            drone = np.asarray(self.drone_pose, dtype=np.float32)
            tgt = np.asarray(target, dtype=np.float32)
            if path is None:
                path = self._interp_path_between(drone, tgt)
            pts = self._gen_interp_along(path, self._interp_n)
            if pts:
                self._interp_queue = pts
                self._interp_goal = tgt
                self._interp_goal_flags = (is_tour_head, is_transit, is_fallback, is_global)
                v = self._interp_queue.pop(0)
                self._publish_waypoint(np.asarray(v, dtype=np.float32), is_interp=True)
                return
        self._publish_waypoint(target, is_tour_head=is_tour_head, is_transit=is_transit,
                               is_fallback=is_fallback, is_global=is_global)

    def _route_unk_pct(self, path):
        """UNKNOWN share of the voxels a dispatched route crosses (diagnostics: did the A* pick
        a route through unobserved air, and how much). Cheap; log only."""
        try:
            g = self.grid
            UNK = g.UNKNOWN
            sget = g.state.get
            seen = []
            for q in path:
                v = g.world_to_index(q)
                if not seen or seen[-1] != v:
                    seen.append(v)
            if not seen:
                return 0, 0
            return int(sum(1 for v in seen if sget(v, 0) == UNK)), len(seen)
        except Exception:
            return 0, 0

    def _dispatch_capped(self, target, is_tour_head, is_fallback=False):
        """Dispatch a target with the step limit and collision-free transit.

        If the target is within wp_max_step and drone->target is all FREE, send it directly.
        Otherwise search an A* path on the observed grid (OCC inflated, UNKNOWN as obstacle) and
        send the farthest vertex V within the step and directly reachable (drone->V checked
        exactly) as a transit WP; the tour advances only at the real target. If A* fails, send
        the target directly so exploration never stalls. With transit_strict, escape or mark the
        target unreachable and return False instead."""
        tgt = np.asarray(target, dtype=np.float32)
        if self.drone_pose is None:
            self._far_lead_pos = None
            self._publish_with_interp(tgt, is_tour_head=is_tour_head, is_fallback=is_fallback)
            return
        drone = np.asarray(self.drone_pose, dtype=np.float32)
        d = float(np.linalg.norm(tgt - drone))
        far = self._wp_max_step > 0 and d > self._wp_max_step
        # Final approach of a far-lead target: marked as global guidance (red)
        near_far_lead = (self._far_lead_pos is not None
                         and float(np.linalg.norm(tgt - self._far_lead_pos)) < max(self._wp_max_step, 1.0))
        # Free/occ/unknown counts along drone->target; any OCC or UNKNOWN requires a detour
        po, pu, pf = self._segment_probe(drone, tgt)
        need_avoid = (po > 0 or pu > 0)
        if not far and not need_avoid:
            # Close and all FREE: send directly
            self._far_lead_pos = None
            rospy.loginfo_throttle(2.0, "[PAR-DISPATCH] direct d=%.0fm seg occ=%d unk=%d free=%d route_unk=0%%",
                                   d, po, pu, pf)
            self._publish_with_interp(tgt, is_tour_head=is_tour_head, is_fallback=is_fallback,
                                      is_global=near_far_lead)
            return
        # Transit needed (far or not all FREE). Split the leg evenly: step = d / ceil(d / wp_max_step),
        # e.g. 80 m -> 40 + 40, so no short tail remains.
        n_seg = max(1, int(np.ceil(d / self._wp_max_step))) if self._wp_max_step > 0 else 1
        even_step = d / n_seg if n_seg > 0 else d
        ap = self._astar_clear_path(drone, tgt)
        if ap is None and self._transit_strict:
            # transit_strict: never send through walls. If the drone itself is enclosed, escape to the
            # nearest FREE voxel; otherwise mark the target unreachable and return False.
            if getattr(self, '_astar_last_expanded', 2) <= 1:
                esc = self._nearest_free_escape(drone)
                if esc is not None:
                    rospy.logwarn("[PAR-DISPATCH] A* no path (drone enclosed) → nearest escape %.1fm", float(np.linalg.norm(esc - drone)))
                    self._far_lead_pos = None
                    self._publish_with_interp(esc, is_tour_head=False, is_transit=True)
                    return True
            self._unreach_pts.append(tgt.copy())
            rospy.logwarn("[PAR-DISPATCH] A* no path d=%.1fm occ=%d unk=%d free=%d → marked unreachable (strict, not sent directly; total %d)",
                          d, po, pu, pf, len(self._unreach_pts))
            return False
        if ap is None:
            # A* failed (drone enclosed by OCC/UNKNOWN): send the real target as a fallback
            rospy.logwarn_throttle(2.0,
                "[PAR-DISPATCH] A* no path d=%.0fm occ=%d unk=%d free=%d route_unk=%d%% → sending real target directly "
                "(drone enclosed; if frequent, FREE is too sparse and UNKNOWN acts as hard obstacle)",
                d, po, pu, pf, (100 * pu // max(1, po + pu + pf)))
            self._far_lead_pos = None
            self._publish_with_interp(tgt, is_tour_head=is_tour_head, is_fallback=is_fallback,
                                      is_global=(far or near_far_lead), path=[drone, tgt])
            return
        path, astar_reached = ap
        # String-pull: farthest path vertex within even_step that is directly reachable
        V = path[1]
        on_last = False
        for q in path[1:]:
            if float(np.linalg.norm(q - drone)) > even_step:
                break
            if self._segment_blocked(drone, q):
                break
            V = q
            on_last = (q is path[-1])
        # Goal reached only if A* reached it and string-pull got to the last vertex; otherwise V is a transit
        reach_goal = astar_reached and on_last
        if reach_goal:
            _ru, _rv = self._route_unk_pct(path)
            rospy.loginfo_throttle(2.0,
                "[PAR-DISPATCH] A* direct d=%.0fm far=%s | drone→tgt occ=%d unk=%d free=%d verts=%d "
                "route_unk=%d%% (%d/%d)",
                d, far, po, pu, pf, len(path), 100 * _ru // max(1, _rv), _ru, _rv)
            self._far_lead_pos = None
            self._publish_with_interp(tgt, is_tour_head=is_tour_head, is_fallback=is_fallback,
                                      is_global=(far or near_far_lead), path=path)
            return
        # Remember the far target for marking; send V as a transit WP (no tour pop)
        if far:
            self._far_lead_pos = tgt.copy()
        no, nu, nf = self._segment_probe(drone, V)   # near-leg counts; occ should be 0
        _ru, _rv = self._route_unk_pct(path)
        rospy.loginfo_throttle(2.0,
            "[PAR-DISPATCH] A* transit V=(%.0f,%.0f,%.0f) verts=%d route_unk=%d%% (%d/%d) "
            "| drone→V occ=%d unk=%d free=%d (expect occ=0) | full path occ=%d unk=%d free=%d",
            V[0], V[1], V[2], len(path), 100 * _ru // max(1, _rv), _ru, _rv, no, nu, nf, po, pu, pf)
        self._publish_with_interp(V, is_tour_head=False, is_transit=True)

    def _frontier_only_manage(self):
        """Frontier-only manager: frontiers are the only target source.

        Navigates the committed viewpoint sequence one by one and rebuilds it from active clusters
        when empty. Returns 'navigating' (a WP was sent) or 'done' (no reachable viewpoint with
        gain; termination decides completion)."""
        fv = self._frontier_voxel
        if fv is None or self.drone_pose is None:
            return 'done'
        # Tour pop and viewpoint recording happen in the plan_cb handshake, not on odom arrival.
        # Empty sequence: sample viewpoints around active clusters, score, deduplicate, solve ATSP.
        if not self._fv_tour:
            # Refresh frontiers first: event-driven planning outruns the frontier timer, and stale
            # clusters cause ping-pong between viewpoints of an already observed cluster.
            self._fv_update_locked()
            # Completion is decided only in termination.py (_update_termination).
            _t_tb = time.time()
            self._fv_tour = self._fv_build_viewpoint_tour()
            self._t_tourbuild_ms = (time.time() - _t_tb) * 1000.0
            self._fv_tour_is_fallback = False   # sampled viewpoints, counted as vp
        # Pending interpolated WPs go first (no planning); once empty, send the stored goal.
        if self._interp_queue:
            v = self._interp_queue.pop(0)
            if not self._observe_only:
                self._publish_waypoint(np.asarray(v, dtype=np.float32), is_interp=True)
            return 'navigating'
        if self._interp_goal is not None:
            _th, _tr, _fb, _gl = self._interp_goal_flags
            _g = self._interp_goal
            self._interp_goal = None
            self._interp_goal_flags = None
            if not self._observe_only:
                self._publish_waypoint(np.asarray(_g, dtype=np.float32), is_tour_head=_th,
                                       is_transit=_tr, is_fallback=_fb, is_global=_gl)
            return 'navigating'
        if not self._fv_tour:
            # Single-step fallback: no usable viewpoint but active clusters remain. Fly one safe step
            # toward the nearest cluster (_fv_pick_target applies the z floor and obstacle check)
            # without filling _fv_tour, then rebuild next tick.
            fb = self._fv_pick_target()
            if fb is not None:
                self._fv_target = fb
                if not self._observe_only:
                    fa = np.asarray(fb, dtype=np.float32)
                    # Not in the tour: is_tour_head=False, counted as fallback; far targets use transit WPs.
                    _t_dp = time.time()
                    if self._dispatch_capped(fa, is_tour_head=False, is_fallback=True) is False:
                        self._replan_pending = True        # target marked unreachable; replan immediately
                    self._t_dispatch_ms = (time.time() - _t_dp) * 1000.0
                return 'navigating'
            return 'done'   # no viewpoint and no active cluster: converged
        # Min step: skip tour heads closer than wp_min_step, keeping at least one.
        if self._wp_min_step > 0 and self.drone_pose is not None and not self._fv_tour_is_fallback:
            _d0 = np.asarray(self.drone_pose, dtype=np.float32)
            while len(self._fv_tour) > 1 and float(np.linalg.norm(
                    np.asarray(self._fv_tour[0], dtype=np.float32) - _d0)) < self._wp_min_step:
                self._fv_tour.pop(0)
        self._fv_target = self._fv_tour[0]
        if not self._observe_only:
            # Tour head (popped on capture receipt); far targets first get transit WPs.
            _t_dp = time.time()
            while True:
                ok = self._dispatch_capped(np.asarray(self._fv_target, dtype=np.float32), is_tour_head=True,
                                           is_fallback=self._fv_tour_is_fallback)
                if ok is not False:
                    break
                self._fv_tour.pop(0)               # transit_strict: unreachable, try the next tour head
                if not self._fv_tour:
                    self._replan_pending = True    # whole sequence unreachable; rebuild after releasing the lock
                    break
                self._fv_target = self._fv_tour[0]
            self._t_dispatch_ms = (time.time() - _t_dp) * 1000.0
        return 'navigating'

    # ====================== Frontier update ======================
    def _fv_update_locked(self):
        """Run fv.update under _fv_update_lock.

        Called by the frontier timer and by plan_cb before rebuilding the tour; the lock
        prevents concurrent changes to frontier state. Takes about 30-100 ms."""
        fv = self._frontier_voxel
        if fv is None:
            return
        ref = self.drone_pose
        if self._dormant_at_capture:
            # Physical flight: count retirement only where the drone actually captured (last recorded
            # viewpoint, or the start before the first one). Using the live pose would retire every
            # frontier passed in flight, although nothing is captured there.
            # The counters also advance only once per new capture: a flight leg takes several update
            # rounds, and counting every round while the reference sits at the same viewpoint would
            # retire unresolved nearby frontiers much faster than teleport mode ever does.
            _wpn = len(self.visited_positions)
            if _wpn != getattr(self, '_dormant_cnt_wp', -1):
                self._dormant_cnt_wp = _wpn
                ref = (self.visited_positions[-1] if self.visited_positions
                       else getattr(self, '_spawn_pose', None))
            else:
                ref = None   # same capture as the last counted round: no counting this round
        dxy = (float(ref[0]), float(ref[1])) if ref is not None else None
        dz_drone = float(ref[2]) if ref is not None else None
        with self._fv_update_lock:
            _t_up = time.time()
            fv.update(drone_xy=dxy, drone_z=dz_drone,
                      wp_count=len(self.visited_positions))
            self._fo_t_update_ms = (time.time() - _t_up) * 1000.0


    # ====================== Main Planning Loop ======================

    def plan_cb(self, _evt):
        # Triggered by capture oneshots and the plan_rate heartbeat; a non-blocking lock skips overlaps.
        if not self._plan_lock.acquire(blocking=False):
            return
        try:
            self._replan_pending = False   # cleared on entry; set again if a capture arrives during this run
            _now = time.time()
            _gap = _now - getattr(self, '_last_plan_cb_wall', _now)
            self._last_plan_cb_wall = _now
            self._plan_cb_t0 = _now   # overlay: plan_cb start time
            try:
                self._plan_cb_inner(_evt)
            except Exception as e:
                import traceback
                rospy.logerr("[PAR] plan_cb EXCEPTION (timer thread saved): %s\n%s",
                             e, traceback.format_exc())
            _dt = time.time() - _now
            # PROBE log: trigger interval, duration and per-step breakdown (ms)
            _steps = ("integ=%.0f(p%.0f/a%.0f/s%.0f/occ%.0f/free%.0f) prune=%.0f fvupd=%.0f tour=%.0f disp=%.0f pub=%.0f" % (
                getattr(self, '_t_integrate_ms', 0),
                getattr(self, '_t_ig_parse_ms', 0), getattr(self, '_t_ig_accum_ms', 0),
                getattr(self, '_t_ig_iscan_ms', 0), getattr(self, '_t_ig_occ_ms', 0),
                getattr(self, '_t_ig_free_ms', 0),
                getattr(self, '_t_prune_ms', 0),
                getattr(self, '_fo_t_update_ms', 0), getattr(self, '_t_tourbuild_ms', 0),
                getattr(self, '_t_dispatch_ms', 0), getattr(self, '_t_publish_ms', 0)))
            if _gap > 5.0 or _dt > 0.8:
                rospy.logwarn("[PROBE] plan_cb gap=%.1fs dt=%.2fs [%s] anomaly", _gap, _dt, _steps)
            else:
                rospy.loginfo_throttle(3.0, "[PROBE] plan_cb gap=%.1fs dt=%.2fs [%s]", _gap, _dt, _steps)
            # [ETA] log every plan_cb: Nt/Npk are the _cur_active/_active_peak values of the stop
            # rule, so a run at a small eta can be truncated offline at any larger eta.
            try:
                _fv = getattr(self, '_frontier_voxel', None)
                if _fv is not None:
                    # pend/t0 appended at the end for alignment with [LOOP]/[CAPT]; the prefix stays unchanged.
                    _pid = getattr(self, '_pending_wp_id', None)
                    rospy.loginfo("[ETA] wp=%d Nt=%d Npk=%d dt=%.3f [%s] pend=%d t0=%.3f",
                                  len(getattr(self, 'visited_positions', ()) or ()),
                                  int(getattr(_fv, '_cur_active', 0)), int(getattr(_fv, '_active_peak', 0)),
                                  _dt, _steps, -1 if _pid is None else int(_pid), _now)
            except Exception:
                pass
        finally:
            self._plan_lock.release()
        # A capture arrived during this run: re-trigger once after releasing the lock
        if self._replan_pending:
            rospy.Timer(rospy.Duration(0.001), self.plan_cb, oneshot=True)  # 0 would divide by zero in rospy; use 1 ms

    def _plan_cb_inner(self, _evt):

        if self.drone_pose is None:
            rospy.loginfo_throttle(2.0, "[PAR] waiting for odom...")
            return
        # Integrate this frame's observations before the handshake and decisions.
        # After done, integration stops so the map stays frozen.
        if not self.exploration_done:
            _t_ig = time.time()
            self._integrate_pending()
            self._t_integrate_ms = (time.time() - _t_ig) * 1000.0
        if self.grid.num_known < 100:
            rospy.loginfo_throttle(2.0, "[PAR] map too sparse (known=%d), wait for more scans", self.grid.num_known)
            self._publish_viz(all_cands=[], best=None)
            return


        # Exploration done: visualization only, no new waypoints
        if self.exploration_done:
            # The last WP may still be in flight when done triggers; the handshake below runs after this
            # early return, so record a matching pending WP once here (no tour pop, no dispatch) to
            # include it in N and path length. _maybe_dump_final waits for this.
            if (self._arrival_driven and self._pending_wp_id is not None
                    and self._arrived_wp_id == self._pending_wp_id):
                p = self._pending_wp_pos
                if p is not None and (not self.visited_positions
                        or np.linalg.norm(p - self.visited_positions[-1]) > 1.0):
                    self.visited_positions.append(np.asarray(p, dtype=np.float32))
                    if self._pending_is_transit:
                        self._transit_wp_idx.add(len(self.visited_positions) - 1)
                        self._wp_n_transit += 1
                    elif self._pending_is_interp:
                        self._interp_wp_idx.add(len(self.visited_positions) - 1)
                        self._wp_n_interp += 1
                    else:
                        if self._pending_is_global:
                            self._global_wp_idx.add(len(self.visited_positions) - 1)
                        if self._pending_is_fallback:
                            self._wp_n_fallback += 1
                        elif self._pending_is_tour_head:
                            self._wp_n_viewpoint += 1
                        else:
                            self._wp_n_fallback += 1
                self._pending_wp_id = None   # record once
            rospy.loginfo_throttle(5.0,
                "[PAR] ✓ EXPLORATION COMPLETE — N=%d waypoints, %d observed voxels, hover @ last target",
                len(self.visited_positions), self.grid.num_occupied)
            # After done, republish viz/overlay only when the WP count changes (a late capture can add one).
            _wm = len(self.visited_positions)
            if getattr(self, '_done_viz_watermark', -1) != _wm:
                self._publish_viz(all_cands=[], best=None)
                self._publish_overlay()
                self._done_viz_watermark = _wm
            return

        # Remove isolated airborne OCC voxels seen in two consecutive rounds (noise)
        _t_pr = time.time()
        _n_pruned = self.grid.prune_isolated_occ()
        self._t_prune_ms = (time.time() - _t_pr) * 1000.0
        if _n_pruned > 0:
            rospy.loginfo_throttle(5.0, "[PAR] pruned %d isolated(noise) OCC voxels", _n_pruned)

        # WP-id handshake gate while a WP is pending:
        #   - matching capture received: record the viewpoint, pop the tour head, clear pending,
        #     plan the next WP. Viewpoints are recorded only here, never without a capture.
        #   - otherwise: resend the pending WP with the same id (drop-safe; the bridge captures once
        #     per id), hold planning, update viz and termination.
        if self._arrival_driven and self._pending_wp_id is not None:
            if self._arrived_wp_id == self._pending_wp_id:
                p = self._pending_wp_pos
                if p is not None:
                    if (not self.visited_positions
                            or np.linalg.norm(p - self.visited_positions[-1]) > 1.0):
                        self.visited_positions.append(np.asarray(p, dtype=np.float32))
                        # Overlay counts by type: transit / tour head (viewpoint) / fallback
                        if self._pending_is_transit:
                            self._transit_wp_idx.add(len(self.visited_positions) - 1)  # viz: transit (green)
                            self._wp_n_transit += 1
                        elif self._pending_is_interp:
                            # Interpolated WP: record only, no tour pop
                            self._interp_wp_idx.add(len(self.visited_positions) - 1)
                            self._wp_n_interp += 1
                        else:
                            # Viz colour is separate from counting: global far-lead goals are red
                            if self._pending_is_global:
                                self._global_wp_idx.add(len(self.visited_positions) - 1)
                            if self._pending_is_fallback:
                                self._wp_n_fallback += 1
                            elif self._pending_is_tour_head:
                                self._wp_n_viewpoint += 1
                            else:
                                self._wp_n_fallback += 1
                    if self._pending_is_tour_head and self._fv_tour:
                        self._fv_tour.pop(0)
                    # unrsv: after a captured viewpoint, frontier voxels of its cluster still in LOS and
                    # range count as unresolved (dormant at obs_k). No effect when obs_k=0.
                    if (self._pending_is_tour_head and self._dormant_obs_k > 0
                            and self._frontier_voxel is not None):
                        self._frontier_voxel._last_obs_stats = None
                        self._frontier_voxel.mark_observed_los(p, self._vp_max_range)
                        _st = self._frontier_voxel._last_obs_stats
                        if _st:
                            rospy.loginfo("[DIAG unrsv] f=%d vp=(%.1f,%.1f,%.1f) cl=(%.1f,%.1f,%.1f) n=%d los=%d retired=%d",
                                          len(self.visited_positions), p[0], p[1], p[2], _st['center'][0],
                                          _st['center'][1], _st['center'][2], _st['n'], _st['los'], _st['retired'])
                self._pending_wp_id = None   # release: plan the next WP below
            else:
                if self._pending_wp_pos is not None:
                    self._publish_waypoint(self._pending_wp_pos)   # resend with the same id
                self._publish_viz(all_cands=[], best=None)
                self._publish_overlay()
                if self._frontier_voxel_enable and not self.exploration_done:
                    self._update_termination()
                return

        # ===== Frontier-only planning =====
        # Frontier viewpoints are the plan; reaching one yields a panoramic observation.
        if self._frontier_only:
            _tm0 = time.time()
            st = self._frontier_only_manage()
            _tm_dt = (time.time() - _tm0) * 1000.0
            self._fo_t_manage_ms = _tm_dt        # overlay: manager time (incl. tour build)
            self._fo_t_total_ms = (time.time() - getattr(self, '_plan_cb_t0', _tm0)) * 1000.0
            self._fo_state = st                  # overlay: navigating/done
            # WP cap for testing
            if self._frontier_max_wp > 0 and len(self.visited_positions) >= self._frontier_max_wp:
                if not self.exploration_done:
                    rospy.logwarn("[PAR] frontier_max_wp=%d reached → stop (test mode)", self._frontier_max_wp)
                self.exploration_done = True
            # Check termination every tick, including while navigating
            if not self.exploration_done:
                self._update_termination()
            # First committed viewpoint shown as selected; heat map = scored candidates of this tour build.
            _vbest = ({'position': self._fv_committed[0], 'source': 'frontier_vp'}
                      if getattr(self, '_fv_committed', None) else None)
            _t_pub = time.time()
            self._publish_viz(all_cands=getattr(self, '_fv_viz_cands', []), best=_vbest)
            self._publish_overlay()
            self._t_publish_ms = (time.time() - _t_pub) * 1000.0
            return
