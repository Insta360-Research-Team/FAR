#!/usr/bin/env bash
# ============================================================================
# FAR shared launch engine (teleport/freeze mode)
# ----------------------------------------------------------------------------
# Shared logic for all scenes: common run settings, assembly of the
# roslaunch argument string (BASE), display handling, process lifecycle, hard
# reset, bridge start and take-off polling. Not called directly: invoked by
# scripts/run_far.sh (parameters derived from B by scripts/far_params.py).
#
# Deployment (all overridable via environment variables):
#   FAR_DOCKER   default far_noetic   container running ROS1 Noetic + vendored simulator Python client
#   FAR_WS       default /root/far_ws catkin workspace root in the container; must contain
#                                     both packages of this repo + benchmark_gt/ (built once
#                                     with catkin_make); captures/ and delivery/ go here too
#   FAR_PYCLIENT default /root/far_ws/repo/planning/airsim360_pythonclient  simulator Python client path (container)
#   CAPDIR       default $FAR_WS/captures/  capture output directory (container)
#   DUMPDIR      default $FAR_WS/delivery/  evaluation dump (npz/csv) directory (container)
#   FAR_DISPLAY  default $DISPLAY, then :1   X display passed to the container's roslaunch
#   RVIZ_ON      default true; set false for a headless test (no RViz window)
#   The UE scene package must already be running (this script does not start UE).
#
# Process ownership: each launch records the process-group id of its own
# roslaunch in /tmp/far_run_<iter>.pgid inside the container. Cleanup only
# targets that recorded group; this script never kills processes by name and
# never calls xhost. The process group is left running after take-off so the
# caller (scripts/host/run_scene_pkg.sh or the user) can stop it explicitly.
#
# Every ${VAR:-default} can be overridden by setting VAR in the environment.
# DRYRUN=1 prints the tokens that would be passed to roslaunch and exits
# without starting any process.
# ============================================================================
set -u
: "${SCENE:?must be called via run_far.sh (SCENE and other scene fields missing)}"
: "${VOXRES:?scene field missing (call via run_far.sh)}"

FAR_DOCKER="${FAR_DOCKER:-far_noetic}"
FAR_WS="${FAR_WS:-/root/far_ws}"
FAR_PYCLIENT="${FAR_PYCLIENT:-/root/far_ws/repo/planning/airsim360_pythonclient}"
CAPDIR="${CAPDIR:-$FAR_WS/captures}"
DUMPDIR="${DUMPDIR:-$FAR_WS/delivery}"
FAR_DISPLAY="${FAR_DISPLAY:-${DISPLAY:-:1}}"
ITER="${1:-}"; EXTRA="${2:-}"

dex() { docker exec "$FAR_DOCKER" bash -lc "$1"; }

# If the given iter already exists, append _1/_2/... to avoid overwriting.
_exists() { docker exec "$FAR_DOCKER" test -e "${CAPDIR%/}/$1" 2>/dev/null; }
if [ -z "$ITER" ]; then
  N=1
  while _exists "${SCENE}_cap${N}"; do N=$((N+1)); done
  ITER="${SCENE}_cap${N}"; echo "[auto] no run name given -> ${ITER}"
else
  _orig_iter="$ITER"; _n=1
  while _exists "$ITER"; do ITER="${_orig_iter}_${_n}"; _n=$((_n+1)); done
  [ "$ITER" != "$_orig_iter" ] && echo "[auto] name exists -> using $ITER (requested $_orig_iter)"
fi
FRONTIER="${FRONTIER:-}"   # extra planner args (some scenes set overhead_coverage:=...); empty by default
RUN_PGID="/tmp/far_run_${ITER}.pgid"
RUN_LOG="/tmp/${ITER}.log"
# Same-name runs are mutually exclusive on the host. run_scene_pkg.sh takes this
# lock before invoking run_far.sh and sets FAR_RUN_LOCK_HELD=1; standalone
# invocations take it here. FD 9 is not passed to any child process.
LOCK_FILE="/tmp/far_run_${ITER}.lock"
if [ "${FAR_RUN_LOCK_HELD:-0}" != 1 ]; then
  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then echo "[$ITER] another run with this name is active" >&2; exit 9; fi
  export FAR_RUN_LOCK_HELD=1
fi

# Start pose and run switches (overridable via env).
SX="${SX:-0}"; SY="${SY:-0}"; SZ="${SZ:-20}"       # start (ENU m); default = spawn origin at 20 m height
RVIZ_ON="${RVIZ_ON:-true}"                         # false = no RViz window (display only)
ACCUM_ENABLE="${ACCUM_ENABLE:-true}"               # accumulated RViz cloud on/off (display only)
case "${NOVIZ:-0}" in 1|true|on|yes) ACCUM_ENABLE=false; RVIZ_ON=false;; esac   # NOVIZ=1: no RViz, no accumulated cloud
MOVE_OK="${MOVE_OK:-15}"                           # take-off check: distance from start (m) above which the drone counts as moving
WPMINSTEP="${WPMINSTEP:-5}"                        # min WP spacing (m)
CZMAX="${CZMAX:-$((ZMAX - 50))}"                   # RViz color range top = task box top (ZMAX = box top + 50)

# Only scene-derived values, outputs and switches are passed; every other parameter
# takes its default from plan_d_airsim360.launch.
BASE="${BBOX} \
voxel_resolution:=${VOXRES} bridge_max_range:=${RANGE} height_max:=${ZMAX} \
reproj_free_range:=${RFREE} dormant_invis_range:=${DINVR} \
vp_r_min:=${VP_RMIN} vp_r_max:=${VP_RMAX} vp_z_off_min:=${VP_ZOMIN} vp_z_off_max:=${VP_ZOMAX} \
wp_min_step:=${WPMINSTEP} \
init_z_enu:=${SZ} \
scene_gt_file:=${GT} \
accum_enable:=${ACCUM_ENABLE} accum_color_z_max:=${CZMAX} \
capture_to_disk_dir:=${CAPDIR%/}/ \
metrics_csv:=${DUMPDIR%/}/${ITER}.csv \
final_dump_file:=${DUMPDIR%/}/${ITER}.npz \
cloud_dump_file:=${DUMPDIR%/}/${ITER}_cloud.npz \
traj_dump_file:=${DUMPDIR%/}/${ITER}_traj.npz \
rviz:=${RVIZ_ON}"

if [ -n "${DRYRUN:-}" ]; then printf '%s\n' $BASE $FRONTIER $EXTRA; exit 0; fi   # print roslaunch tokens and exit

# Stop only the roslaunch group recorded for this run name (never other tasks).
# The pidfile stores "pid starttime (clock ticks since boot)" and the kill is
# conditional on both the roslaunch cmdline and that exact starttime, so a
# stale pidfile cannot hit an unrelated process that reused the pid.
stop_run() {
  dex "if [ -s '$RUN_PGID' ]; then read -r p _st _rest < '$RUN_PGID'; if [ -n \"\$p\" ] && [ -n \"\$_st\" ] && [ -r \"/proc/\$p/cmdline\" ] && tr '\\0' ' ' < \"/proc/\$p/cmdline\" | grep -q 'plan_d_airsim360'; then _cur=\$(sed 's/^[^)]*) //' \"/proc/\$p/stat\" 2>/dev/null | awk '{print \$20}'); if [ \"\$_cur\" = \"\$_st\" ]; then kill -TERM -- -\$p 2>/dev/null || kill -TERM \$p 2>/dev/null || true; for i in \$(seq 1 20); do kill -0 \$p 2>/dev/null || break; sleep 0.25; done; kill -KILL -- -\$p 2>/dev/null || true; fi; fi; rm -f '$RUN_PGID'; fi" >/dev/null 2>&1 || true
}

_KEEP_RUN=0
_cleanup() { [ "$_KEEP_RUN" = 1 ] || stop_run; }
trap _cleanup EXIT
trap 'exit 130' INT TERM

# RViz: per-run copy of the config with voxel display size = voxel_resolution (display only).
_HERE="$(cd "$(dirname "$0")" && pwd)"
_RVIZ_TMP="/tmp/far_rviz_${ITER}.rviz"
if python3 "$_HERE/fit_rviz_voxel_size.py" "$_HERE/../planning/recon_planner/config/plan_d_recon.rviz" \
     "$_RVIZ_TMP" "$VOXRES" >/dev/null && docker cp "$_RVIZ_TMP" "$FAR_DOCKER:$_RVIZ_TMP" >/dev/null 2>&1; then
  BASE="$BASE rviz_config:=$_RVIZ_TMP"
fi
for attempt in 1 2 3; do
  echo "[$ITER] attempt $attempt: stop own previous run + hard reset..."
  stop_run
  dex "rm -f -- '$RUN_LOG'" >/dev/null 2>&1 || true
  # Hard reset and placement in one exec: (1) simPause(False) first, since the previous run may
  #   still be paused and resetting a paused sim can deadlock the UE game thread; (2) reset() for a
  #   fresh run; (3) disarm motors before reset.
  dex "export PYTHONPATH=$FAR_PYCLIENT:\$PYTHONPATH; python3 - <<PY
import airsim,time
c=airsim.MultirotorClient(); c.confirmConnection()
c.simPause(False)
try:
  c.enableApiControl(True); c.armDisarm(False); c.enableApiControl(False)
except Exception as e: print('warn motors:',e)
c.reset(); c.simPause(False)
time.sleep(1.5)
c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(${SY},${SX},-${SZ}), airsim.to_quaternion(0,0,0)), True)
time.sleep(0.3)
p=c.getMultirotorState().kinematics_estimated.position
print('hard reset + start@ENU(${SX},${SY},${SZ}) | placed at NED(%.2f, %.2f, %.2f) target z_ned=%.2f'
      % (p.x_val, p.y_val, p.z_val, -${SZ}))
PY"
  dex "mkdir -p ${DUMPDIR%/} ${CAPDIR%/}"
  # Launch in its own session/process group and record its pid as the group id. The
  # pidfile is the only cleanup handle used later.
  docker exec -d -e FAR_CORE="${FAR_CORE:-cxx}" -e DISPLAY="$FAR_DISPLAY" "$FAR_DOCKER" bash -lc \
    "export PYTHONPATH=$FAR_PYCLIENT:\$PYTHONPATH; export PYTHONUNBUFFERED=1; export DISPLAY='$FAR_DISPLAY'; source /opt/ros/noetic/setup.bash; source $FAR_WS/devel/setup.bash; setsid roslaunch airsim360_bridge plan_d_airsim360.launch capture_run_name:=${ITER} $BASE $FRONTIER $EXTRA > '$RUN_LOG' 2>&1 & p=\$!; _st=\$(sed 's/^[^)]*) //' /proc/\$p/stat 2>/dev/null | awk '{print \$20}'); echo \"\$p \$_st\" > '$RUN_PGID'; wait \$p"
  # Wait for take-off: 8 s, then check every 3 s until distance > MOVE_OK (gives up after ~56 s and retries)
  sleep 8
  for _w in $(seq 1 16); do
    _P=$(dex "export PYTHONPATH=$FAR_PYCLIENT:\$PYTHONPATH; python3 -c \"import airsim,math; c=airsim.MultirotorClient(); p=c.getMultirotorState().kinematics_estimated.position; print('DIST=%.1f'%math.hypot(p.x_val-(${SY}),p.y_val-(${SX})))\" 2>/dev/null" | grep -oE 'DIST=[0-9.]+' | cut -d= -f2)
    if python3 -c "import sys; sys.exit(0 if float('${_P:-0}')>${MOVE_OK} else 1)" 2>/dev/null; then break; fi
    sleep 3
  done
  P=$(dex "export PYTHONPATH=$FAR_PYCLIENT:\$PYTHONPATH; python3 -c \"import airsim,math; c=airsim.MultirotorClient(); p=c.getMultirotorState().kinematics_estimated.position; print('DIST=%.1f'%math.hypot(p.x_val-(${SY}),p.y_val-(${SX})))\" 2>/dev/null" | grep -oE 'DIST=[0-9.]+' | cut -d= -f2)
  echo "[$ITER] drone ${P} m from start"
  if python3 -c "import sys; sys.exit(0 if float('${P:-0}')>${MOVE_OK} else 1)" 2>/dev/null; then
    echo "[$ITER] MOVING ok (frontier planner started)"
    echo "[$ITER] capture dir = ${CAPDIR}${ITER}/ (named by capture_run_name)"
    _KEEP_RUN=1
    exit 0
  fi
  echo "[$ITER] STUCK, retry..."
  stop_run
done
echo "[$ITER] FAILED to move"; exit 1
