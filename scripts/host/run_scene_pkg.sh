#!/usr/bin/env bash
# ============================================================================
# run_scene_pkg.sh — run one scene end to end through scripts/run_far.sh with a
# packaged UE scene (host-side orchestration; complements run_far.sh, which
# assumes the UE package is already running on RPC 41451).
#
#   1. lock the run name (a second run with the same iter exits 9)
#   2. archive only this run's previous exact outputs (never other run names
#      that share a prefix, e.g. run10 when the run is run1); archive failures
#      abort before any deletion and leave the originals in place
#   3. launch the packaged UE scene (RT/Lumen off), recording its pid/group
#   4. copy the scene GT npz into the container workspace (if GT_SRC has it)
#   5. bash scripts/run_far.sh <scene> <iter> --start N
#   6. wait for EXPLORATION COMPLETE / MELTDOWN / timeout / process death
#   7. wait for the completion dumps (cloud/traj) to land, then stop the run
#   8. copy captures + exact dumps out to $CAP_OUT/<iter>/
#   9. validate DONE, copy return codes and the cloud/traj NPZ structure;
#      any failure/timeout/corruption returns a nonzero status
#  10. every locked invocation writes $CAP_OUT/<iter>.meta.json with scene,
#      effective depth source, precapture, start pose, status and timestamps
#  11. installs configs/simulator/settings.json to ~/Documents/AirSim/settings.json
#      when missing and launches the UE package from configs/simulator/ so the
#      bundled AirLib/Config/SE3Controller.json is found
#
# Usage: bash run_scene_pkg.sh <scene> [iter] [start_n]
# Required env:
#   PKG_ROOT   directory holding the UE packages (<PKG_ROOT>/<scene>/Linux/AirSim360.sh)
# Optional env:
#   FAR_DOCKER (far_noetic)  FAR_REPO (repo root)  FAR_WS (/root/far_ws)
#   CAPDIR ($FAR_WS/captures)  DUMPDIR ($FAR_WS/delivery)
#   FAR_SCENES_FILE ($FAR_REPO/configs/scenes/far26.yaml)
#   FAR_PYCLIENT (/root/far_ws/repo/planning/airsim360_pythonclient)
#   GT_SRC ($FAR_REPO/benchmark_gt/far26)  CAP_OUT (./runs)
#   TMO (3600)  PKG_TMO (420)  RVIZ_ON (true)  PKG_DISP (inherits $DISPLAY, then :1)
#   PKG_FLAGS (-windowed -ResX=1280 -ResY=720 -unattended)  DUMP_GRACE (20)
#   EXTRA (extra run_far.sh args)
# ============================================================================
set -u
SCENE="${1:?usage: run_scene_pkg.sh <scene> [iter] [start_n]}"
ITER="${2:-${SCENE}_run}"
START_N="${3:-1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
FAR_REPO="${FAR_REPO:-$(cd "$HERE/../.." && pwd)}"
FAR_DOCKER="${FAR_DOCKER:-far_noetic}"
FAR_WS="${FAR_WS:-/root/far_ws}"
FAR_PYCLIENT="${FAR_PYCLIENT:-/root/far_ws/repo/planning/airsim360_pythonclient}"
CAPDIR="${CAPDIR:-$FAR_WS/captures}"
DUMPDIR="${DUMPDIR:-$FAR_WS/delivery}"
CAPDIR="${CAPDIR%/}"
DUMPDIR="${DUMPDIR%/}"
FAR_SCENES_FILE="${FAR_SCENES_FILE:-$FAR_REPO/configs/scenes/far26.yaml}"
GT_SRC="${GT_SRC:-$FAR_REPO/benchmark_gt/far26}"
CAP_OUT="${CAP_OUT:-$PWD/runs}"
PKG_ROOT="${PKG_ROOT:?set PKG_ROOT to the directory holding the UE scene packages}"
PKG_DIR="${PKG_DIR:-$PKG_ROOT/$SCENE}"
PKG_DISP="${PKG_DISP:-${DISPLAY:-:1}}"
PKG_FLAGS="${PKG_FLAGS:--windowed -ResX=1280 -ResY=720 -unattended}"
RT_INI="-ini:Engine:[/Script/Engine.RendererSettings]:r.RayTracing=False"
RT_CMD="-execcmds=r.DynamicGlobalIlluminationMethod 0, r.Lumen.DiffuseIndirect.Allow 0, r.Lumen.Reflections.Allow 0, r.ReflectionMethod 0, r.Streaming.PoolSize 600, r.Streaming.LimitPoolSizeToVRAM 1"
TMO="${TMO:-3600}"
PKG_TMO="${PKG_TMO:-420}"
RVIZ_ON="${RVIZ_ON:-true}"
DUMP_GRACE="${DUMP_GRACE:-20}"
EXTRA="${EXTRA:-}"
mkdir -p "$CAP_OUT"

log() { echo "[scene $(date '+%H:%M:%S')] $*"; }
dex() { docker exec "$FAR_DOCKER" bash -lc "$1"; }
port_busy() { ss -tln 2>/dev/null | grep -q ':41451 '; }

RUN_PGID="/tmp/far_run_${ITER}.pgid"
RUN_LOG="/tmp/${ITER}.log"
LOCK_FILE="/tmp/far_run_${ITER}.lock"
META="$CAP_OUT/${ITER}.meta.json"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
PKG_PID=""
STOPPED=0
LOCKED=0
ROS_LAUNCHED=0
FINAL_OK=0
INTERRUPTED=0
ERROR=""
META_STATUS="running"

# Decide the effective run mode from the extra launch arguments (same logic as
# run_far.sh / the launch file defaults: gt + precapture false by default).
DEPTH_SOURCE=gt
case " $EXTRA " in
  *recon_depth_source:=vggt*) DEPTH_SOURCE=vggt ;;
esac
PRECAPTURE=false
if printf ' %s ' "$EXTRA" | grep -Eq 'precapture_enable:=(true|True|TRUE|1)( |$)'; then
  PRECAPTURE=true
fi

# Start pose from far_params.py (the same values run_far.sh exports to roslaunch).
START_SX=""; START_SY=""; START_SZ=""
if _pose=$(python3 "$FAR_REPO/scripts/far_params.py" --scene "$SCENE" --start "$START_N" 2>/dev/null); then
  while read -r _tok; do
    case "$_tok" in
      SX=*) START_SX="${_tok#SX=}" ;; SY=*) START_SY="${_tok#SY=}" ;; SZ=*) START_SZ="${_tok#SZ=}" ;;
    esac
  done < <(printf '%s\n' "$_pose" | sed -n 's/^export //p' | tr ' ' '\n')
fi

write_meta() {
  [ "$LOCKED" = 1 ] || return 0
  FAR_META_PATH="$META" FAR_META_SCENE="$SCENE" FAR_META_ITER="$ITER" \
  FAR_META_START_N="$START_N" FAR_META_SX="$START_SX" FAR_META_SY="$START_SY" FAR_META_SZ="$START_SZ" \
  FAR_META_DEPTH="$DEPTH_SOURCE" FAR_META_PRECAP="$PRECAPTURE" FAR_META_STATUS="$META_STATUS" \
  FAR_META_COMPLETED="$([ "$FINAL_OK" = 1 ] && echo 1 || echo 0)" FAR_META_ERROR="$ERROR" \
  FAR_META_STARTED="$STARTED_AT" FAR_META_EXIT="$1" \
  python3 - <<'PY'
import datetime, json, math, os, tempfile
def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None
meta = {
    'scene': os.environ['FAR_META_SCENE'],
    'iter': os.environ['FAR_META_ITER'],
    'start': int(os.environ['FAR_META_START_N']),
    'start_enu': [num(os.environ['FAR_META_SX']), num(os.environ['FAR_META_SY']), num(os.environ['FAR_META_SZ'])],
    'depth_source': os.environ['FAR_META_DEPTH'],
    'precapture': os.environ['FAR_META_PRECAP'] == 'true',
    'status': os.environ['FAR_META_STATUS'],
    'completed': os.environ['FAR_META_COMPLETED'] == '1',
    'exit_code': int(os.environ['FAR_META_EXIT']),
    'error': os.environ.get('FAR_META_ERROR') or None,
    'started_at': os.environ['FAR_META_STARTED'],
    'finished_at': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
}
path = os.environ['FAR_META_PATH']
fd, tmp = tempfile.mkstemp(prefix='.run_meta.', dir=os.path.dirname(path) or '.')
with os.fdopen(fd, 'w') as f:
    json.dump(meta, f, indent=2, sort_keys=True)
    f.write('\n')
os.replace(tmp, path)
PY
}

# One writer per run name. The lock is held on FD 9 for the lifetime of the
# script; child processes close it (9>&-) so it is released on exit.
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[scene] another run named $ITER is already active; refusing to interfere" >&2
  exit 9
fi
LOCKED=1
export FAR_RUN_LOCK_HELD=1
write_meta 0

stop_own_ros() {
  # Match both the roslaunch cmdline and the recorded process start time, so a
  # stale pidfile cannot kill an unrelated process or a newer instance.
  docker exec "$FAR_DOCKER" bash -lc "if [ -s '$RUN_PGID' ]; then read -r p _st _rest < '$RUN_PGID'; if [ -n \"\$p\" ] && [ -n \"\$_st\" ] && [ -r \"/proc/\$p/cmdline\" ] && tr '\\0' ' ' < \"/proc/\$p/cmdline\" | grep -q 'plan_d_airsim360'; then _cur=\$(sed 's/^[^)]*) //' \"/proc/\$p/stat\" 2>/dev/null | awk '{print \$20}'); if [ \"\$_cur\" = \"\$_st\" ]; then kill -TERM -- -\$p 2>/dev/null || kill -TERM \$p 2>/dev/null || true; for i in \$(seq 1 20); do kill -0 \$p 2>/dev/null || break; sleep 0.25; done; kill -KILL -- -\$p 2>/dev/null || true; fi; fi; rm -f '$RUN_PGID'; fi" >/dev/null 2>&1 || true
}
stop_pkg() {
  if [ -n "$PKG_PID" ]; then
    kill -TERM -- "-$PKG_PID" 2>/dev/null || kill -TERM "$PKG_PID" 2>/dev/null || true
    local i=0; while kill -0 "$PKG_PID" 2>/dev/null && [ $i -lt 40 ]; do sleep 0.25; i=$((i+1)); done
    kill -KILL -- "-$PKG_PID" 2>/dev/null || kill -KILL "$PKG_PID" 2>/dev/null || true
    wait "$PKG_PID" 2>/dev/null || true
    PKG_PID=""
  fi
}
cleanup() {
  [ "$STOPPED" = 1 ] && return 0
  STOPPED=1
  if [ "$ROS_LAUNCHED" = 1 ]; then stop_own_ros; fi
  stop_pkg
}
on_exit() {
  rc=$?
  cleanup
  if [ "$LOCKED" = 1 ]; then
    if [ "$FINAL_OK" = 1 ] && [ "$rc" -eq 0 ]; then
      META_STATUS=done
    elif [ "$INTERRUPTED" = 1 ] || [ "$rc" -eq 130 ]; then
      META_STATUS=interrupted
    else
      META_STATUS=failed
    fi
    write_meta "$rc" || true
    if [ -f "$META" ]; then
      if [ -d "$CAP_OUT/$ITER" ]; then cp -f "$META" "$CAP_OUT/$ITER/run_meta.json" 2>/dev/null || true; fi
      docker cp "$META" "$FAR_DOCKER:$DUMPDIR/${ITER}.meta.json" >/dev/null 2>&1 || true
    fi
  fi
}
on_signal() {
  log "interrupted"
  INTERRUPTED=1
  echo "$SCENE,$ITER,INTERRUPTED" >> "$CAP_OUT/runs.csv"
  cleanup
  exit 130
}
trap on_exit EXIT
trap on_signal INT TERM

log "scene=$SCENE iter=$ITER start=$START_N display=$PKG_DISP rviz=$RVIZ_ON"
if [ "$DEPTH_SOURCE" = vggt ]; then
  log "depth source: vggt (FAR reconstruction service)"
else
  log "depth source: gt (simulator/GT depth; not a full FAR reconstruction run)"
fi

SH="$PKG_DIR/Linux/AirSim360.sh"
[ -x "$SH" ] || { ERROR="no_package"; log "no package (or not executable): $SH"; exit 3; }
SH="$(cd "$(dirname "$SH")" && pwd)/$(basename "$SH")"
if port_busy; then
  ERROR="port_busy"
  log "RPC port 41451 is already in use by another process; refusing to kill it"
  exit 6
fi

# Simulator runtime configuration: settings.json is read by the simulator from
# ~/Documents/AirSim/settings.json; SE3Controller.json is searched relative to
# the UE process working directory. Install the default settings only when
# none exists and launch the package from configs/simulator so the shipped
# tuned SE3 gains are found.
SIM_CFG_DIR="$FAR_REPO/configs/simulator"
AIRSIM_SETTINGS="$HOME/Documents/AirSim/settings.json"
if [ ! -f "$AIRSIM_SETTINGS" ]; then
  if [ ! -f "$SIM_CFG_DIR/settings.json" ]; then
    ERROR="missing_simulator_settings_template"
    log "missing $SIM_CFG_DIR/settings.json"
    exit 11
  fi
  mkdir -p "$(dirname "$AIRSIM_SETTINGS")" && cp "$SIM_CFG_DIR/settings.json" "$AIRSIM_SETTINGS" || {
    ERROR="install_simulator_settings_failed"
    log "failed to install simulator settings to $AIRSIM_SETTINGS"
    exit 11
  }
  log "installed default simulator settings -> $AIRSIM_SETTINGS"
fi
if [ ! -f "$SIM_CFG_DIR/AirLib/Config/SE3Controller.json" ]; then
  ERROR="missing_se3_controller_config"
  log "missing $SIM_CFG_DIR/AirLib/Config/SE3Controller.json"
  exit 12
fi

# Archive previous exact artifacts (if any) instead of deleting user results or
# touching other run names. Only paths for exactly $ITER are considered.
# Any archive failure aborts before cleanup; originals stay untouched.
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
ARCH="$CAP_OUT/.archive/${ITER}.${STAMP}"
ARCHIVE_MOVED=()
restore_archive() {
  local rel dst
  for rel in "${ARCHIVE_MOVED[@]}"; do
    dst="$ARCH/$(basename "$rel")"
    if [ -e "$dst" ] && [ ! -e "$rel" ]; then mv "$dst" "$rel" 2>/dev/null || true; fi
  done
}
archive_fail() {
  restore_archive
  ERROR="archive_failed"
  log "archive failed: $1; originals preserved, cleanup skipped"
  exit 10
}
archive_prior() {
  local rel
  mkdir -p "$ARCH" || archive_fail "cannot create $ARCH"
  for rel in "$CAP_OUT/$ITER" "$CAP_OUT/${ITER}_cap"; do
    if [ -e "$rel" ] || [ -L "$rel" ]; then
      mv "$rel" "$ARCH/$(basename "$rel")" || archive_fail "cannot move $rel"
      ARCHIVE_MOVED+=("$rel")
      log "archived previous local output: $(basename "$rel") -> $ARCH/"
    fi
  done
  local had_c=0
  for rel in "$CAPDIR/$ITER" "$DUMPDIR/${ITER}.npz" "$DUMPDIR/${ITER}_cloud.npz" "$DUMPDIR/${ITER}_traj.npz" "$DUMPDIR/${ITER}.csv"; do
    if docker exec "$FAR_DOCKER" test -e "$rel" 2>/dev/null; then
      if [ $had_c -eq 0 ]; then
        mkdir -p "$ARCH/container" || archive_fail "cannot create $ARCH/container"
      fi
      docker cp "$FAR_DOCKER:$rel" "$ARCH/container/" >/dev/null 2>&1 || archive_fail "docker cp $rel"
      had_c=1
    fi
  done
  [ $had_c -eq 1 ] && log "archived previous container artifacts -> $ARCH/container/" || true
}
archive_prior
dex "rm -rf -- '$CAPDIR/$ITER' '$DUMPDIR/${ITER}.npz' '$DUMPDIR/${ITER}_cloud.npz' '$DUMPDIR/${ITER}_traj.npz' '$DUMPDIR/${ITER}.csv' '$RUN_LOG' '$RUN_PGID'"; rc=$?
if [ $rc -ne 0 ]; then ERROR="clean_failed"; log "failed to clean exact previous artifacts (rc=$rc)"; exit 7; fi
# Stop a leftover planner from an older run of the same name only after the
# checks above pass, so early failures cannot touch existing processes.
stop_own_ros

log "launch package $SCENE ($PKG_DIR)"
PKG_LOG="$CAP_OUT/${ITER}.ue_pkg.log"
(
  cd "$SIM_CFG_DIR" || exit 1
  DISPLAY="$PKG_DISP" exec setsid bash "$SH" $PKG_FLAGS "$RT_INI" "$RT_CMD" "-settings=$SIM_CFG_DIR/settings.json"
) > "$PKG_LOG" 2>&1 9>&- &
PKG_PID=$!
T0=$(date +%s)
ok=0
while [ $(( $(date +%s) - T0 )) -lt "$PKG_TMO" ]; do
  if ! kill -0 "$PKG_PID" 2>/dev/null; then ERROR="ue_exited"; log "UE package exited before RPC came up (see $PKG_LOG)"; exit 4; fi
  if dex "export PYTHONPATH=$FAR_PYCLIENT:\$PYTHONPATH; timeout 6 python3 -c 'import airsim; airsim.MultirotorClient().confirmConnection()'" >/dev/null 2>&1; then ok=1; break; fi
  sleep 4
done
[ $ok -eq 1 ] || { ERROR="rpc_timeout"; log "package RPC timeout (see $PKG_LOG)"; exit 4; }
log "RPC up after $(( $(date +%s) - T0 ))s"

# Copy this scene's GT into the container workspace at the path the selected
# scene file expects (works for both far26/ and <scene>/ layouts). An explicit
# GT_SRC overrides the host source file.
GT_DEST=$(FAR_SCENES="$FAR_SCENES_FILE" FAR_WS="$FAR_WS" python3 "$FAR_REPO/scripts/far_params.py" --scene "$SCENE" 2>/dev/null | sed -n 's/^export GT=//p')
GT_SRC_FILE=""
if [ -n "${GT_SRC:-}" ]; then
  for cand in "$GT_SRC/${SCENE}_gt_official.npz" "$GT_SRC/$SCENE/${SCENE}_gt_official.npz"; do
    [ -f "$cand" ] && { GT_SRC_FILE="$cand"; break; }
  done
fi
if [ -z "$GT_SRC_FILE" ] && [ -n "$GT_DEST" ]; then
  case "$GT_DEST" in
    "$FAR_WS"/*) GT_SRC_FILE="$FAR_REPO/${GT_DEST#$FAR_WS/}" ;;
    /*) GT_SRC_FILE="" ;;
    *) GT_SRC_FILE="$FAR_REPO/$GT_DEST" ;;
  esac
fi
if [ -n "$GT_DEST" ] && [ -f "$GT_SRC_FILE" ]; then
  dex "mkdir -p \"$(dirname "$GT_DEST")\"" 2>/dev/null
  docker cp "$GT_SRC_FILE" "$FAR_DOCKER:$GT_DEST" >/dev/null 2>&1 || true
fi
LAUNCH_LOG="/tmp/far_launch_${ITER}_$$.log"
log "run_far.sh $SCENE $ITER --start $START_N"
ROS_LAUNCHED=1
FAR_DOCKER="$FAR_DOCKER" FAR_REPO="$FAR_REPO" FAR_WS="$FAR_WS" \
  CAPDIR="$CAPDIR" DUMPDIR="$DUMPDIR" FAR_PYCLIENT="$FAR_PYCLIENT" \
  FAR_SCENES="$FAR_SCENES_FILE" RVIZ_ON="$RVIZ_ON" DISPLAY="$PKG_DISP" FAR_DISPLAY="$PKG_DISP" \
  FAR_RUN_LOCK_HELD=1 \
  bash "$FAR_REPO/scripts/run_far.sh" "$SCENE" "$ITER" ${EXTRA:+"$EXTRA"} --start "$START_N" > "$LAUNCH_LOG" 2>&1 9>&-
rc=$?
if [ $rc -ne 0 ]; then
  ERROR="launch_failed"
  log "run_far.sh failed rc=$rc (see $LAUNCH_LOG)"
  echo "$SCENE,$ITER,LAUNCH_FAIL" >> "$CAP_OUT/runs.csv"
  mkdir -p "$CAP_OUT/$ITER"; cp "$LAUNCH_LOG" "$CAP_OUT/$ITER/launch.log" 2>/dev/null || true
  exit 5
fi

t0=$(date +%s); wc=1; ST=""
while [ $(( $(date +%s) - t0 )) -lt $TMO ]; do
  if dex "grep -qE 'EXPLORATION COMPLETE' '$RUN_LOG' 2>/dev/null"; then wc=0; break; fi
  if dex "grep -q 'MELTDOWN' '$RUN_LOG' 2>/dev/null"; then wc=2; break; fi
  if ! dex "read -r p _st _rest < '$RUN_PGID' 2>/dev/null; [ -n \"\$p\" ] && [ -n \"\$_st\" ] && kill -0 \$p 2>/dev/null && tr '\\0' ' ' < /proc/\$p/cmdline | grep -q 'plan_d_airsim360' && [ \"\$(sed 's/^[^)]*) //' /proc/\$p/stat 2>/dev/null | awk '{print \$20}')\" = \"\$_st\" ]"; then wc=3; break; fi
  sleep 5
done
case $wc in 0) ST=DONE;; 2) ST=MELTDOWN;; 3) ST=PROC_DEAD;; *) ST=TIMEOUT;; esac
# Grace wait after COMPLETE: cloud/traj dumps land once on exploration_done. Wait
# until both files exist (or the cap) before stopping the node.
if [ "$wc" -eq 0 ]; then
  g0=$(date +%s)
  while [ $(( $(date +%s) - g0 )) -lt "$DUMP_GRACE" ]; do
    if dex "test -f '$DUMPDIR/${ITER}_cloud.npz' && test -f '$DUMPDIR/${ITER}_traj.npz' && grep -qE 'trajectory dumped' '$RUN_LOG'" 2>/dev/null; then break; fi
    sleep 1
  done
  log "dump grace wait $(( $(date +%s) - g0 ))s"
fi
log "result=$ST after $(( $(date +%s) - t0 ))s"
cleanup

# Copy captures + exact dumps out; check every return code.
mkdir -p "$CAP_OUT/$ITER"
CP_OK=1
if dex "test -d '$CAPDIR/$ITER'" 2>/dev/null; then
  rm -rf "$CAP_OUT/${ITER}_cap"
  docker cp "$FAR_DOCKER:$CAPDIR/$ITER" "$CAP_OUT/${ITER}_cap" || CP_OK=0
fi
for name in "${ITER}.npz" "${ITER}_cloud.npz" "${ITER}_traj.npz" "${ITER}.csv"; do
  if dex "test -e '$DUMPDIR/$name'" 2>/dev/null; then
    docker cp "$FAR_DOCKER:$DUMPDIR/$name" "$CAP_OUT/$ITER/$name" || CP_OK=0
  fi
done
if dex "test -e '$RUN_LOG'" 2>/dev/null; then
  docker cp "$FAR_DOCKER:$RUN_LOG" "$CAP_OUT/$ITER/capture.log" || CP_OK=0
fi
cp "$LAUNCH_LOG" "$CAP_OUT/$ITER/launch.log" 2>/dev/null || true
[ $CP_OK -eq 1 ] || { log "one or more artifact copies failed"; [ "$ST" = DONE ] && ST=COPY_FAIL; }

# Validate presence and structure of cloud/traj (numpy allow_pickle=False)
# inside the planner container, where NumPy is part of the image.
VALID=1
docker exec -i "$FAR_DOCKER" python3 - "$DUMPDIR" "$ITER" <<'PY' || VALID=0
import os, sys
import numpy as np
d, it = sys.argv[1], sys.argv[2]
cf, tf = os.path.join(d, it + '_cloud.npz'), os.path.join(d, it + '_traj.npz')
for p in (cf, tf):
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        print('[validate] missing/empty:', p); sys.exit(1)
try:
    with np.load(cf, allow_pickle=False) as z:
        pts = np.asarray(z['points'])
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0 or not np.isfinite(pts).all():
        print('[validate] invalid cloud points:', pts.shape); sys.exit(1)
    with np.load(tf, allow_pickle=False) as z:
        poses = np.asarray(z['poses']); path = np.asarray(z['total_path_m'])
    if poses.ndim != 2 or poses.shape[0] == 0 or poses.shape[1] < 3 or not np.isfinite(poses).all():
        print('[validate] invalid traj poses:', poses.shape); sys.exit(1)
    if path.size != 1 or not np.isfinite(path).all() or float(path.reshape(())) < 0:
        print('[validate] invalid total_path_m'); sys.exit(1)
except Exception as e:
    print('[validate] unreadable npz:', repr(e)); sys.exit(1)
print('[validate] ok cloud=%d traj_vp=%d path=%.1fm' % (pts.shape[0], poses.shape[0], float(path.reshape(()))))
PY
if [ $VALID -eq 0 ] && [ "$ST" = DONE ]; then ST=INVALID; fi

log "artifacts copied to $CAP_OUT/$ITER"
echo "$SCENE,$ITER,$ST" >> "$CAP_OUT/runs.csv"
if [ "$ST" = DONE ] && [ $CP_OK -eq 1 ] && [ $VALID -eq 1 ]; then
  FINAL_OK=1
  exit 0
fi
ERROR="run_$ST"
exit 8
