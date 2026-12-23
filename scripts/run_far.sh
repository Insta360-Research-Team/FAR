#!/usr/bin/env bash
# ============================================================================
# FAR launcher
# Usage: bash scripts/run_far.sh <scene> [iter] [extra roslaunch args] [--start N]
#   <scene>   = scene name from $FAR_SCENES (default configs/scenes/macarons.yaml;
#               FAR26 uses configs/scenes/far26.yaml)
#   --start N = use the scene's N-th fixed start (1-5; 0,0,20 or the official box
#               corners pulled 15% inward)
# All planner parameters are derived from the task box B by scripts/far_params.py
# and passed to scripts/run_frontier.sh.
# ============================================================================
set -u
SCENE="${1:?usage: run_far.sh <scene> [iter] [extra] [--start N]}"
shift
ITER=""; EXTRA=""; START_N=""
while [ $# -gt 0 ]; do
  case "$1" in
    --start) START_N="${2:?--start needs a number}"; shift 2;;
    *) if [ -z "$ITER" ]; then ITER="$1"; else EXTRA="$EXTRA $1"; fi; shift;;
  esac
done
# Default to the scene's first fixed start (identical to the old (0,0,20) spawn
# for every scene except Neuschwanstein, whose start 1 was moved off the tower).
eval "$(python3 "$(dirname "$0")/far_params.py" --scene "$SCENE" --start "${START_N:-1}" | grep '^export')"
if [ -z "${DRYRUN:-}" ]; then
  case " $EXTRA " in
    *recon_depth_source:=vggt*) echo "[run_far] depth source: vggt (FAR reconstruction service)" ;;
    *) echo "[run_far] depth source: gt (simulator depth smoke; not the full FAR loop)" ;;
  esac
fi
exec bash "$(dirname "$0")/run_frontier.sh" ${ITER:+"$ITER"} ${EXTRA:+"$EXTRA"}
