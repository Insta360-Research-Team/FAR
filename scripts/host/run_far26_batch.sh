#!/usr/bin/env bash
# ============================================================================
# run_far26_batch.sh — run all 20 FAR26 scenes sequentially (strict adaptive
# parameters, RViz on) through scripts/host/run_scene_pkg.sh.
#
# Without recon_depth_source:=vggt in EXTRA this is the GT/simulator-depth smoke
# path, not the full FAR reconstruction loop; per-scene logs label the source.
#
# Usage: bash run_far26_batch.sh [tag]        # iter = <scene>_<tag> (default: far26)
# Required env: PKG_ROOT (UE package directory; see run_scene_pkg.sh)
# Optional env: SCENES (override list), START_N (1), TMO, LOG, CAP_OUT, FAR_DOCKER,
#               FAR_WS, RVIZ_ON, PKG_DISP, LOG_DIR
# Exit status: 0 only if every requested scene succeeded; otherwise 1 (with
# success/failure/missing counts printed and written to the batch log).
# ============================================================================
set -u
TAG="${1:-far26}"
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN="$HERE/run_scene_pkg.sh"
: "${PKG_ROOT:?set PKG_ROOT to the directory holding the UE scene packages}"
SCENES="${SCENES:-factory factory_exterior industrial_city industrial_harbour liberty_island \
military_airport newyork_city residential_houses nimikko_japanesecity old_factory \
modular_european_town rome modern_city_environment modern_hospital_leartes \
modular_neighborhood_pack madrid_street suburbs_citypack miami_beach seaside_town trainstation}"
LOG="${LOG:-$PWD/runs/far26_batch_${TAG}.log}"
CAP_OUT="${CAP_OUT:-$PWD/runs}"
mkdir -p "$(dirname "$LOG")" "$CAP_OUT"
echo "[batch] start $(date '+%F %T') tag=$TAG" >> "$LOG"

ok=0; fail=0; interrupted=0; failed_list=""
trap 'interrupted=1' INT TERM
for sc in $SCENES; do
  if [ "$interrupted" -eq 1 ]; then break; fi
  echo "[batch] >>> $sc $(date '+%F %T')" >> "$LOG"
  TMO="${TMO:-3600}" RVIZ_ON="${RVIZ_ON:-true}" PKG_TMO="${PKG_TMO:-420}" CAP_OUT="$CAP_OUT" \
    bash "$RUN" "$sc" "${sc}_${TAG}" "${START_N:-1}" >> "$LOG" 2>&1
  rc=$?
  echo "[batch] <<< $sc rc=$rc $(date '+%F %T')" >> "$LOG"
  if [ $rc -eq 0 ]; then ok=$((ok+1)); else fail=$((fail+1)); failed_list="$failed_list $sc"; fi
done
expected=0; for sc in $SCENES; do expected=$((expected+1)); done
missing=$((expected - ok - fail))
summary="[batch] summary expected=$expected success=$ok failed=$fail missing=$missing interrupted=$interrupted"
[ -n "$failed_list" ] && summary="$summary failed_scenes:$failed_list"
echo "$summary" >> "$LOG"
echo "$summary"
echo "[batch] ALLDONE $(date '+%F %T')" >> "$LOG"
if [ $fail -gt 0 ] || [ $missing -gt 0 ] || [ "$interrupted" -eq 1 ]; then exit 1; fi
exit 0
