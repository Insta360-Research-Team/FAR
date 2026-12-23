#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""far_params.py: derive all scale-dependent planner parameters from the task box B.

Reads the official task box B of each scene from $FAR_SCENES (default
configs/scenes/macarons.yaml; FAR26 uses configs/scenes/far26.yaml):
    L     = vol(B)^(1/3)                  # characteristic length (m)
    rho   = alpha*L  (alpha = 0.0273)     # voxel resolution
    r     = gamma*L  (gamma = 20/165 .. 40/165)  # viewpoint ring radius (also z offset)
    d_ret = eps*L    (eps = 60/165)       # retirement distance for unobservable frontiers
    free carving range = min(sens_range, 0.8*L); sensing range = 130 m
    flight box = B padded by 10 m in XY, top raised by 50 m (bottom = B bottom)
Coefficient anchor: colosseum (rho=4.5, r=20/40, d_ret=60 at L=165).
Output: shell export lines (SCENE/VOXRES/RANGE/RFREE/DINVR/VP_*/ZMAX/GT/BBOX/WPMINSTEP)
consumed by scripts/run_far.sh, which then calls scripts/run_frontier.sh.
"""
import argparse
import math
import os
import re
import sys

ALPHA = 0.0273          # rho = alpha*L
GAMMA_MIN = 20 / 165     # r_min coefficient (colosseum 20/165)
GAMMA_MAX = 40 / 165     # r_max coefficient (colosseum 40/165)
EPS_RET = 60 / 165       # d_ret coefficient (colosseum 60/165)
FREE_K = 0.8             # free carving range = min(sens_range, 0.8L)
SENS_RANGE = 130.0       # sensing/scoring range (m, all scenes)
# Global caps tied to the fixed sensor range (large-L scenes only; colosseum/bridge unchanged):
#  * d_ret must stay below the sensing range — otherwise "within d_ret but unseen" retires
#    frontier voxels the sensor could not even reach (miami/trainstation/nimikko default runs).
#  * viewpoint ring radius / height offset must stay inside the sensing range envelope
#    (sqrt(r^2 + z_off^2) <= ~0.71*RANGE when r_max = z_off_max = 0.5*RANGE).
DET_RANGE_CAP = 0.8      # d_ret <= DET_RANGE_CAP * SENS_RANGE
VP_RADIUS_CAP = 0.5      # r_max (and z_off_max) <= VP_RADIUS_CAP * SENS_RANGE
XY_PAD = 10.0            # flight box XY padding (m)
Z_PAD = 50.0             # flight box top = B top + this (m)
WP_MIN_STEP = 5.0        # minimum distance between consecutive waypoints (m)

CFG = os.environ.get('FAR_SCENES') or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'configs', 'scenes', 'macarons.yaml')


def load_scenes(path=None):
    """Minimal parser for the fixed-schema yaml (no PyYAML): keys official_box/gt/package/starts per scene."""
    path = path or CFG
    scenes, cur = {}, None
    for line in open(path, encoding='utf-8'):
        s = line.strip()
        if not s or s.startswith('#') or s == '---':
            continue
        m = re.match(r'^([a-z_0-9]+):$', s)
        if m:
            cur = m.group(1)
            scenes[cur] = {}
            continue
        m = re.match(r'^(official_box|gt|package|starts):\s*(.*)$', s)
        if m and cur is not None:
            k, v = m.group(1), m.group(2).strip()
            if k == 'official_box':
                scenes[cur][k] = [float(x) for x in re.findall(r'-?[\d.]+', v)]
            elif k == 'starts':
                rows = re.findall(r'\[([^\[\]]+)\]', v)
                scenes[cur][k] = [[float(x) for x in r.split(',')] for r in rows]
            else:
                scenes[cur][k] = v
    return scenes


def derive(scene, cfg=None):
    c = (cfg or load_scenes()).get(scene)
    if c is None:
        sys.exit('unknown scene %s (available: %s)' % (scene, ' '.join(sorted(load_scenes()))))
    box = c['official_box']
    lo, hi = box[:3], box[3:]
    L = (max(1e-9, (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]))) ** (1 / 3)
    r_min_raw, r_max_raw = GAMMA_MIN * L, GAMMA_MAX * L
    vp_cap = VP_RADIUS_CAP * SENS_RANGE
    if r_max_raw > vp_cap:       # scale ring radius + height offset together, keep their ratio
        _s = vp_cap / r_max_raw
        r_min_raw *= _s
        r_max_raw *= _s
    r_min, r_max = round(r_min_raw, 1), round(r_max_raw, 1)
    d_ret = min(int(round(EPS_RET * L)), int(round(DET_RANGE_CAP * SENS_RANGE)))
    zmax = int(round(hi[2] + Z_PAD))   # run_frontier.sh uses ZMAX in shell arithmetic, so it must be an integer
    bbox = 'bbox_min_x:=%.2f bbox_max_x:=%.2f bbox_min_y:=%.2f bbox_max_y:=%.2f bbox_min_z:=%.2f bbox_max_z:=%.2f' % (
        lo[0] - XY_PAD, hi[0] + XY_PAD, lo[1] - XY_PAD, hi[1] + XY_PAD, lo[2], zmax)
    ws = os.environ.get('FAR_WS', '/root/far_ws')    # workspace root inside the roslaunch container (must contain benchmark_gt)
    d = {
        'SCENE': scene, 'VOXRES': round(ALPHA * L, 3), 'RANGE': SENS_RANGE,
        'RFREE': min(SENS_RANGE, round(FREE_K * L)),
        'DINVR': d_ret,
        'VP_RMIN': r_min, 'VP_RMAX': r_max, 'VP_ZOMIN': r_min, 'VP_ZOMAX': r_max,
        'ZMAX': zmax,
        'GT': c['gt'] if os.path.isabs(c['gt']) else '%s/%s' % (ws, c['gt']),
        'BBOX': '"%s"' % bbox,
        'FRONTIER': '""', 'WPMINSTEP': WP_MIN_STEP,
    }
    return d, L, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True)
    ap.add_argument('--start', type=int, help='use the N-th fixed start of the scene (1-5)')
    a = ap.parse_args()
    d, L, c = derive(a.scene)
    print('# L=%.2f m  ρ=%.3f  r=%.1f/%.1f  d_ret=%d  free=%.0f  range=%.0f'
          % (L, d['VOXRES'], d['VP_RMIN'], d['VP_RMAX'], d['DINVR'], d['RFREE'], d['RANGE']))
    for k, v in d.items():
        print('export %s=%s' % (k, v))
    if a.start:
        if not 1 <= a.start <= len(c['starts']):
            sys.exit('--start out of range: scene has %d starts' % len(c['starts']))
        sx, sy, sz = c['starts'][a.start - 1]
        print('export SX=%.2f SY=%.2f SZ=%.2f' % (sx, sy, sz))


if __name__ == '__main__':
    main()
