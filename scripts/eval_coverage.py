#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_coverage.py: score a finished run against the official benchmark GT.

The run already wrote everything needed to be scored, so no simulator and no model
are required here:  ``<run>_cloud.npz`` (accumulated dense reconstruction cloud, ENU
metres) and ``<run>_traj.npz`` (viewpoint poses, ``total_path_m``).  Both are produced
by ``run_frontier.sh`` for every run.

Coverage definition (the official one, ``min(100, raw / visibility_ratio)``):

    raw       share of GT surface points that have a reconstructed point within EPS
    official  raw / visibility_ratio, capped at 100 %

``visibility_ratio`` ships inside each ``benchmark_gt/*.npz``: it is the share of the
scene surface that is visible from *anywhere* inside the official box, i.e. the
denominator the benchmark itself can reach.  Comparing the raw number against the
published tables therefore under-reports by construction; always quote the official
one.  The nearest neighbour is searched GT -> cloud (one tree query for all GT points),
which is the direction the reference evaluator uses.

Usage
-----
    # single run, everything inferred from the dump directory
    python3 scripts/eval_coverage.py --scene colosseum --run colos_vggt_2

    # explicit files, custom threshold, machine-readable output
    python3 scripts/eval_coverage.py --scene colosseum \
        --cloud delivery/colos_vggt_2_cloud.npz \
        --traj  delivery/colos_vggt_2_traj.npz --eps 0.5 1.0 2.0 --json colos.json

    # flat delivery dir or one-level per-run dirs (runs/<iter>/<iter>_cloud.npz)
    python3 scripts/eval_coverage.py --batch ~/far_ws/delivery

    # FAR26 scene set
    FAR_SCENES=configs/scenes/far26.yaml python3 scripts/eval_coverage.py --scene newyork_city --run run1

Dump directory defaults to ``$DUMPDIR``, then ``./delivery``.
Requires numpy and scipy (already needed by the planner).
"""
from __future__ import print_function

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from far_params import load_scenes   # noqa: E402  (same directory, no PyYAML needed)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS_DEFAULT = 1.0


def score(cloud, gt, eps_list):
    """Raw / official coverage of one cloud against one GT point set."""
    tree = cKDTree(cloud)
    # distance_upper_bound keeps the query cheap on large clouds: anything farther comes
    # back as inf, which compares False against every eps. The mean is over all GT points,
    # never over the matched subset (that would be 100 % by construction).
    d, _ = tree.query(gt, k=1, distance_upper_bound=max(eps_list))
    return {float(e): float(np.mean(d < e)) for e in eps_list}


def load_gt(gt_path):
    d = np.load(gt_path, allow_pickle=False)
    return (np.asarray(d['points'], dtype=np.float64).reshape(-1, 3),
            float(d['visibility_ratio']) if 'visibility_ratio' in d else 1.0)


def load_traj(path):
    """(viewpoints, total_path_m). Returns (None, None) when the file is missing."""
    if not path or not os.path.exists(path):
        return None, None
    d = np.load(path, allow_pickle=False)
    vp = int(d['poses'].shape[0]) if 'poses' in d else None
    path_m = float(d['total_path_m']) if 'total_path_m' in d else None
    return vp, path_m


def load_meta(cloud_path):
    """Run metadata written by run_scene_pkg.sh: <iter>.meta.json (delivery) or
    run_meta.json in the per-run directory. Missing metadata -> None (unknown)."""
    base = cloud_path[:-len('_cloud.npz')] if cloud_path.endswith('_cloud.npz') else cloud_path
    for p in (base + '.meta.json', os.path.join(os.path.dirname(cloud_path), 'run_meta.json')):
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    return json.load(f)
            except Exception as exc:
                sys.stderr.write('[warn] unreadable metadata %s: %s\n' % (p, exc))
                return None
    return None


def mode_of(meta):
    """Group label used for means: full_far / gt_smoke / unknown."""
    if not isinstance(meta, dict):
        return 'unknown'
    src = str(meta.get('depth_source') or '').lower()
    pre = meta.get('precapture')
    if src == 'gt':
        return 'gt_smoke'
    if src == 'vggt':
        if pre is True:
            return 'full_far'
        if pre is False:
            return 'vggt_no_precapture'
    return 'unknown'


def failed_of(meta):
    """A run with metadata that did not complete is excluded from means. Runs
    without metadata are legacy/unknown, not failures."""
    if not isinstance(meta, dict):
        return False
    completed = meta.get('completed')
    if isinstance(completed, bool):
        return not completed
    status = str(meta.get('status') or '').lower()
    return status not in ('done', 'completed', 'success', '')


def eval_one(scene, gt_path, cloud_path, traj_path, eps_list, meta=None):
    gt, vr = load_gt(gt_path)
    cloud = np.asarray(np.load(cloud_path, allow_pickle=False)['points'], dtype=np.float64).reshape(-1, 3)
    raw = score(cloud, gt, eps_list)
    vp, path_m = load_traj(traj_path)
    row = {
        'scene': scene,
        'cloud': os.path.abspath(cloud_path),
        'n_cloud': int(cloud.shape[0]),
        'n_gt': int(gt.shape[0]),
        'visibility_ratio': vr,
        'eps_m': [float(e) for e in eps_list],
        'raw_pct': {str(e): 100.0 * raw[float(e)] for e in eps_list},
        # The cap is the benchmark's own reporting convention, not a rounding aid.
        'official_pct': {str(e): min(100.0, 100.0 * raw[float(e)] / vr) if vr > 0 else 0.0
                         for e in eps_list},
        'viewpoints': vp,
        'path_m': path_m,
        'mode': mode_of(meta),
        'failed': failed_of(meta),
        'meta_status': (meta.get('status') if isinstance(meta, dict) else None),
    }
    return row


def print_row(r, main_eps):
    e = str(float(main_eps))
    note = ''
    if r.get('failed'):
        note = '  [failed:%s]' % (r.get('meta_status') or '-')
    elif r.get('mode') == 'unknown':
        note = '  [mode:unknown]'
    print('%-16s cloud=%-8d GT=%-6d vr=%.3f  raw=%6.2f%%  official=%6.2f%%  vp=%-4s path=%s%s'
          % (r['scene'], r['n_cloud'], r['n_gt'], r['visibility_ratio'],
             r['raw_pct'][e], r['official_pct'][e],
             '-' if r['viewpoints'] is None else r['viewpoints'],
             '-' if r['path_m'] is None else '%.0fm' % r['path_m'], note))


def resolve_dumpdir(arg):
    return arg or os.environ.get('DUMPDIR') or os.path.join(REPO, 'delivery')


def match_scene(base, scenes):
    """Match a *_cloud.npz basename to a scene name.

    Scene names must occur as whole tokens (not inside a longer alphanumeric word,
    e.g. 'rome' inside 'chrome'); when several match (factory / old_factory /
    factory_exterior), the longest wins. Returns (scene, hits) with scene None if
    there is no match or an equal-length tie."""
    stem = base[:-len('_cloud.npz')] if base.endswith('_cloud.npz') else base
    hits = [s for s in scenes
            if re.search(r'(?<![a-z0-9])' + re.escape(s) + r'(?![a-z0-9])', stem)]
    if not hits:
        return None, []
    best = max(hits, key=len)
    if sum(1 for s in hits if len(s) == len(best)) != 1:
        return None, hits
    return best, hits


def discover_batch_files(directory):
    """Every *_cloud.npz at the top level or one subdirectory down, deduplicated
    by real path and (device, inode) so hard links/symlinks are scored once."""
    root = os.path.expanduser(directory)
    paths = []
    for pat in ('*_cloud.npz', os.path.join('*', '*_cloud.npz')):
        paths.extend(glob.glob(os.path.join(root, pat)))
    seen_real, seen_inode, unique = set(), set(), []
    for f in sorted(paths):
        if not os.path.isfile(f):
            continue
        real = os.path.realpath(f)
        st = os.stat(f)
        key = (st.st_dev, st.st_ino)
        if real in seen_real or key in seen_inode:
            continue
        seen_real.add(real)
        seen_inode.add(key)
        unique.append(f)
    return unique


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scene', help='scene name from $FAR_SCENES (default configs/scenes/macarons.yaml)')
    ap.add_argument('--gt', help='GT npz (default: the scene entry in $FAR_SCENES)')
    ap.add_argument('--run', help='run name; expands to <dumpdir>/<run>_cloud.npz and _traj.npz')
    ap.add_argument('--cloud', help='accumulated cloud npz (overrides --run)')
    ap.add_argument('--traj', help='trajectory npz (overrides --run)')
    ap.add_argument('--dumpdir', help='where the run dumps live (default $DUMPDIR, then ./delivery)')
    ap.add_argument('--batch', metavar='DIR', help='score every *_cloud.npz in DIR (scene matched by name)')
    ap.add_argument('--eps', type=float, nargs='+', default=[EPS_DEFAULT],
                    help='nearest-neighbour threshold(s) in metres (default 1.0)')
    ap.add_argument('--json', help='write the rows as JSON to this path')
    ap.add_argument('--quiet', action='store_true', help='only the summary line')
    a = ap.parse_args(argv[1:])

    scenes = load_scenes()
    eps_list = sorted(float(e) for e in a.eps)
    main_eps = EPS_DEFAULT if EPS_DEFAULT in eps_list else eps_list[len(eps_list) // 2]
    rows = []
    errors = []

    if a.batch:
        files = discover_batch_files(a.batch)
        if not files:
            sys.exit('no *_cloud.npz under %s' % a.batch)
        for f in files:
            base = os.path.basename(f)
            scene, hit = match_scene(base, scenes)
            if scene is None:
                msg = ('unknown scene' if not hit else
                       'ambiguous scene (matches %s)' % ','.join(sorted(hit)))
                sys.stderr.write('[error] %s: %s\n' % (f, msg))
                errors.append(f)
                continue
            traj = f[:-len('_cloud.npz')] + '_traj.npz'
            if not os.path.exists(traj):
                sys.stderr.write('[warn] %s: trajectory not found (%s)\n' % (f, traj))
            meta = load_meta(f)
            if meta is None:
                sys.stderr.write('[warn] %s: run metadata not found; grouped as unknown\n' % f)
            rows.append(eval_one(scene, os.path.join(REPO, scenes[scene]['gt']), f, traj, eps_list, meta))
    else:
        if not a.scene and not a.gt:
            sys.exit('need --scene (or --gt)')
        if a.scene:
            if a.scene not in scenes:
                sys.exit('unknown scene %s (available: %s)' % (a.scene, ' '.join(sorted(scenes))))
            gt_path = os.path.join(REPO, scenes[a.scene]['gt'])
        else:
            gt_path = a.gt
        if not (a.cloud or a.run):
            sys.exit('need --cloud or --run')
        dumpdir = resolve_dumpdir(a.dumpdir)
        cloud = a.cloud or os.path.join(dumpdir, '%s_cloud.npz' % a.run)
        traj = a.traj or (os.path.join(dumpdir, '%s_traj.npz' % a.run) if a.run else None)
        if not os.path.exists(cloud):
            sys.exit('cloud not found: %s' % cloud)
        meta = load_meta(cloud)
        if meta is None:
            sys.stderr.write('[warn] %s: run metadata not found; grouped as unknown\n' % cloud)
        rows.append(eval_one(a.scene or os.path.basename(gt_path), gt_path, cloud, traj, eps_list, meta))

    e = str(float(main_eps))
    if not a.quiet:
        print('# coverage: GT point has a reconstructed point within eps; '
              'official = raw / visibility_ratio (cap 100)')
    good = [r for r in rows if not r.get('failed')]
    bad = [r for r in rows if r.get('failed')]
    for mode in ('gt_smoke', 'full_far', 'vggt_no_precapture', 'unknown'):
        grp = [r for r in good if r.get('mode') == mode]
        if not grp:
            continue
        if not a.quiet:
            print('# mode: %s (%d run%s)' % (mode, len(grp), '' if len(grp) == 1 else 's'))
        for r in grp:
            print_row(r, main_eps)
        if mode != 'unknown' and len(grp) > 1:
            print('%-16s %39s raw=%6.2f%%  official=%6.2f%%'
                  % (mode + ' MEAN', '', np.mean([r['raw_pct'][e] for r in grp]),
                     np.mean([r['official_pct'][e] for r in grp])))
        elif mode == 'unknown' and not a.quiet:
            print('# mode unknown: not aggregated (missing run metadata)')
    if bad:
        print('# failed runs: %d (excluded from means)' % len(bad))
        for r in bad:
            print_row(r, main_eps)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(rows, f, indent=2, sort_keys=True)
        print('# wrote %s' % a.json)
    if errors:
        sys.stderr.write('[error] %d unrecognised file(s) in batch; see messages above\n' % len(errors))
        sys.exit(2)


if __name__ == '__main__':
    main(sys.argv)
