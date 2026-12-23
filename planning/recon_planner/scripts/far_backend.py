#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""far_backend.py: single entry point for choosing between the Python reference
implementation and the C++ core (far_core).

FAR_CORE environment variable (default: cxx):
  py                        all operators use the Python reference
  cxx | all                 all converted operators use the C++ core (planning/far_core)
  vox,frontier,visib,astar  comma list: only the listed operators use C++
Operators:
  vox       voxel grid, log-odds, reprojection carving, occ point counting (perception.py)
  frontier  frontier extraction / clustering / dormant (frontier_voxel.py)
  visib     viewpoint visibility rays + 14-direction clearance (fv_planning / transit_geom)
  astar     transit A* + line-of-sight (transit_geom)

The Python reference is always kept; each operator can be selected independently.
"""
import os
import sys

OPS = ('vox', 'frontier', 'visib', 'astar')


def _env():
    return (os.environ.get('FAR_CORE') or 'cxx').strip().lower()


def use_cxx(op):
    """Whether operator op is requested on the C++ core."""
    v = _env()
    if v in ('py', '', 'none', '0', 'false'):
        return False
    if v in ('cxx', 'all', '1', 'true'):
        return True
    return op in {x.strip() for x in v.split(',') if x.strip()}


def select(backend):
    os.environ['FAR_CORE'] = backend


def report():
    return {op: use_cxx(op) for op in OPS}


# far_core import (build directory is added to sys.path)
_CORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'planning', 'far_core', 'build')


def _import_far_core():
    global far_core_mod
    if far_core_mod is not None:
        return far_core_mod
    if _CORE_DIR not in sys.path:
        sys.path.insert(0, _CORE_DIR)
    try:
        import far_core as fc                     # noqa
    except ImportError as exc:
        # The C++ core is the default backend but has to be built per machine. On a
        # checkout where `planning/far_core/build/far_core*.so` is absent (or was built for
        # another Python), say so once and let the caller use the Python reference
        # instead of failing the run at the first operator call.
        if not getattr(_import_far_core, '_warned', False):
            sys.stderr.write(
                "[far_backend] FAR_CORE requests the C++ core but far_core cannot be "
                "imported (%s) -- falling back to the Python reference. Build it with: "
                "cd planning/far_core && cmake -B build && cmake --build build -j\n" % exc)
            _import_far_core._warned = True
        raise
    far_core_mod = fc
    return fc


far_core_mod = None


def _converted(op):
    """True if op is requested and registered in far_core; otherwise fall back to Python."""
    if not use_cxx(op):
        return False
    try:
        fc = _import_far_core()
    except ImportError:
        return False
    return op in getattr(fc, 'REGISTERED_OPS', ())


# Factories (shared by node.py and the replay driver)
def make_voxel_grid(resolution):
    import perception
    if _converted('vox'):
        return perception.VoxelGridCxx(resolution=resolution)
    return perception.VoxelGrid(resolution=resolution)


def make_frontier_grid(grid, **kw):
    import frontier_voxel
    if _converted('frontier'):
        return frontier_voxel.FrontierVoxelGridCxx(grid, **kw)
    return frontier_voxel.FrontierVoxelGrid(grid, **kw)


def make_sampling(grid, **kw):
    import sampling
    return sampling.SamplingCandidateGenerator(grid, **kw)


def require_core(op):
    """Like _converted, but raise if a requested op is not available instead of silently falling back."""
    if not use_cxx(op):
        return False
    fc = _import_far_core()
    if op not in getattr(fc, 'REGISTERED_OPS', ()):
        raise RuntimeError('op %s not yet ported to C++ (far_core REGISTERED_OPS=%r)'
                           % (op, getattr(fc, 'REGISTERED_OPS', ())))
    return True
