"""Frontier viewpoint candidate sampling.

generate_frontier_anchored samples panoramic viewpoint candidates around each
frontier cluster centre on concentric rings (radius r in [r_min, r_max]) times
several z layers, then keeps only candidates that are in FREE space, not next
to occupied voxels, inside the height band, and at least dmin from visited
viewpoints. Scoring by visible frontier cells happens in the caller
(fv_planning._fv_count_visible).
"""
import numpy as np


class SamplingCandidateGenerator:
    def __init__(self, voxel_grid,
                 height_min=20.0, height_max=100.0,
                 sfm_overlap_min=3.0, sfm_overlap_max=30.0,
                 safety_margin=2.0):
        """
        :param voxel_grid: perception.VoxelGrid
        :param height_min, height_max: flight height band in metres (candidates are clamped, not rejected)
        :param sfm_overlap_min, sfm_overlap_max: distance bounds to visited viewpoints;
            dmin prevents duplicate viewpoints, dmax is used only with enforce_overlap
        :param safety_margin: clearance from OCCUPIED voxels; the 6-neighbour
            occupancy check is enabled only when it exceeds 0.51 * resolution
        """
        self.grid = voxel_grid
        self.h_min = float(height_min)
        self.h_max = float(height_max)
        self.dmin = float(sfm_overlap_min)
        self.dmax = float(sfm_overlap_max)
        self.safety_margin = float(safety_margin)

    def generate_frontier_anchored(self, cluster_centers, drone_pose,
                                   visited_positions=None,
                                   r_min=15.0, r_max=35.0,
                                   z_off_min=10.0, z_off_max=40.0, z_layers=4,
                                   rnum=3, dphi_deg=30.0, enforce_overlap=False, stats=None, radii=None):
        """Sample candidates on rings x z layers around each cluster centre.

        For each layer, z = clamp(cluster_z + z_off, h_min, h_max) with z_off
        spread over [z_off_min, z_off_max]; for each radius in `radii` (default:
        rnum values evenly spaced in [r_min, r_max]) candidates are placed every
        dphi_deg. Each layer's start angle is offset so layers do not align.
        Height selection is left to the visibility score upstream.

        :param stats: optional dict that receives rejection counters.
        :return: list[dict{position:(3,), source:'frontier_vp'}]
        """
        grid = self.grid
        res = grid.resolution
        dphi = np.radians(float(dphi_deg))
        nr = max(1, int(rnum))
        nz = max(1, int(z_layers))
        if not radii:   # no explicit radius list: rnum radii evenly spaced in [r_min, r_max]
            radii = (np.linspace(r_min, r_max, nr) if nr > 1 else [r_min])
        z_offs = (np.linspace(z_off_min, z_off_max, nz) if nz > 1 else [z_off_min])
        raw = []
        for ctr in cluster_centers:
            cx, cy, cz = float(ctr[0]), float(ctr[1]), float(ctr[2])
            for li, zo in enumerate(z_offs):
                # Clamp rather than reject, so frontiers near the ceiling still get viewpoints.
                z = min(max(cz + float(zo), self.h_min), self.h_max)
                phi0 = (li * dphi / nz)    # per-layer start-angle offset
                for rc in radii:
                    phi = -np.pi + phi0
                    while phi < np.pi - 1e-6:
                        cand = np.array([cx + rc * np.cos(phi),
                                         cy + rc * np.sin(phi), z], dtype=np.float32)
                        phi += dphi
                        c_idx = grid.world_to_index(cand)
                        if stats is not None:
                            stats['ring'] = stats.get('ring', 0) + 1
                        if grid.is_occupied(c_idx) or not grid.is_free(c_idx):
                            if stats is not None:
                                stats['notfree'] = stats.get('notfree', 0) + 1
                            continue
                        if self.safety_margin > res * 0.51:
                            if any(grid.is_occupied(nb) for nb in grid.neighbors_6(c_idx)):
                                if stats is not None:
                                    stats['nb6'] = stats.get('nb6', 0) + 1
                                continue
                        raw.append(cand)

        if not raw:
            return []
        n_raw = len(raw)
        samples = np.asarray(raw, dtype=np.float32)
        # Distance to visited viewpoints: always enforce dmin; dmax only with enforce_overlap.
        if visited_positions:
            visited = np.asarray(visited_positions, dtype=np.float32)
            if visited.shape[0] > 0:
                dvec = samples[:, None, :] - visited[None, :, :]
                dnn = np.linalg.norm(dvec, axis=2).min(axis=1)
                if enforce_overlap:
                    mask = (dnn >= self.dmin) & (dnn <= self.dmax)
                else:
                    mask = (dnn >= self.dmin)
                samples = samples[mask]
        if stats is not None:
            stats['dmin'] = stats.get('dmin', 0) + n_raw - len(samples)

        return [{'position': np.asarray(s, dtype=np.float32),
                 'source': 'frontier_vp'} for s in samples]
