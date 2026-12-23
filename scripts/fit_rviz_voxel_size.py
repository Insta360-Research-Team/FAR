#!/usr/bin/env python3
"""Write a copy of an RViz config with the voxel displays sized to the scene's voxel resolution.

Voxel layers are PointCloud2 displays with Style=Boxes; their "Size (m)" must equal the voxel
resolution, otherwise large-resolution scenes look sparse and small ones overlap. Only the voxel
displays listed in VOX_TOPICS are changed (candidate/heat-map and accumulated-cloud displays keep
their size). Display only.

usage: fit_rviz_voxel_size.py <src.rviz> <dst.rviz> <voxel_resolution>
"""
import re
import sys

VOX_TOPICS = (
    "/recon_planner/scene_gt",
    "/recon_planner/obs_snapshot",
    "/recon_planner/unexplored_occupied",
    "/recon_planner/voxel_distinct_status",
    "/recon_planner/exhausted_voxels",
    "/recon_planner/stale_exhausted_voxels",
    "/recon_planner/occupied",
    "/recon_planner/free_voxels",
)


def main():
    src, dst, res = sys.argv[1], sys.argv[2], float(sys.argv[3])
    lines = open(src).read().split("\n")
    n = 0
    for i, l in enumerate(lines):
        if "Topic:" in l and l.split("Topic:", 1)[1].strip() in VOX_TOPICS:
            # "Size (m)" sits a few lines above "Topic:" inside the same display block
            for j in range(i, max(0, i - 15), -1):
                if "Size (m):" in lines[j]:
                    lines[j] = re.sub(r"Size \(m\): [0-9.eE+-]+", "Size (m): %g" % res, lines[j])
                    n += 1
                    break
    open(dst, "w").write("\n".join(lines))
    print("[fit_rviz] %d voxel displays set to Size (m) = %g -> %s" % (n, res, dst))


if __name__ == "__main__":
    main()
