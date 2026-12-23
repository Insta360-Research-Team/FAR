#pragma once
#include "voxel_core.h"
#include <vector>
#include <array>

namespace far {

int64_t count_visible(VoxelCore &g, const double vp[3], const int64_t *cells, int64_t n_cells,
                      double max_range, int downsample_cap);
bool is_clear_by_raycast(VoxelCore &g, const double pos[3], int64_t max_steps, int64_t blocked_thresh);
bool pos_near_occ(VoxelCore &g, const double pos[3], int64_t k);

struct AstarResult {
    std::vector<std::array<double, 3>> path;
    bool reached = false;
    int64_t expanded = 0;
    bool no_solution = false;
};

AstarResult astar_clear_path(VoxelCore &g, const double p0[3], const double p1[3],
                             int64_t inflate, bool strict, double margin_m,
                             double unknown_cost = 4.0);

}  // namespace far
