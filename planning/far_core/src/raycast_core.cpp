// raycast_core.cpp: operator 3 (viewpoint visibility rays, 14-direction clearance, occ
// neighborhood) and operator 4 (transit A*).
// Mirrors fv_planning._fv_count_visible, transit_geom._is_clear_by_raycast, _pos_near_occ and
// _astar_clear_path, including heapq tie-break by (f, g, (ix,iy,iz)) lexicographic order,
// stale-entry skipping, CAP 60000, inflation, margin and strict corner-cutting rules.
#include "raycast_core.h"
#include <Python.h>
#include <queue>
#include <vector>
#include <cmath>

namespace far {

// ── operator 3: FUEL-style countVisibleCells (panoramic, no yaw) ──
// Same order as Python: cells subsampled by downsample_cap; float64 arithmetic.
int64_t count_visible(VoxelCore &g, const double vp[3], const int64_t *cells, int64_t n_cells,
                      double max_range, int downsample_cap) {
    double res = g.resolution();
    double vx = vp[0] / res, vy = vp[1] / res, vz = vp[2] / res;
    double rng_vox = max_range / res;
    int64_t step = 1;
    if (n_cells > 0) {
        int64_t cap = downsample_cap > 0 ? downsample_cap : 1;
        int64_t s = n_cells / cap;
        if (s > 1) step = s;
    }
    int64_t vis = 0;
    for (int64_t ci = 0; ci < n_cells; ci += step) {
        const int64_t *cell = cells + 3 * ci;
        double dx = ((double)cell[0] + 0.5) - vx;
        double dy = ((double)cell[1] + 0.5) - vy;
        double dz = ((double)cell[2] + 0.5) - vz;
        double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (d > rng_vox || d < 1e-6) continue;
        int64_t n = (int64_t)d;
        bool blocked = false;
        for (int64_t k = 1; k < n; ++k) {
            double t = (double)k / (double)n;
            int64_t ix = (int64_t)(vx + dx * t);
            int64_t iy = (int64_t)(vy + dy * t);
            int64_t iz = (int64_t)(vz + dz * t);
            if (g.get_state(pack_key(ix, iy, iz)) == VoxelCore::OCCUPIED) {
                blocked = true;
                break;
            }
        }
        if (!blocked) ++vis;
    }
    return vis;
}

// ── operator 3: 14-direction clearance rays (reject if enclosed by OCC) ──
static const int DIRS14[14][3] = {
    {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
    {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {1, -1, -1},
    {-1, 1, 1}, {-1, 1, -1}, {-1, -1, 1}, {-1, -1, -1}};

bool is_clear_by_raycast(VoxelCore &g, const double pos[3], int64_t max_steps, int64_t blocked_thresh) {
    // world_to_index: float64 division, as in the reference
    double res = g.resolution();
    int64_t ox = (int64_t)std::floor(pos[0] / res);
    int64_t oy = (int64_t)std::floor(pos[1] / res);
    int64_t oz = (int64_t)std::floor(pos[2] / res);
    int64_t n_blocked = 0;
    const int64_t n_dirs = 14;
    for (int64_t i = 0; i < n_dirs; ++i) {
        bool blocked = false;
        for (int64_t step = 1; step <= max_steps; ++step) {
            int64_t kx = ox + (int64_t)DIRS14[i][0] * step;
            int64_t ky = oy + (int64_t)DIRS14[i][1] * step;
            int64_t kz = oz + (int64_t)DIRS14[i][2] * step;
            if (g.get_state(pack_key(kx, ky, kz)) == VoxelCore::OCCUPIED) {
                blocked = true;
                break;
            }
        }
        if (blocked) {
            ++n_blocked;
            if (n_blocked >= blocked_thresh) return false;
        }
        if (n_blocked + (n_dirs - i - 1) < blocked_thresh) return true;
    }
    return n_blocked < blocked_thresh;
}

// ── operator 3: any OCC within Chebyshev distance k of pos ──
bool pos_near_occ(VoxelCore &g, const double pos[3], int64_t k) {
    if (k <= 0) return false;
    double res = g.resolution();
    int64_t cx = (int64_t)std::floor(pos[0] / res);
    int64_t cy = (int64_t)std::floor(pos[1] / res);
    int64_t cz = (int64_t)std::floor(pos[2] / res);
    for (int64_t dx = -k; dx <= k; ++dx)
        for (int64_t dy = -k; dy <= k; ++dy)
            for (int64_t dz = -k; dz <= k; ++dz)
                if (g.get_state(pack_key(cx + dx, cy + dy, cz + dz)) == VoxelCore::OCCUPIED)
                    return true;
    return false;
}

// ── operator 4: transit A* ──
struct HeapEnt {
    double f, g;
    int64_t x, y, z;
    bool operator>(const HeapEnt &o) const {   // min-heap; ties broken by (f, g, (x,y,z)) lexicographically
        if (f != o.f) return f > o.f;
        if (g != o.g) return g > o.g;
        if (x != o.x) return x > o.x;
        if (y != o.y) return y > o.y;
        return z > o.z;
    }
};

static inline int64_t wti(const double p[3], double res, int axis) {
    return (int64_t)std::floor(p[axis] / res);
}

AstarResult astar_clear_path(VoxelCore &g, const double p0[3], const double p1[3],
                             int64_t inflate, bool strict, double margin_m, double unknown_cost) {
    AstarResult result;
    double res = g.resolution();
    int64_t sx = wti(p0, res, 0), sy = wti(p0, res, 1), sz = wti(p0, res, 2);
    int64_t tx = wti(p1, res, 0), ty = wti(p1, res, 1), tz = wti(p1, res, 2);
    if (sx == tx && sy == ty && sz == tz) {
        result.path = {{p0[0], p0[1], p0[2]}, {p1[0], p1[1], p1[2]}};
        result.reached = true;
        return result;
    }
    // NB26 order: dx outer, dy, dz inner (matches the Python list comprehension)
    static std::vector<std::array<int64_t, 3>> NB26 = [] {
        std::vector<std::array<int64_t, 3>> v;
        for (int64_t dx = -1; dx <= 1; ++dx)
            for (int64_t dy = -1; dy <= 1; ++dy)
                for (int64_t dz = -1; dz <= 1; ++dz)
                    if (dx || dy || dz) v.push_back({dx, dy, dz});
        return v;
    }();
    // strict corner-cutting table
    std::vector<std::vector<std::array<int64_t, 3>>> CORNER(NB26.size());
    if (strict) {
        for (size_t m = 0; m < NB26.size(); ++m) {
            int64_t mv[3] = {NB26[m][0], NB26[m][1], NB26[m][2]};
            int64_t nz[3];
            int cnt = 0;
            for (int a = 0; a < 3; ++a) if (mv[a] != 0) nz[cnt++] = a;
            for (int64_t mask = 1; mask < (int64_t(1) << cnt) - 1; ++mask) {
                int64_t vv[3] = {0, 0, 0};
                for (int j = 0; j < cnt; ++j)
                    if (mask >> j & 1) vv[nz[j]] = mv[nz[j]];
                CORNER[m].push_back({vv[0], vv[1], vv[2]});
            }
        }
    }
    int64_t k = inflate > 0 ? inflate : 0;
    std::vector<std::array<int64_t, 3>> INFL;
    for (int64_t dx = -k; dx <= k; ++dx)
        for (int64_t dy = -k; dy <= k; ++dy)
            for (int64_t dz = -k; dz <= k; ++dz)
                if (dx || dy || dz) INFL.push_back({dx, dy, dz});

    // UNKNOWN is traversable at a cost penalty (optimistic planning), mirroring the Python reference:
    // the segment check that gates dispatch treats UNKNOWN as passable, so a FREE-only search can
    // report "no path" where the drone merely sits at the edge of the observed map. OCC stays a hard
    // obstacle with inflation; strict keeps the FREE-only semantics.
    const bool unk_ok = (!strict) && unknown_cost > 0.0;
    auto blocked = [&](int64_t x, int64_t y, int64_t z) -> bool {
        uint8_t st = g.get_state(pack_key(x, y, z));
        if (st != VoxelCore::FREE && !(st == VoxelCore::UNKNOWN && unk_ok)) return true;
        for (auto &o : INFL) {
            if (g.get_state(pack_key(x + o[0], y + o[1], z + o[2])) == VoxelCore::OCCUPIED)
                return true;
        }
        return false;
    };

    // margin: max(k+4, ceil(margin_m / res))
    int64_t marg = k + 4;
    if (margin_m > 0.0) {
        int64_t mm = (int64_t)std::ceil(margin_m / res);
        if (mm > marg) marg = mm;
    }
    int64_t lo[3] = {std::min(sx, tx) - marg, std::min(sy, ty) - marg, std::min(sz, tz) - marg};
    int64_t hi[3] = {std::max(sx, tx) + marg, std::max(sy, ty) + marg, std::max(sz, tz) + marg};
    const int64_t CAP = 60000;

    auto heur = [&](int64_t x, int64_t y, int64_t z) -> double {
        double dx = (double)(x - tx), dy = (double)(y - ty), dz = (double)(z - tz);
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    // gscore / came / open
    struct KeyHash {
        size_t operator()(const std::array<int64_t, 3> &k) const {
            uint64_t h = (uint64_t)pack_key(k[0], k[1], k[2]);
            h *= 0x9E3779B97F4A7C15ULL;
            return (size_t)(h >> 32);
        }
    };
    std::unordered_map<std::array<int64_t, 3>, double, KeyHash> gsc;
    std::unordered_map<std::array<int64_t, 3>, std::array<int64_t, 3>, KeyHash> came;
    std::priority_queue<HeapEnt, std::vector<HeapEnt>, std::greater<HeapEnt>> openq;
    auto snode = std::array<int64_t, 3>{sx, sy, sz};
    gsc[snode] = 0.0;
    openq.push({heur(sx, sy, sz), 0.0, sx, sy, sz});
    std::array<int64_t, 3> best = snode;
    double best_h = heur(sx, sy, sz);
    bool reached = false;
    int64_t n = 0;
    while (!openq.empty()) {
        ++n;
        if (n > CAP) break;
        HeapEnt e = openq.top();
        openq.pop();
        std::array<int64_t, 3> cur = {e.x, e.y, e.z};
        auto git = gsc.find(cur);
        if (e.g > (git == gsc.end() ? 1e18 : git->second)) continue;   // stale
        double hc = heur(e.x, e.y, e.z);
        if (hc < best_h) { best_h = hc; best = cur; }
        if (e.x == tx && e.y == ty && e.z == tz) { reached = true; break; }
        for (size_t mi = 0; mi < NB26.size(); ++mi) {
            int64_t nx = e.x + NB26[mi][0], ny = e.y + NB26[mi][1], nz = e.z + NB26[mi][2];
            if (nx < lo[0] || nx > hi[0] || ny < lo[1] || ny > hi[1] || nz < lo[2] || nz > hi[2])
                continue;
            bool is_goal = (nx == tx && ny == ty && nz == tz);
            if (!is_goal && blocked(nx, ny, nz)) continue;
            if (strict) {
                bool corner_bad = false;
                for (auto &c : CORNER[mi]) {
                    if (blocked(e.x + c[0], e.y + c[1], e.z + c[2])) { corner_bad = true; break; }
                }
                if (corner_bad) continue;
            }
            double mult = (unk_ok && g.get_state(pack_key(nx, ny, nz)) == VoxelCore::UNKNOWN)
                              ? unknown_cost : 1.0;
            double ng = e.g + mult * std::sqrt((double)(NB26[mi][0] * NB26[mi][0]
                                                + NB26[mi][1] * NB26[mi][1]
                                                + NB26[mi][2] * NB26[mi][2]));
            std::array<int64_t, 3> nn = {nx, ny, nz};
            auto git2 = gsc.find(nn);
            if (ng < (git2 == gsc.end() ? 1e18 : git2->second)) {
                gsc[nn] = ng;
                came[nn] = cur;
                openq.push({ng + heur(nx, ny, nz), ng, nx, ny, nz});
            }
        }
    }
    std::array<int64_t, 3> local = reached ? std::array<int64_t, 3>{tx, ty, tz} : best;
    result.expanded = n;
    if (local == snode) {
        result.no_solution = true;
        return result;
    }
    std::vector<std::array<int64_t, 3>> idxpath;
    std::array<int64_t, 3> c = local;
    while (c != snode) {
        idxpath.push_back(c);
        auto it = came.find(c);
        if (it == came.end()) break;
        c = it->second;
    }
    std::reverse(idxpath.begin(), idxpath.end());
    result.reached = reached;
    // path: voxel centers with float32 semantics; exact endpoints
    result.path.clear();
    result.path.push_back({p0[0], p0[1], p0[2]});
    for (auto &i : idxpath) {
        double wx = ((double)i[0] * res + res / 2.0);
        double wy = ((double)i[1] * res + res / 2.0);
        double wz = ((double)i[2] * res + res / 2.0);
        result.path.push_back({wx, wy, wz});
    }
    if (reached && !result.path.empty()) {
        // Python: path[-1] = p1 (replace the last voxel center)
        result.path.back() = {p1[0], p1[1], p1[2]};
    }
    return result;
}

}  // namespace far
