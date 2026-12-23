// voxel_core.cpp: operator 1, voxel grid + log-odds + reprojection carving + occ point counting.
// Mirrors perception.py: empty scan still increments scan_seq, float32 divide-then-floor,
// sorted-unique iteration, occ latch, erosion gating, view budget, two-pass prune thresholds,
// occ_keys kept in a real CPython set.
#include "voxel_core.h"
#include <Python.h>

namespace far {

// ── CPython set sync ──
static void pyset_add(void *set, int64_t key) {
    int64_t x, y, z;
    unpack_key(key, x, y, z);
    PyObject *t = Py_BuildValue("(lll)", (long)x, (long)y, (long)z);
    PySet_Add((PyObject *)set, t);
    Py_DECREF(t);
}
static void pyset_discard(void *set, int64_t key) {
    int64_t x, y, z;
    unpack_key(key, x, y, z);
    PyObject *t = Py_BuildValue("(lll)", (long)x, (long)y, (long)z);
    PySet_Discard((PyObject *)set, t);
    Py_DECREF(t);
}

// Snapshot occ_keys in CPython set iteration order.
void VoxelCore::snapshot_occ_keys(std::vector<int64_t> &out) const {
    out.clear();
    if (!occ_set_) return;
    PyObject *it = PyObject_GetIter((PyObject *)occ_set_);
    if (!it) return;
    PyObject *item;
    while ((item = PyIter_Next(it)) != nullptr) {
        long x = 0, y = 0, z = 0;
        if (PyArg_ParseTuple(item, "lll", &x, &y, &z)) {
            out.push_back(pack_key(x, y, z));
        }
        Py_DECREF(item);
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) PyErr_Clear();
}

// ── bookkeeping ──
void VoxelCore::commit_occupied_(int64_t key) {
    uint8_t prev = get_state(key);
    if (prev == OCCUPIED) return;
    if (prev == FREE) --n_free_;
    ++n_occupied_;
    set_state_(key, OCCUPIED);
    if (occ_native_.insert(key).second) {
        if (occ_set_) pyset_add(occ_set_, key);
    }
}

void VoxelCore::revert_occupied_(int64_t key) {
    if (get_state(key) != OCCUPIED) return;
    --n_occupied_;
    if (occ_native_.erase(key)) {
        if (occ_set_) pyset_discard(occ_set_, key);
    }
    set_state_(key, FREE);
    ++n_free_;
    exhausted_.erase(key);   // keep in sync with Python's _n_exhausted counter
    viewing_dirs_.erase(key);
    distinct_count_.erase(key);
    distinct_selected_.erase(key);
    overhead_seen_.erase(key);
    view_attempts_.erase(key);
    last_attempt_scan_.erase(key);
    auto it = obs_stat_dirs_.find(key);
    if (it != obs_stat_dirs_.end()) {
        if (it->second.size() >= 2) --n_obs_ge2_;
        obs_stat_dirs_.erase(it);
    }
    if (latch_ever_occ_) ever_occ_reverted_.insert(key);
}

void VoxelCore::record_view_(int64_t key, const ViewDir &vd) {
    auto &v = viewing_dirs_[key];        // defaultdict semantics: create on access
    if (v.size() < 8) v.push_back(vd);
    update_distinct_cache_(key, vd);
}

void VoxelCore::record_obs_stat_(int64_t key, const ViewDir &vd) {
    auto it = obs_stat_dirs_.find(key);
    if (it == obs_stat_dirs_.end()) {
        obs_stat_dirs_.emplace(key, std::vector<ViewDir>{vd});
        return;
    }
    auto &sel = it->second;
    if ((int)sel.size() >= OBS_CAP) return;
    double v0 = vd.x, v1 = vd.y, v2 = vd.z;
    for (auto &s : sel) {
        if (v0 * s.x + v1 * s.y + v2 * s.z >= distinct_cos_thresh_) return;
    }
    if ((int64_t)sel.size() == 1) ++n_obs_ge2_;
    sel.push_back(vd);
}

void VoxelCore::update_distinct_cache_(int64_t key, const ViewDir &vd) {
    double v0 = vd.x, v1 = vd.y, v2 = vd.z;
    auto it = distinct_selected_.find(key);
    if (it == distinct_selected_.end()) {
        distinct_selected_.emplace(key, std::vector<ViewDir>{vd});
        distinct_count_[key] = 1;
        view_attempts_[key] = 1;
        last_attempt_scan_[key] = scan_seq_;
        return;
    }
    auto &selected = it->second;
    if ((int)selected.size() >= distinct_target_) return;
    if (exhausted_.count(key)) return;
    auto lit = last_attempt_scan_.find(key);
    if (lit == last_attempt_scan_.end() || lit->second != scan_seq_) {
        last_attempt_scan_[key] = scan_seq_;
        view_attempts_[key] = view_attempts_[key] + 1;   // Python: get(idx, 1)+1; entry already created by the first branch
    }
    bool is_distinct = true;
    for (auto &s : selected) {
        if (v0 * s.x + v1 * s.y + v2 * s.z >= distinct_cos_thresh_) { is_distinct = false; break; }
    }
    if (is_distinct) {
        selected.push_back(vd);
        distinct_count_[key] = (int)selected.size();
    }
    // view budget: give up (exhausted) when the budget runs out before reaching the target
    if (view_budget_ > 0 && (int)selected.size() < distinct_target_
        && view_attempts_[key] >= view_budget_) {
        exhausted_.insert(key);
    }
}

// ── apply_hit / apply_miss ──
void VoxelCore::apply_hit(int64_t key, const ViewDir *vd) {
    double lo = get_log_odds_or(key, 0.0) + L_HIT;
    if (L_MAX < lo) lo = L_MAX;
    set_log_odds_(key, lo);
    if (lo > L_OCC_THRESH && get_state(key) != OCCUPIED) {
        commit_occupied_(key);
    }
    if (vd != nullptr && get_state(key) == OCCUPIED) {
        if (distinct_of(key) < distinct_target_) {
            record_view_(key, *vd);
        }
        record_obs_stat_(key, *vd);
        if (overhead_coverage_ && (double)vd->z > overhead_z_min_) {
            overhead_seen_.insert(key);
        }
    }
}

void VoxelCore::apply_miss(int64_t key) {
    double lo = get_log_odds_or(key, 0.0) + L_MISS;
    if (L_MIN_ > lo) lo = L_MIN_;
    set_log_odds_(key, lo);
    uint8_t st = get_state(key);
    if (st == OCCUPIED) {
        if (lo <= L_OCC_THRESH) {
            ++n_revert_miss_;
            revert_occupied_(key);
        }
    } else if (lo < L_FREE_THRESH && st != FREE) {
        ++n_free_;
        set_state_(key, FREE);
    }
}

// ── integrate_scan (occupancy by point count) ──
void VoxelCore::integrate_scan(const float origin[3], const float *pts, int64_t n_pts) {
    ++scan_seq_;
    if (n_pts == 0) return;
    last_origin_[0] = origin[0]; last_origin_[1] = origin[1]; last_origin_[2] = origin[2];
    last_origin_valid_ = true;
    if (!occ_from_scan_) return;
    float res32 = (float)resolution_;
    std::vector<int64_t> keys((size_t)n_pts);
    for (int64_t i = 0; i < n_pts; ++i) {
        int64_t ix = (int64_t)std::floor(pts[3 * i + 0] / res32);
        int64_t iy = (int64_t)std::floor(pts[3 * i + 1] / res32);
        int64_t iz = (int64_t)std::floor(pts[3 * i + 2] / res32);
        keys[(size_t)i] = pack_key(ix, iy, iz);
    }
    std::sort(keys.begin(), keys.end());
    // apply_hit on uniq[counts >= min_points] in sorted order
    for (size_t i = 0; i < keys.size();) {
        size_t j = i;
        while (j < keys.size() && keys[j] == keys[i]) ++j;
        int64_t count = (int64_t)(j - i);
        if (count >= occ_min_points_) {
            int64_t key = keys[i];
            int64_t ix, iy, iz;
            unpack_key(key, ix, iy, iz);
            double dx = (double)origin[0] - ((double)ix + 0.5) * resolution_;
            double dy = (double)origin[1] - ((double)iy + 0.5) * resolution_;
            double dz = (double)origin[2] - ((double)iz + 0.5) * resolution_;
            double n = std::sqrt(dx * dx + dy * dy + dz * dz);
            ViewDir vd{0, 0, 0};
            const ViewDir *vdp = nullptr;
            if (n > 1e-3) {
                vd = ViewDir{(float)(dx / n), (float)(dy / n), (float)(dz / n)};
                vdp = &vd;
            }
            apply_hit(key, vdp);
        }
        i = j;
    }
}

// ── integrate_free_voxels (z-buffer free space -> apply_miss) ──
void VoxelCore::integrate_free_voxels(const float *centers, int64_t n, const double *drone_pos) {
    if (n == 0) return;
    float res32 = (float)resolution_;
    std::vector<int64_t> keys((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
        int64_t ix = (int64_t)std::floor(centers[3 * i + 0] / res32);
        int64_t iy = (int64_t)std::floor(centers[3 * i + 1] / res32);
        int64_t iz = (int64_t)std::floor(centers[3 * i + 2] / res32);
        keys[(size_t)i] = pack_key(ix, iy, iz);
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    bool gate = (drone_pos != nullptr) && erode_range_ > 0.0;
    double er2 = gate ? erode_range_ * erode_range_ : 0.0;
    for (int64_t key : keys) {
        uint8_t st = get_state(key);
        if (st == FREE) continue;
        if (gate && st == OCCUPIED) {
            int64_t ix, iy, iz;
            unpack_key(key, ix, iy, iz);
            double cx = ((double)ix + 0.5) * resolution_;
            double cy = ((double)iy + 0.5) * resolution_;
            double cz = ((double)iz + 0.5) * resolution_;
            double ddx = cx - drone_pos[0], ddy = cy - drone_pos[1], ddz = cz - drone_pos[2];
            if (ddx * ddx + ddy * ddy + ddz * ddz > er2) continue;
        }
        apply_miss(key);
    }
}

// ── integrate_occ_voxels (surface shell -> apply_hit) ──
void VoxelCore::integrate_occ_voxels(const float *centers, int64_t n) {
    if (n == 0) return;
    float res32 = (float)resolution_;
    std::vector<int64_t> keys((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
        int64_t ix = (int64_t)std::floor(centers[3 * i + 0] / res32);
        int64_t iy = (int64_t)std::floor(centers[3 * i + 1] / res32);
        int64_t iz = (int64_t)std::floor(centers[3 * i + 2] / res32);
        keys[(size_t)i] = pack_key(ix, iy, iz);
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    double ox = (double)last_origin_[0], oy = (double)last_origin_[1], oz = (double)last_origin_[2];
    for (int64_t key : keys) {
        ViewDir vd{0, 0, 0};
        const ViewDir *vdp = nullptr;
        if (last_origin_valid_) {
            int64_t ix, iy, iz;
            unpack_key(key, ix, iy, iz);
            double dx = ox - ((double)ix + 0.5) * resolution_;
            double dy = oy - ((double)iy + 0.5) * resolution_;
            double dz = oz - ((double)iz + 0.5) * resolution_;
            double n = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (n > 1e-3) {
                vd = ViewDir{(float)(dx / n), (float)(dy / n), (float)(dz / n)};
                vdp = &vd;
            }
        }
        apply_hit(key, vdp);
    }
}

// ── prune_isolated_occ ──
static const int PRUNE_OFF[26][3] = {
    {-1,-1,-1},{-1,-1,0},{-1,-1,1},{-1,0,-1},{-1,0,0},{-1,0,1},{-1,1,-1},{-1,1,0},{-1,1,1},
    {0,-1,-1},{0,-1,0},{0,-1,1},{0,0,-1},{0,0,1},{0,1,-1},{0,1,0},{0,1,1},
    {1,-1,-1},{1,-1,0},{1,-1,1},{1,0,-1},{1,0,0},{1,0,1},{1,1,-1},{1,1,0},{1,1,1},
};

int64_t VoxelCore::prune_isolated_occ() {
    std::vector<int64_t> occ;
    snapshot_occ_keys(occ);
    std::unordered_set<int64_t> isolated;
    isolated.reserve(occ.size() * 2);
    for (int64_t key : occ) {
        int64_t ix, iy, iz;
        unpack_key(key, ix, iy, iz);
        bool has_nb = false;
        for (auto &o : PRUNE_OFF) {
            if (get_state(pack_key(ix + o[0], iy + o[1], iz + o[2])) == OCCUPIED) {
                has_nb = true; break;
            }
        }
        if (!has_nb) isolated.insert(key);
    }
    std::vector<int64_t> to_prune;
    for (int64_t k : isolated) if (isolated_prev_.count(k)) to_prune.push_back(k);
    for (int64_t key : to_prune) {
        if (get_state(key) == OCCUPIED) {
            ++n_revert_prune_;
            revert_occupied_(key);
            set_log_odds_(key, 0.0);
        }
    }
    // _isolated_prev = isolated - to_prune
    std::unordered_set<int64_t> prev;
    prev.reserve(isolated.size() * 2);
    for (int64_t k : isolated) prev.insert(k);
    for (int64_t k : to_prune) prev.erase(k);
    isolated_prev_ = std::move(prev);
    return (int64_t)to_prune.size();
}

void VoxelCore::obs_hist(int64_t *hist) const {
    for (int i = 0; i <= OBS_CAP; ++i) hist[i] = 0;
    std::vector<int64_t> occ;
    snapshot_occ_keys(occ);
    for (int64_t key : occ) {
        auto it = obs_stat_dirs_.find(key);
        int c = it == obs_stat_dirs_.end() ? 0 : (int)it->second.size();
        hist[c <= OBS_CAP ? c : OBS_CAP] += 1;
    }
}

}  // namespace far
