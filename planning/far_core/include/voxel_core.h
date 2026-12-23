// voxel_core.h: probabilistic voxel map (operator 1) native data structures.
// Behaviorally equivalent to perception.py (log-odds clip order, occ latch,
// erosion gating, float paths).
// Equivalence points:
//  * occ_keys iteration order is the table order of a real CPython set, kept in
//    sync via PySet_Add/Discard on commit/revert. Anything on the C++ side that
//    must iterate in Python order goes through snapshot_occ_keys().
//  * Point voxelization is float32 divide then floor, matching
//    np.floor(pts/res).astype(int64).
//  * An empty scan still increments scan_seq (without storing origin), as in Python.
#pragma once
#include <cstdint>
#include <cmath>
#include <vector>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>

namespace far {

constexpr int64_t VOX_OFF = int64_t(1) << 19;
constexpr int64_t VOX_B = int64_t(1) << 20;
inline int64_t pack_key(int64_t x, int64_t y, int64_t z) {
    return (x + VOX_OFF) * VOX_B * VOX_B + (y + VOX_OFF) * VOX_B + (z + VOX_OFF);
}
inline void unpack_key(int64_t key, int64_t &x, int64_t &y, int64_t &z) {
    x = key / (VOX_B * VOX_B) - VOX_OFF;
    int64_t rem = key % (VOX_B * VOX_B);
    y = rem / VOX_B - VOX_OFF;
    z = rem % VOX_B - VOX_OFF;
}

// Open-addressing hash: key -> stable slot index; slot indexes parallel arrays (state/log_odds).
class FlatVoxelMap {
public:
    int64_t find_or_create(int64_t key, bool &created) {
        if (n_used_ * 5 >= (int64_t)slots_.size() * 3) rehash_();
        int64_t i = probe_(key);
        if (i < 0) {
            i = -i - 1;
            slots_[(size_t)i] = n_used_;
            keys_.push_back(key);
            ++n_used_;
            created = true;
        } else {
            created = false;
        }
        return slots_[(size_t)i];
    }
    int64_t find(int64_t key) const {
        int64_t i = probe_(key);
        return i < 0 ? -1 : slots_[(size_t)i];
    }
    int64_t size() const { return n_used_; }
    int64_t key(int64_t idx) const { return keys_[(size_t)idx]; }
    const std::vector<int64_t> &keys() const { return keys_; }
    void reserve(int64_t n) {
        if ((int64_t)slots_.size() < n * 2) {
            int64_t cap = 1;
            while (cap < n * 2) cap <<= 1;
            slots_.assign(cap, -1);
            reindex_();
        }
    }
private:
    void reindex_() {
        int64_t mask = (int64_t)slots_.size() - 1;
        for (int64_t idx = 0; idx < (int64_t)keys_.size(); ++idx) {
            int64_t h = mix_(keys_[(size_t)idx]) & mask;
            while (slots_[(size_t)h] != -1) h = (h + 1) & mask;
            slots_[(size_t)h] = idx;
        }
    }
    int64_t probe_(int64_t key) const {
        int64_t mask = (int64_t)slots_.size() - 1;
        int64_t h = mix_(key) & mask;
        for (int64_t n = 0; n < (int64_t)slots_.size(); ++n) {
            int64_t s = slots_[(size_t)h];
            if (s == -1) return -(h + 1);
            if (keys_[(size_t)s] == key) return h;
            h = (h + 1) & mask;
        }
        return -1;  // table full (unreachable)
    }
    void rehash_() {
        int64_t cap = (int64_t)slots_.size();
        slots_.assign(std::max<int64_t>(1024, cap * 2), -1);
        int64_t mask = (int64_t)slots_.size() - 1;
        for (int64_t idx = 0; idx < (int64_t)keys_.size(); ++idx) {
            int64_t h = mix_(keys_[(size_t)idx]) & mask;
            while (slots_[(size_t)h] != -1) h = (h + 1) & mask;
            slots_[(size_t)h] = idx;
        }
    }
    static int64_t mix_(int64_t k) {
        uint64_t x = (uint64_t)k;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        return (int64_t)x;
    }
    std::vector<int64_t> slots_;
    std::vector<int64_t> keys_;
    int64_t n_used_ = 0;
};

// Viewing direction (float32 triple; np.float32 array on the Python side).
struct ViewDir { float x, y, z; };

class VoxelCore {
public:
    static constexpr uint8_t OCCUPIED = 2;
    static constexpr uint8_t FREE = 1;
    static constexpr uint8_t UNKNOWN = 0;

    explicit VoxelCore(double resolution) : resolution_(resolution) {
        map_.reserve(1 << 16);
    }

    // ── parameters (injected by node.py after construction) ──
    void set_params(double l_hit, double l_miss, double l_min, double l_max,
                    double l_occ_thresh, double l_free_thresh,
                    bool latch_ever_occ, double erode_range,
                    bool occ_from_scan, int occ_min_points,
                    int distinct_target, double distinct_cos_thresh,
                    int view_budget, bool overhead_coverage, double overhead_z_min) {
        L_HIT = l_hit; L_MISS = l_miss; L_MIN_ = l_min; L_MAX = l_max;
        L_OCC_THRESH = l_occ_thresh; L_FREE_THRESH = l_free_thresh;
        latch_ever_occ_ = latch_ever_occ; erode_range_ = erode_range;
        occ_from_scan_ = occ_from_scan; occ_min_points_ = occ_min_points;
        distinct_target_ = distinct_target; distinct_cos_thresh_ = distinct_cos_thresh;
        view_budget_ = view_budget; overhead_coverage_ = overhead_coverage;
        overhead_z_min_ = overhead_z_min;
    }

    // ── queries ──
    inline uint8_t get_state(int64_t key) const {
        int64_t i = map_.find(key);
        return i < 0 ? UNKNOWN : state_[(size_t)i];
    }
    inline bool is_occupied(int64_t key) const { return get_state(key) == OCCUPIED; }
    inline bool is_free(int64_t key) const { return get_state(key) == FREE; }
    int64_t num_occupied() const { return n_occupied_; }
    int64_t num_known() const { return n_occupied_ + n_free_; }
    double resolution() const { return resolution_; }
    bool occ_contains(int64_t key) const { return occ_native_.count(key) > 0; }
    bool exhausted_contains(int64_t key) const { return exhausted_.count(key) > 0; }
    bool latch_contains(int64_t key) const { return ever_occ_reverted_.count(key) > 0; }
    int distinct_of(int64_t key) const {
        auto it = distinct_count_.find(key);
        return it == distinct_count_.end() ? 0 : it->second;
    }
    double get_log_odds_or(int64_t key, double def) const {
        int64_t i = map_.find(key);
        return i < 0 ? def : log_odds_[(size_t)i];
    }

    // ── Python views ──
    void get_log_odds(std::vector<std::pair<int64_t, double>> &out) const {
        out.clear();
        for (int64_t i = 0; i < map_.size(); ++i)
            out.emplace_back(map_.key(i), log_odds_[(size_t)i]);
    }
    void get_state_items(std::vector<std::pair<int64_t, uint8_t>> &out) const {
        out.clear();
        for (int64_t i = 0; i < map_.size(); ++i)
            out.emplace_back(map_.key(i), state_[(size_t)i]);
    }

    // ── operator 1 (mirrors perception.py) ──
    void apply_hit(int64_t key, const ViewDir *vd);
    void apply_miss(int64_t key);
    void integrate_scan(const float origin[3], const float *pts, int64_t n_pts);
    void integrate_free_voxels(const float *centers, int64_t n, const double *drone_pos);
    void integrate_occ_voxels(const float *centers, int64_t n);
    int64_t prune_isolated_occ();
    int64_t scan_seq() const { return scan_seq_; }

    // occ keys: CPython set (authoritative iteration order) + native set (fast membership).
    void attach_occ_set(void *pyset) { occ_set_ = pyset; }
    void *occ_set() const { return occ_set_; }
    // Snapshot in CPython set iteration order (source of candidate-order equivalence).
    void snapshot_occ_keys(std::vector<int64_t> &out) const;

    double good_obs_pct() const { return n_occupied_ > 0 ? 100.0 * n_obs_ge2_ / n_occupied_ : 0.0; }
    int64_t n_obs_ge2() const { return n_obs_ge2_; }
    static constexpr int OBS_CAP = 20;
    void obs_hist(int64_t *hist) const;
    int64_t n_revert_miss() const { return n_revert_miss_; }
    int64_t n_revert_prune() const { return n_revert_prune_; }

    double L_HIT = 0.85, L_MISS = -0.85, L_MAX = 3.5, L_MIN_ = -2.0;
    double L_OCC_THRESH = 0.8, L_FREE_THRESH = -0.5;

private:
    void commit_occupied_(int64_t key);
    void revert_occupied_(int64_t key);
    void record_view_(int64_t key, const ViewDir &vd);
    void record_obs_stat_(int64_t key, const ViewDir &vd);
    void update_distinct_cache_(int64_t key, const ViewDir &vd);
    void set_state_(int64_t key, uint8_t st) {
        bool created;
        int64_t i = map_.find_or_create(key, created);
        if (created) { state_.push_back(st); log_odds_.push_back(0.0); }
        else state_[(size_t)i] = st;
    }
    void set_log_odds_(int64_t key, double v) {
        bool created;
        int64_t i = map_.find_or_create(key, created);
        if (created) { state_.push_back(UNKNOWN); log_odds_.push_back(v); }
        else log_odds_[(size_t)i] = v;
    }

    double resolution_;
    FlatVoxelMap map_;
    std::vector<uint8_t> state_;
    std::vector<double> log_odds_;

    std::unordered_set<int64_t> occ_native_;
    void *occ_set_ = nullptr;                 // CPython set

    int64_t n_occupied_ = 0, n_free_ = 0;
    int64_t scan_seq_ = 0;
    int64_t n_revert_miss_ = 0, n_revert_prune_ = 0;
    bool latch_ever_occ_ = false;
    double erode_range_ = 0.0;
    bool occ_from_scan_ = false;
    int occ_min_points_ = 1;
    int distinct_target_ = 2;
    double distinct_cos_thresh_ = 0.8660254037844387;
    int view_budget_ = 0;
    bool overhead_coverage_ = false;
    double overhead_z_min_ = 0.2;

    float last_origin_[3] = {0, 0, 0};
    bool last_origin_valid_ = false;

    std::unordered_map<int64_t, std::vector<ViewDir>> viewing_dirs_;
    std::unordered_map<int64_t, std::vector<ViewDir>> distinct_selected_;
    std::unordered_map<int64_t, int> distinct_count_;
    std::unordered_map<int64_t, std::vector<ViewDir>> obs_stat_dirs_;
    std::unordered_map<int64_t, int> view_attempts_;
    std::unordered_map<int64_t, int64_t> last_attempt_scan_;
    std::unordered_set<int64_t> exhausted_;
    int64_t n_exhausted_ = 0;
    std::unordered_set<int64_t> ever_occ_reverted_;
    std::unordered_set<int64_t> overhead_seen_;
    int64_t n_obs_ge2_ = 0;
    std::unordered_set<int64_t> isolated_prev_;

public:
    // Read-only accessors for the frontier/A* cores.
    const std::unordered_set<int64_t> &occ_native() const { return occ_native_; }
    const std::unordered_set<int64_t> &exhausted_set() const { return exhausted_; }
    const std::unordered_set<int64_t> &latch_set() const { return ever_occ_reverted_; }
    const std::unordered_map<int64_t, int> &distinct_map() const { return distinct_count_; }
    double distinct_cos_thresh() const { return distinct_cos_thresh_; }
    int distinct_target() const { return distinct_target_; }
};

}  // namespace far
