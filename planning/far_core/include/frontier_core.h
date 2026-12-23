#pragma once
#include "voxel_core.h"
#include <Python.h>
#include <vector>
#include <string>
#include <deque>
#include <array>

namespace far {

static const int N6[6][3] = {
    {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
static const int N26[26][3] = {
    {-1,-1,-1},{-1,-1,0},{-1,-1,1},{-1,0,-1},{-1,0,0},{-1,0,1},{-1,1,-1},{-1,1,0},{-1,1,1},
    {0,-1,-1},{0,-1,0},{0,-1,1},{0,0,-1},{0,0,1},{0,1,-1},{0,1,0},{0,1,1},
    {1,-1,-1},{1,-1,0},{1,-1,1},{1,0,-1},{1,0,0},{1,0,1},{1,1,-1},{1,1,0},{1,1,1}};

struct PySetIter {
    PyObject *it = nullptr;
    explicit PySetIter(PyObject *s) { it = PyObject_GetIter(s); }
    ~PySetIter() { if (it) Py_DECREF(it); }
    template <typename F>
    void each(F &&f) {
        if (!it) return;
        PyObject *item;
        while ((item = PyIter_Next(it)) != nullptr) {
            long x = 0, y = 0, z = 0;
            if (PyArg_ParseTuple(item, "lll", &x, &y, &z)) {
                if (!f(x, y, z)) { Py_DECREF(item); return; }
            } else {
                PyErr_Clear();
            }
            Py_DECREF(item);
        }
        if (PyErr_Occurred()) PyErr_Clear();
    }
};

static inline PyObject *key_tuple(int64_t key) {
    int64_t x, y, z;
    unpack_key(key, x, y, z);
    return Py_BuildValue("(lll)", (long)x, (long)y, (long)z);
}
static inline bool pyset_contains(PyObject *s, int64_t key) {
    PyObject *t = key_tuple(key);
    int r = PySet_Contains(s, t);
    Py_DECREF(t);
    return r == 1;
}
static inline void pyset_add_key(PyObject *s, int64_t key) {
    PyObject *t = key_tuple(key);
    PySet_Add(s, t);
    Py_DECREF(t);
}
static inline void pyset_discard_key(PyObject *s, int64_t key) {
    PyObject *t = key_tuple(key);
    PySet_Discard(s, t);
    Py_DECREF(t);
}

// so - other, replicating the construction order of CPython 3.8 setobject.c set_difference
// (copy + discard when other is smaller than len(so)/4, otherwise build a new set).
static PyObject *py_set_difference(PyObject *so, PyObject *other) {
    Py_ssize_t len_so = PySet_GET_SIZE(so), len_other = PySet_GET_SIZE(other);
    if ((len_so >> 2) > len_other) {
        PyObject *res = PyObject_CallMethod(so, "copy", NULL);
        if (!res) return nullptr;
        PyObject *item;
        PyObject *it = PyObject_GetIter(other);
        while ((item = PyIter_Next(it)) != nullptr) {
            PySet_Discard(res, item);
            Py_DECREF(item);
        }
        Py_DECREF(it);
        return res;
    }
    PyObject *res = PySet_New(nullptr);
    if (!res) return nullptr;
    PySetIter sit(so);
    sit.each([&](int64_t x, int64_t y, int64_t z) {
        if (!pyset_contains(other, pack_key(x, y, z)))
            pyset_add_key(res, pack_key(x, y, z));
        return true;
    });
    return res;
}

// so &= other, via CPython's in-place __iand__ so the result order matches Python.
static void py_set_iand(PyObject *so, PyObject *other) {
    PyObject *r = PyObject_CallMethod(so, "__iand__", "(O)", other);
    if (r == nullptr) { PyErr_Clear(); return; }
    Py_DECREF(r);
}

struct FrontierParams {
    int target = 1;
    int mode_occ_adj = 1;          // 0=occ_near 1=occ_adj (default) 2=free_unknown
    double cluster_size = 30.0;
    int occ_near_vox = 3;
    int cluster_min = 2;
    double bbox_min[3] = {0, 0, 0};
    double bbox_max[3] = {1, 1, 1};
    bool have_bbox = true;
    double done_ratio = 0.2;
    bool dormant_enable = true;
    double dormant_radius = 20.0;
    int dormant_confirm = 2;
    double margin = 0.0;            // bbox_margin_vox * res
    double invis_range = 0.0;
    int invis_k = 0;
    int obs_k = 0;
};

class FrontierCore {   // header-only, fully inline
public:
    FrontierCore(std::shared_ptr<VoxelCore> grid, const FrontierParams &p)
        : grid_(grid), p_(p) {
        res_ = grid ? grid->resolution() : 1.0;
    }
    FrontierCore(std::shared_ptr<VoxelCore> grid) : grid_(grid) {
        res_ = grid ? grid->resolution() : 1.0;
    }

    FrontierParams &params() { return p_; }
    VoxelCore *grid() { return grid_.get(); }

    // native dormant counters (near/invis); obs_count/dormant_reason are real Python dicts
    std::unordered_map<int64_t, int> near_count, invis_count;
    PyObject *obs_count_dict = nullptr;     // borrowed (owned by the Python wrapper)
    PyObject *dormant_reason_dict = nullptr;
    PyObject *tried_set = nullptr;          // borrowed (owned by the wrapper; fv_planning also writes it from Python)

    int64_t n_update = 0;

    // ── update (mirrors frontier_voxel.py) ──
    // Output: raw BFS cluster cells for class A and class B (each a vector of (M,3) int64);
    // the Python wrapper does splitting and builds the cluster dicts.
    struct Out {
        std::vector<std::vector<int64_t>> a_groups, b_groups;
        std::vector<int64_t> unclustered_keys;
        int64_t n_unclustered = 0;
    };

    bool in_bbox(int64_t x, int64_t y, int64_t z) const {
        if (!p_.have_bbox) return true;
        double cx = ((double)x + 0.5) * res_, cy = ((double)y + 0.5) * res_, cz = ((double)z + 0.5) * res_;
        return (p_.bbox_min[0] <= cx && cx <= p_.bbox_max[0]
             && p_.bbox_min[1] <= cy && cy <= p_.bbox_max[1]
             && p_.bbox_min[2] <= cz && cz <= p_.bbox_max[2]);
    }
    bool in_bbox_margin(int64_t x, int64_t y, int64_t z) const {
        if (!p_.have_bbox) return true;
        double m = p_.margin;
        double cx = ((double)x + 0.5) * res_, cy = ((double)y + 0.5) * res_, cz = ((double)z + 0.5) * res_;
        return (p_.bbox_min[0] + m <= cx && cx <= p_.bbox_max[0] - m
             && p_.bbox_min[1] + m <= cy && cy <= p_.bbox_max[1] - m
             && p_.bbox_min[2] + m <= cz && cz <= p_.bbox_max[2] - m);
    }
    bool has_unknown_neighbor(int64_t x, int64_t y, int64_t z) const {
        for (auto &d : N6) {
            int64_t nx = x + d[0], ny = y + d[1], nz = z + d[2];
            if (grid_->get_state(pack_key(nx, ny, nz)) != VoxelCore::UNKNOWN) continue;
            if (p_.have_bbox && !in_bbox_margin(nx, ny, nz)) continue;
            return true;
        }
        return false;
    }

    // BFS over a real CPython set: seeds follow its iteration order, cells are in BFS order.
    void cluster(PyObject *vset,
                 std::vector<std::vector<int64_t>> &out_groups) {
        clustered_.clear();
        unclustered_.clear();
        // native membership set for fast 26-neighbor lookups
        std::unordered_set<int64_t> member;
        member.reserve(PySet_GET_SIZE(vset) * 2);
        {
            PySetIter it(vset);
            it.each([&](int64_t x, int64_t y, int64_t z) {
                member.insert(pack_key(x, y, z));
                return true;
            });
        }
        std::unordered_set<int64_t> seen;
        std::deque<int64_t> q;
        std::vector<int64_t> cells;
        PySetIter seeds(vset);
        seeds.each([&](int64_t x, int64_t y, int64_t z) {
            int64_t seed = pack_key(x, y, z);
            if (seen.count(seed)) return true;
            seen.insert(seed);
            q.clear(); cells.clear();
            q.push_back(seed);
            while (!q.empty()) {
                int64_t c = q.front(); q.pop_front();
                cells.push_back(c);
                int64_t cx, cy, cz;
                unpack_key(c, cx, cy, cz);
                for (auto &d : N26) {
                    int64_t nk = pack_key(cx + d[0], cy + d[1], cz + d[2]);
                    if (member.count(nk) && !seen.count(nk)) {
                        seen.insert(nk);
                        q.push_back(nk);
                    }
                }
            }
            if ((int)cells.size() >= p_.cluster_min) {
                out_groups.push_back(cells);
                for (int64_t c : cells) clustered_.insert(c);
            } else {
                for (int64_t c : cells) unclustered_.push_back(c);
            }
            return true;
        });
    }

    Out update(PyObject *drone_xy, double drone_z, bool have_z, int64_t wp_count) {
        Out out;
        ++n_update;
        VoxelCore *g = grid_.get();
        PyObject *occ_set = (PyObject *)g->occ_set();
        // occ_keys snapshot in CPython set order; this fixes class-A list order and class-B discovery order.
        std::vector<int64_t> occ;
        {
            PySetIter it(occ_set);
            it.each([&](int64_t x, int64_t y, int64_t z) {
                occ.push_back(pack_key(x, y, z));
                return true;
            });
        }
        // class A: surface deficit
        std::vector<int64_t> a_list;
        for (int64_t k : occ) {
            if (g->exhausted_contains(k)) continue;
            if (g->distinct_of(k) >= p_.target) continue;
            int64_t x, y, z;
            unpack_key(k, x, y, z);
            if (!in_bbox(x, y, z)) continue;
            a_list.push_back(k);
        }
        PyObject *A_set = PySet_New(nullptr);
        for (int64_t k : a_list) pyset_add_key(A_set, k);

        // class B candidates
        PyObject *Bset = PySet_New(nullptr);      // Bfull
        if (p_.mode_occ_adj == 2) {
            // free_unknown: same semantics as the reference (iterate FREE voxels), but the
            // iteration order differs from the Python dict, so this mode is not bit-equivalent.
            std::vector<std::pair<int64_t, uint8_t>> items;
            g->get_state_items(items);
            for (auto &kv : items) {
                if (kv.second != VoxelCore::FREE) continue;
                int64_t x, y, z;
                unpack_key(kv.first, x, y, z);
                if (!in_bbox_margin(x, y, z)) continue;
                if (g->latch_contains(kv.first)) continue;
                if (has_unknown_neighbor(x, y, z)) pyset_add_key(Bset, kv.first);
            }
        } else {
            int rad = p_.mode_occ_adj == 0 ? p_.occ_near_vox : 1;
            // Offset order matches Python (occ_adj: N6; occ_near: full cube minus origin).
            std::vector<std::array<int64_t, 3>> offs;
            if (p_.mode_occ_adj == 0) {
                for (int64_t dx = -rad; dx <= rad; ++dx)
                    for (int64_t dy = -rad; dy <= rad; ++dy)
                        for (int64_t dz = -rad; dz <= rad; ++dz)
                            if (dx || dy || dz) offs.push_back({dx, dy, dz});
            } else {
                for (auto &d : N6) offs.push_back({d[0], d[1], d[2]});
            }
            for (int64_t o : occ) {
                int64_t ox, oy, oz;
                unpack_key(o, ox, oy, oz);
                for (auto &d : offs) {
                    int64_t vx = ox + d[0], vy = oy + d[1], vz = oz + d[2];
                    int64_t v = pack_key(vx, vy, vz);
                    if (pyset_contains(Bset, v)) continue;
                    if (g->get_state(v) != VoxelCore::FREE) continue;
                    if (!in_bbox_margin(vx, vy, vz)) continue;
                    if (g->latch_contains(v)) continue;
                    if (has_unknown_neighbor(vx, vy, vz)) pyset_add_key(Bset, v);
                }
            }
        }
        PyObject *Bfull = Bset;

        // dormant: prox/invis (result independent of Bfull order; same per-voxel semantics as Python)
        bool prox_on = p_.dormant_enable && p_.dormant_radius > 0;
        bool invis_on = p_.invis_range > 0 && p_.invis_k > 0;
        if (drone_xy != nullptr && (prox_on || invis_on)) {
            double dr2 = p_.dormant_radius * p_.dormant_radius;
            double ir2 = p_.invis_range * p_.invis_range;
            double dx_, dy_, dz_ = 0;
            {
                PyObject *dxy = drone_xy;    // tuple (x, y)
                double tx = PyFloat_AsDouble(PyTuple_GET_ITEM(dxy, 0));
                double ty = PyFloat_AsDouble(PyTuple_GET_ITEM(dxy, 1));
                dx_ = tx; dy_ = ty;
                if (have_z) dz_ = drone_z;
            }
            PySetIter it(Bfull);
            it.each([&](int64_t x, int64_t y, int64_t z) {
                double cx = ((double)x + 0.5) * res_, cy = ((double)y + 0.5) * res_;
                double d2 = (cx - dx_) * (cx - dx_) + (cy - dy_) * (cy - dy_);
                if (have_z) {
                    double cz = ((double)z + 0.5) * res_;
                    d2 += (cz - dz_) * (cz - dz_);
                }
                int64_t key = pack_key(x, y, z);
                if (prox_on && d2 < dr2) {
                    int c = ++near_count[key];
                    if (c >= p_.dormant_confirm) {
                        if (!pyset_contains(tried_set, key)) {
                            pydict_set_str(dormant_reason_dict, key, "prox");
                        }
                        pyset_add_key(tried_set, key);
                    }
                }
                if (invis_on && d2 < ir2) {
                    int c = ++invis_count[key];
                    if (c >= p_.invis_k) {
                        if (!pyset_contains(tried_set, key)) {
                            pydict_set_str(dormant_reason_dict, key, "invis");
                        }
                        pyset_add_key(tried_set, key);
                    }
                }
                return true;
            });
        }

        // revive: tried &= Bfull (CPython semantics), then filter near/invis/obs counters
        py_set_iand(tried_set, Bfull);
        filter_native_by_bfull(near_count, Bfull);
        filter_native_by_bfull(invis_count, Bfull);
        // filter obs_count dict: {v: c if v in Bfull}
        filter_pydict_by_bfull(obs_count_dict, Bfull);
        // filter dormant_reason dict: {v: r if v in tried}
        filter_pydict_by_set(dormant_reason_dict, tried_set);

        // Bset = Bfull - tried (CPython difference semantics)
        PyObject *Bactive = py_set_difference(Bfull, tried_set);

        // overhead coverage (off by default) is not handled here; the full semantics
        // live in the Python reference.

        // clustering: A set and active B set (native BFS, seeds in real set order)
        cluster(A_set, out.a_groups);
        auto a_cl = std::move(clustered_);
        auto a_uncl = std::move(unclustered_);
        cluster(Bactive, out.b_groups);
        out.unclustered_keys = unclustered_;
        out.n_unclustered = (int64_t)out.unclustered_keys.size();

        Py_DECREF(A_set);
        Py_DECREF(Bfull);
        Py_DECREF(Bactive);
        return out;
    }

    double res_ = 1.0;
    std::unordered_set<int64_t> clustered_;
    std::vector<int64_t> unclustered_;

private:
    void filter_native_by_bfull(std::unordered_map<int64_t, int> &m, PyObject *bfull) {
        for (auto it = m.begin(); it != m.end();) {
            if (!pyset_contains(bfull, it->first)) it = m.erase(it);
            else ++it;
        }
    }
    static void pydict_set_str(PyObject *d, int64_t key, const char *s) {
        PyObject *t = key_tuple(key);
        PyObject *v = PyUnicode_FromString(s);
        PyDict_SetItem(d, t, v);
        Py_DECREF(v); Py_DECREF(t);
    }
    void filter_pydict_by_bfull(PyObject *d, PyObject *bfull) {
        if (!d) return;
        PyObject *newd = PyDict_New();
        PyObject *kk, *vv;
        Py_ssize_t pos = 0;
        while (PyDict_Next(d, &pos, &kk, &vv)) {
            if (PySet_Contains(bfull, kk) == 1) PyDict_SetItem(newd, kk, vv);
        }
        // replace contents: clear + update
        PyDict_Clear(d);
        pos = 0;
        while (PyDict_Next(newd, &pos, &kk, &vv)) PyDict_SetItem(d, kk, vv);
        Py_DECREF(newd);
    }
    void filter_pydict_by_set(PyObject *d, PyObject *s) {
        if (!d) return;
        PyObject *newd = PyDict_New();
        PyObject *kk, *vv;
        Py_ssize_t pos = 0;
        while (PyDict_Next(d, &pos, &kk, &vv)) {
            if (PySet_Contains(s, kk) == 1) PyDict_SetItem(newd, kk, vv);
        }
        PyDict_Clear(d);
        pos = 0;
        while (PyDict_Next(newd, &pos, &kk, &vv)) PyDict_SetItem(d, kk, vv);
        Py_DECREF(newd);
    }

public:
    std::shared_ptr<VoxelCore> grid_;
    FrontierParams p_;
};

}  // namespace far
