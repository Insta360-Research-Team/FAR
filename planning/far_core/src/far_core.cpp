// far_core.cpp: pybind11 bindings for the far_core extension module.
// Bindings only; semantics live in voxel_core.cpp etc. The Python facade is in perception.py.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <Python.h>
#include "voxel_core.h"
#include "frontier_core.h"
#include "raycast_core.h"

namespace py = pybind11;
using far::VoxelCore;
using far::ViewDir;
using far::pack_key;
using far::unpack_key;

namespace {

// ── view: state ──
struct StateView {
    std::shared_ptr<VoxelCore> core;
    py::object get(const py::tuple &idx, py::object def = py::none()) {
        long x, y, z;
        if (!PyArg_ParseTuple(idx.ptr(), "lll", &x, &y, &z))
            throw py::error_already_set();
        uint8_t st = core->get_state(pack_key(x, y, z));
        if (st == far::VoxelCore::UNKNOWN) return def;
        return py::int_((int)st);
    }
    int get_def(const py::tuple &idx, int def) { return py::int_(get(idx, py::int_(def))); }
    bool contains(const py::tuple &idx) {
        long x, y, z;
        PyArg_ParseTuple(idx.ptr(), "lll", &x, &y, &z);
        return core->get_state(pack_key(x, y, z)) != far::VoxelCore::UNKNOWN;
    }
    ssize_t len() { return (ssize_t)core->num_known(); }
    py::list items() {
        std::vector<std::pair<int64_t, uint8_t>> v;
        // only non-UNKNOWN entries (state dict semantics: key present)
        v.reserve(core->num_known());
        std::vector<std::pair<int64_t, uint8_t>> all;
        core->get_state_items(all);
        for (auto &kv : all)
            if (kv.second != far::VoxelCore::UNKNOWN) v.push_back(kv);
        py::list out;
        for (auto &kv : v) {
            int64_t x, y, z;
            unpack_key(kv.first, x, y, z);
            // dict.items() shape ((x, y, z), state), same as LogOddsView/DistinctView
            out.append(py::make_tuple(
                py::make_tuple(py::int_(x), py::int_(y), py::int_(z)), py::int_(kv.second)));
        }
        return out;
    }
    py::list keys() {
        py::list out;
        std::vector<std::pair<int64_t, uint8_t>> all;
        core->get_state_items(all);
        for (auto &kv : all) {
            if (kv.second == far::VoxelCore::UNKNOWN) continue;
            int64_t x, y, z;
            unpack_key(kv.first, x, y, z);
            out.append(py::make_tuple(py::int_(x), py::int_(y), py::int_(z)));
        }
        return out;
    }
};

// ── view: log_odds (dict.items() shape) ──
struct LogOddsView {
    std::shared_ptr<VoxelCore> core;
    py::list items() {
        std::vector<std::pair<int64_t, double>> v;
        core->get_log_odds(v);
        py::list out;
        for (auto &kv : v) {
            int64_t x, y, z;
            unpack_key(kv.first, x, y, z);
            out.append(py::make_tuple(
                py::make_tuple(py::int_(x), py::int_(y), py::int_(z)), py::float_(kv.second)));
        }
        return out;
    }
    ssize_t len() {
        std::vector<std::pair<int64_t, double>> v;
        core->get_log_odds(v);
        return (ssize_t)v.size();
    }
};

// ── view: distinct_count (dict.get) ──
struct DistinctView {
    std::shared_ptr<VoxelCore> core;
    int get(const py::tuple &idx, int def = 0) {
        long x, y, z;
        PyArg_ParseTuple(idx.ptr(), "lll", &x, &y, &z);
        return core->distinct_of(pack_key(x, y, z));
    }
    py::list items() {
        py::list out;
        for (auto &kv : core->distinct_map()) {
            int64_t x, y, z;
            unpack_key(kv.first, x, y, z);
            out.append(py::make_tuple(
                py::make_tuple(py::int_(x), py::int_(y), py::int_(z)), py::int_(kv.second)));
        }
        return out;
    }
};

// ── view: key sets (exhausted / _ever_occ_reverted) ──
struct KeySetView {
    std::shared_ptr<VoxelCore> core;
    int which;   // 0=exhausted 1=latch
    bool contains(const py::tuple &idx) {
        long x, y, z;
        PyArg_ParseTuple(idx.ptr(), "lll", &x, &y, &z);
        int64_t k = pack_key(x, y, z);
        return which == 0 ? core->exhausted_contains(k) : core->latch_contains(k);
    }
    py::list to_list() {
        py::list out;
        auto emit = [&](const std::unordered_set<int64_t> &s) {
            for (int64_t k : s) {
                int64_t x, y, z;
                unpack_key(k, x, y, z);
                out.append(py::make_tuple(py::int_(x), py::int_(y), py::int_(z)));
            }
        };
        if (which == 0) emit(core->exhausted_set()); else emit(core->latch_set());
        return out;
    }
    ssize_t len() {
        if (which == 0) return (ssize_t)core->exhausted_set().size();
        return (ssize_t)core->latch_set().size();
    }
};

py::object get_occ_keys(VoxelCore &c) {
    // authoritative CPython set (facade holds a strong ref, attached after construction)
    return py::reinterpret_borrow<py::object>((PyObject *)c.occ_set());
}

py::array_t<int64_t> occ_snapshot(VoxelCore &c) {
    std::vector<int64_t> keys;
    c.snapshot_occ_keys(keys);
    py::array_t<int64_t> out({(py::ssize_t)keys.size(), (py::ssize_t)3});
    auto r = out.mutable_unchecked<2>();
    for (size_t i = 0; i < keys.size(); ++i) {
        int64_t x, y, z;
        unpack_key(keys[i], x, y, z);
        r((py::ssize_t)i, 0) = x; r((py::ssize_t)i, 1) = y; r((py::ssize_t)i, 2) = z;
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(far_core, m) {
    m.doc() = "FAR C++ core (operator equivalence with the Python reference)";
    m.attr("REGISTERED_OPS") = py::make_tuple("vox", "frontier", "visib", "astar");

    py::class_<StateView>(m, "StateView")
        .def("get", (py::object(StateView::*)(const py::tuple &, py::object)) & StateView::get,
             py::arg("idx"), py::arg("default") = py::none())
        .def("get", (int(StateView::*)(const py::tuple &, int)) & StateView::get_def,
             py::arg("idx"), py::arg("default"))
        .def("__contains__", &StateView::contains)
        .def("__len__", &StateView::len)
        .def("items", &StateView::items)
        .def("keys", &StateView::keys);

    py::class_<LogOddsView>(m, "LogOddsView")
        .def("items", &LogOddsView::items)
        .def("__len__", &LogOddsView::len);

    py::class_<DistinctView>(m, "DistinctView")
        .def("get", &DistinctView::get, py::arg("idx"), py::arg("default") = 0)
        .def("items", &DistinctView::items);

    py::class_<KeySetView>(m, "KeySetView")
        .def("__contains__", &KeySetView::contains)
        .def("__iter__", [](KeySetView &v) { return py::iter(v.to_list()); })
        .def("__len__", &KeySetView::len);

    py::class_<VoxelCore, std::shared_ptr<VoxelCore>>(m, "VoxelCore")
        .def(py::init<double>(), py::arg("resolution"))
        .def("set_params", &VoxelCore::set_params,
             py::arg("l_hit"), py::arg("l_miss"), py::arg("l_min"), py::arg("l_max"),
             py::arg("l_occ_thresh"), py::arg("l_free_thresh"),
             py::arg("latch_ever_occ"), py::arg("erode_range"),
             py::arg("occ_from_scan"), py::arg("occ_min_points"),
             py::arg("distinct_target"), py::arg("distinct_cos_thresh"),
             py::arg("view_budget"), py::arg("overhead_coverage"), py::arg("overhead_z_min"))
        .def("integrate_scan",
             [](VoxelCore &c, py::array_t<float, py::array::c_style | py::array::forcecast> origin,
                py::array_t<float, py::array::c_style | py::array::forcecast> pts) {
                 auto o = origin.unchecked<1>();
                 float og[3] = {o(0), o(1), o(2)};
                 auto p = pts.unchecked<2>();
                 c.integrate_scan(og, p.data(0, 0), p.shape(0));
             })
        .def("integrate_free_voxels",
             [](VoxelCore &c, py::array_t<float, py::array::c_style | py::array::forcecast> centers,
                py::object drone_pos) {
                 auto p = centers.unchecked<2>();
                 double dp[3];
                 const double *dp_ptr = nullptr;
                 if (!drone_pos.is_none()) {
                     auto d = py::array_t<float, py::array::c_style | py::array::forcecast>(drone_pos).unchecked<1>();
                     dp[0] = d(0); dp[1] = d(1); dp[2] = d(2);
                     dp_ptr = dp;
                 }
                 c.integrate_free_voxels(p.data(0, 0), p.shape(0), dp_ptr);
             }, py::arg("centers"), py::arg("drone_pos") = py::none())
        .def("integrate_occ_voxels",
             [](VoxelCore &c, py::array_t<float, py::array::c_style | py::array::forcecast> centers) {
                 auto p = centers.unchecked<2>();
                 c.integrate_occ_voxels(p.data(0, 0), p.shape(0));
             })
        .def("prune_isolated_occ", &VoxelCore::prune_isolated_occ)
        .def("attach_occ_set", [](VoxelCore &c, py::object s) { c.attach_occ_set(s.ptr()); })
        .def("apply_hit",
             [](VoxelCore &c, const py::tuple &idx, py::object vd) {
                 long x, y, z;
                 PyArg_ParseTuple(idx.ptr(), "lll", &x, &y, &z);
                 ViewDir v{0, 0, 0};
                 const ViewDir *vp = nullptr;
                 if (!vd.is_none()) {
                     double dx = vd.attr("__getitem__")(0).cast<float>();
                     double dy = vd.attr("__getitem__")(1).cast<float>();
                     double dz = vd.attr("__getitem__")(2).cast<float>();
                     v = ViewDir{(float)dx, (float)dy, (float)dz};
                     vp = &v;
                 }
                 c.apply_hit(pack_key(x, y, z), vp);
             }, py::arg("idx"), py::arg("viewing_dir") = py::none())
        .def("apply_miss",
             [](VoxelCore &c, const py::tuple &idx) {
                 long x, y, z;
                 PyArg_ParseTuple(idx.ptr(), "lll", &x, &y, &z);
                 c.apply_miss(pack_key(x, y, z));
             })
        .def_property_readonly("resolution", &VoxelCore::resolution)
        .def_property_readonly("num_occupied", &VoxelCore::num_occupied)
        .def_property_readonly("num_known", &VoxelCore::num_known)
        .def_property_readonly("_scan_seq", &VoxelCore::scan_seq)
        .def_property_readonly("occ_keys", &get_occ_keys)
        .def("occ_keys_snapshot", &occ_snapshot)
        .def_property_readonly("good_obs_pct", &VoxelCore::good_obs_pct)
        .def_property_readonly("_n_obs_ge2", &VoxelCore::n_obs_ge2)
        .def_property_readonly("_n_revert_miss", &VoxelCore::n_revert_miss)
        .def_property_readonly("_n_revert_prune", &VoxelCore::n_revert_prune)
        .def("obs_hist", [](VoxelCore &c) {
            int64_t h[far::VoxelCore::OBS_CAP + 1];
            c.obs_hist(h);
            return py::array_t<int64_t>(far::VoxelCore::OBS_CAP + 1, h);
        });

    using far::FrontierCore;
    using far::FrontierParams;
    py::class_<FrontierCore, std::shared_ptr<FrontierCore>>(m, "FrontierCore")
        .def(py::init<std::shared_ptr<VoxelCore>>(), py::arg("grid"))
        .def("set_params",
             [](FrontierCore &c, double res, int target, int mode_int, double cluster_size,
                int occ_near_vox, int cluster_min,
                double bx0, double bx1, double by0, double by1, double bz0, double bz1,
                double done_ratio, bool dormant_enable, double dormant_radius, int dormant_confirm,
                double margin, double invis_range, int invis_k, int obs_k) {
                 FrontierParams p;
                 p.target = target;
                 p.mode_occ_adj = mode_int;
                 p.cluster_size = cluster_size;
                 p.occ_near_vox = occ_near_vox;
                 p.cluster_min = cluster_min;
                 p.bbox_min[0] = bx0; p.bbox_max[0] = bx1;
                 p.bbox_min[1] = by0; p.bbox_max[1] = by1;
                 p.bbox_min[2] = bz0; p.bbox_max[2] = bz1;
                 p.done_ratio = done_ratio;
                 p.dormant_enable = dormant_enable;
                 p.dormant_radius = dormant_radius;
                 p.dormant_confirm = dormant_confirm;
                 p.margin = margin;
                 p.invis_range = invis_range;
                 p.invis_k = invis_k;
                 p.obs_k = obs_k;
                 p.have_bbox = true;
                 c.params() = p;
                 c.res_ = res;
             })
        .def("attach", [](FrontierCore &c, py::object tried_set, py::object obs_count, py::object dormant_reason) {
             c.tried_set = tried_set.ptr();
             c.obs_count_dict = obs_count.ptr();
             c.dormant_reason_dict = dormant_reason.ptr();
        })
        .def("update",
             [](FrontierCore &c, py::object drone_xy, py::object drone_z) {
                 bool have_z = !drone_z.is_none();
                 double dz = have_z ? drone_z.cast<double>() : 0.0;
                 PyObject *xy = drone_xy.is_none() ? nullptr : drone_xy.ptr();
                 far::FrontierCore::Out out = c.update(xy, dz, have_z, 0);
                 py::list a_groups, b_groups;
                 auto emit = [](const std::vector<std::vector<int64_t>> &gs, py::list &out) {
                     for (auto &g : gs) {
                         py::array_t<int64_t> arr({(py::ssize_t)g.size(), (py::ssize_t)3});
                         auto r = arr.mutable_unchecked<2>();
                         for (size_t i = 0; i < g.size(); ++i) {
                             int64_t x, y, z;
                             unpack_key(g[i], x, y, z);
                             r((py::ssize_t)i, 0) = x; r((py::ssize_t)i, 1) = y; r((py::ssize_t)i, 2) = z;
                         }
                         out.append(arr);
                     }
                 };
                 emit(out.a_groups, a_groups);
                 emit(out.b_groups, b_groups);
                 py::array_t<int64_t> uncl({(py::ssize_t)out.unclustered_keys.size(), (py::ssize_t)3});
                 {
                     auto r = uncl.mutable_unchecked<2>();
                     for (size_t i = 0; i < out.unclustered_keys.size(); ++i) {
                         int64_t x, y, z;
                         unpack_key(out.unclustered_keys[i], x, y, z);
                         r((py::ssize_t)i, 0) = x; r((py::ssize_t)i, 1) = y; r((py::ssize_t)i, 2) = z;
                     }
                 }
                 return py::make_tuple(a_groups, b_groups, uncl, out.n_unclustered);
             })
        .def_property_readonly("n_update", [](FrontierCore &c) { return c.n_update; });

    // ── operator 3: raycast ──
    m.def("count_visible",
          [](std::shared_ptr<VoxelCore> g, py::array_t<double, py::array::c_style | py::array::forcecast> vp,
             py::array_t<int64_t, py::array::c_style | py::array::forcecast> cells,
             double max_range, int downsample_cap) {
              auto v = vp.unchecked<1>();
              double vpd[3] = {v(0), v(1), v(2)};
              auto c = cells.unchecked<2>();
              return far::count_visible(*g, vpd, c.data(0, 0), c.shape(0), max_range, downsample_cap);
          }, py::arg("grid"), py::arg("vp"), py::arg("cells"), py::arg("max_range"), py::arg("downsample_cap"));
    m.def("is_clear_by_raycast",
          [](std::shared_ptr<VoxelCore> g, py::array_t<double, py::array::c_style | py::array::forcecast> pos,
             int64_t max_steps, int64_t blocked_thresh) {
              auto p = pos.unchecked<1>();
              double pd[3] = {p(0), p(1), p(2)};
              return far::is_clear_by_raycast(*g, pd, max_steps, blocked_thresh);
          }, py::arg("grid"), py::arg("pos"), py::arg("max_steps"), py::arg("blocked_thresh"));
    m.def("pos_near_occ",
          [](std::shared_ptr<VoxelCore> g, py::array_t<double, py::array::c_style | py::array::forcecast> pos,
             int64_t k) {
              auto p = pos.unchecked<1>();
              double pd[3] = {p(0), p(1), p(2)};
              return far::pos_near_occ(*g, pd, k);
          }, py::arg("grid"), py::arg("pos"), py::arg("k"));

    // ── operator 4: A* ──
    m.def("astar_clear_path",
          [](std::shared_ptr<VoxelCore> g,
             py::array_t<double, py::array::c_style | py::array::forcecast> p0,
             py::array_t<double, py::array::c_style | py::array::forcecast> p1,
             int64_t inflate, bool strict, double margin_m, double unknown_cost) -> py::object {
              auto a = p0.unchecked<1>();
              auto b = p1.unchecked<1>();
              double pd0[3] = {a(0), a(1), a(2)};
              double pd1[3] = {b(0), b(1), b(2)};
              far::AstarResult r = far::astar_clear_path(*g, pd0, pd1, inflate, strict, margin_m,
                                                         unknown_cost);
              if (r.no_solution) return py::make_tuple(py::none(), false, r.expanded);
              py::array_t<float> path({(py::ssize_t)r.path.size(), (py::ssize_t)3});
              auto pr = path.mutable_unchecked<2>();
              for (size_t i = 0; i < r.path.size(); ++i) {
                  pr((py::ssize_t)i, 0) = (float)r.path[i][0];
                  pr((py::ssize_t)i, 1) = (float)r.path[i][1];
                  pr((py::ssize_t)i, 2) = (float)r.path[i][2];
              }
              return py::make_tuple(path, r.reached, r.expanded);
          }, py::arg("grid"), py::arg("p0"), py::arg("p1"),
             py::arg("inflate"), py::arg("strict"), py::arg("margin_m"),
             py::arg("unknown_cost") = 4.0);

    // view factories (used by the facade)
    m.def("make_state_view", [](std::shared_ptr<VoxelCore> c) { return StateView{c}; });
    m.def("make_log_odds_view", [](std::shared_ptr<VoxelCore> c) { return LogOddsView{c}; });
    m.def("make_distinct_view", [](std::shared_ptr<VoxelCore> c) { return DistinctView{c}; });
    m.def("make_key_set_view", [](std::shared_ptr<VoxelCore> c, int which) { return KeySetView{c, which}; });
}
