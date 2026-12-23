# Architecture and components

## Planner (`planning/recon_planner`)

ROS package for the FAR planner. Normally started through `scripts/run_far.sh` at the
repository root, which launches `airsim360_bridge/launch/plan_d_airsim360.launch`
(bridge, drone controller, planner, RViz).

```
scripts/panoramic_active_recon_node.py   node entry point
scripts/node.py                ROS I/O, main loop, waypoint dispatch
scripts/perception.py          voxel map: log-odds occupancy, reprojection carving
scripts/frontier_voxel.py      frontier extraction, clustering, dormant frontiers, completion check
scripts/fv_planning.py         viewpoint generation and visibility scoring
scripts/transit_geom.py        transit A*, line-of-sight check, clearance rays
scripts/sampling.py            viewpoint candidate sampling
scripts/termination.py         termination rule
scripts/visualization.py       RViz markers and run dumps
scripts/scene_gt_publisher.py  publishes the scene GT point cloud
scripts/far_backend.py         selects Python or C++ (far_core) implementations, see FAR_CORE
```

Dependencies: ROS1 Noetic packages `rospy`, `sensor_msgs`, `nav_msgs`, `geometry_msgs`,
`visualization_msgs`, `std_msgs`, `tf2_ros`; Python `python3-numpy`, `python3-scipy`.
The container image installs all of them (see `docker/Dockerfile` and the root README).

## C++ core

Package: `planning/far_core`. Optional C++ core of the FAR planner, built as a pybind11
extension module. It implements the following planner operators:

1. Voxel map: log-odds update, reprojection carving, occupancy point counting
   (`voxel_core.cpp`, reference `perception.py`).
2. Frontier extraction, clustering and dormant/retirement handling
   (`frontier_core.h`, header-only; `frontier_core.cpp` is an empty translation
   unit; reference `frontier_voxel.py`). PCA splitting stays in Python.
3. Viewpoint visibility ray counting, 14-direction clearance, occupied
   neighborhood queries (`raycast_core.cpp`, reference `fv_planning.py` /
   `transit_geom.py`).
4. Transit A* (`raycast_core.cpp`, reference `transit_geom.py`).

### Build

Run from the repository root inside the planner container (`docker/Dockerfile`
already installs `python3-pybind11`):

```bash
cd planning/far_core
cmake -B build && cmake --build build -j
```

If your Python environment does not provide pybind11, install it first with
`pip3 install pybind11`. The default build type is Release.

## Vendored simulator Python client (`planning/airsim360_pythonclient`)

Runtime subset of the simulator Python RPC client used by `airsim360_bridge`.
It is derived from Microsoft AirSim and distributed under the MIT License;
see `LICENSE` in that directory. The package exposes `airsim` on `PYTHONPATH` and needs
`msgpack` and `msgpack-rpc-python` (installed by `docker/Dockerfile`).
