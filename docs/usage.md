# Usage

Detailed environment, run modes, parameters, and host-side orchestration for FAR.
Commands run from the repository root on the host unless marked "inside the container".

## Environment and setup

### Requirements

- Host tools: Linux with `bash`, Docker, `flock` (util-linux), `ss` (iproute2) and
  `setsid` (coreutils), plus Python 3 with NumPy and SciPy for host-side evaluation
  (`scripts/eval_coverage.py`; `python3 -m pip install numpy scipy`). The launchers
  also call `python3` for scene parameter derivation.
- GPU and driver: the planner container is started with `--gpus all` and therefore needs
  an NVIDIA driver and NVIDIA Container Toolkit; the reconstruction service needs a
  CUDA 12.8-capable GPU (24 GB VRAM recommended; see `reconstruction/README.md`).
  A GT-smoke run still needs the UE scene package's GPU/display runtime.
- Host networking and ports: the container uses `--network host`; port 41451 is the
  simulator RPC port and port 41460 is the reconstruction service. Both must be free.
- Display: the UE scene package needs an X display (or a virtual X server such as Xvfb).
  RViz also uses `DISPLAY` by default; `RVIZ_ON=false` removes the RViz window but does
  not remove the UE package's display requirement.
- Planner container: ROS 1 Noetic (Python 3.8) built from `docker/Dockerfile` (which
  installs NumPy, SciPy, OpenCV, PyYAML, pybind11 and the msgpack RPC packages). The
  orchestration scripts run ROS through `docker exec` and expect a running container
  named `far_noetic`; the native ROS installation path is not exercised by these scripts
  (manual `roslaunch` outside the container is not supported by
  `run_far.sh`/`run_frontier.sh`).
- The simulator Python RPC client is vendored at `planning/airsim360_pythonclient/`;
  the launch scripts add it to `PYTHONPATH`.
- A running FAR simulator scene package (RPC port 41451). Scene packages are distributed
  separately; set `PKG_ROOT` for the host-side launchers. The repository does not bundle
  Unreal Engine runtime libraries. If a separately obtained package reports a missing
  shared library (for example `libhdf5_serial.so.103`), install the matching system
  package or add the library directory to `LD_LIBRARY_PATH` before launching it.
  `run_scene_pkg.sh` handles the simulator's `settings.json` and bundled SE3 gains as
  described in [Simulator runtime config](#simulator-runtime-config-settingsjson-and-se3controllerjson).
  The scene package launcher `<PKG_ROOT>/<scene>/Linux/AirSim360.sh` must be executable
  (`chmod +x` if an archive extraction dropped the permission).
- Model files and weights are not stored in this repository: see
  `reconstruction/README.md` for the external FAR checkpoint, SphereGlue checkout/SIFT
  weights and optional SkySeg ONNX file.
- C++ core (the default planner backend when built): CMake >= 3.14, a C++17 compiler,
  pybind11. If it has not been built the planner prints one warning and runs on the
  Python reference instead; `FAR_CORE=py` selects that explicitly.

### Start the planner container

Create the two bind-mounted output directories first:

```bash
mkdir -p captures delivery
docker build -f docker/Dockerfile -t far_noetic .
docker run -it --name far_noetic --network host --gpus all \
    -v "$PWD":/root/far_ws/repo \
    -v "$PWD/captures":/root/far_ws/captures \
    -v "$PWD/delivery":/root/far_ws/delivery \
    -v /tmp/.X11-unix:/tmp/.X11-unix -e DISPLAY \
    far_noetic
```

Leave this container running (open a second host terminal for the run commands; the
launchers use `docker exec far_noetic ...`). The container runs as root: files it creates
in the two bind mounts are owned by root on the host, while the host can read and copy
them. If you prefer non-root output files, adjust ownership after the run.

Inside the container, build the ROS workspace (the C++ core is the default backend
when built; its build commands are in `docs/architecture.md`):

```bash
mkdir -p /root/far_ws/src && cd /root/far_ws
ln -sfn /root/far_ws/repo/planning/recon_planner /root/far_ws/src/recon_planner
ln -sfn /root/far_ws/repo/planning/airsim360_bridge /root/far_ws/src/airsim360_bridge
catkin_make

# scene GT paths resolve under $FAR_WS/benchmark_gt
ln -sfn /root/far_ws/repo/benchmark_gt /root/far_ws/benchmark_gt
```

After a run, captured frames land on the host in `./captures/<run>/` and the delivery
dumps (`<run>.npz`, `<run>_cloud.npz`, `<run>_traj.npz`, `<run>.csv`) in `./delivery/`.
With `run_scene_pkg.sh` the copies land in `./runs/<run>/` and `./runs/<run>_cap/`
(`CAP_OUT` changes the root). Exiting the container does not remove bind-mounted outputs.

The launches start RViz by default. They use the inherited `DISPLAY` (or `FAR_DISPLAY`,
then `:1`) and do not call `xhost`; no display permissions are widened. For a headless
planner-side run use `RVIZ_ON=false` (also available as `NOVIZ=1`); the simulator package
itself still needs a display or a virtual X server.

## Run modes

### Full FAR (reconstruction in the loop)

Start the reconstruction service in its own CUDA environment first (see
`reconstruction/README.md`). It listens on `127.0.0.1:41460` over protocol v3; the planner
container reaches it through host networking. Then run the planner with the predicted
depth source and pre-capture enabled explicitly:

```bash
bash scripts/run_far.sh colosseum vggt1 "recon_depth_source:=vggt precapture_enable:=true"
FAR_SCENES=$PWD/configs/scenes/far26.yaml \
  bash scripts/run_far.sh factory vggt1 "recon_depth_source:=vggt precapture_enable:=true"
```

`vggt` selects the full FAR service; it (not the default) is the reconstructed-depth
closed loop. The bridge resets the service window, scale and voxel map before each flight.
The L-shaped pre-capture provides the parallax needed for metric alignment. Check the
service log for `reset` and `predict` requests and look for `[FAR-RECON]` (accepted /
refused windows) and `[FAR-REPROJ]` (depth source) in the run log; do not infer the mode
from the command line alone. `recon_fallback_to_gt` defaults to false so a failed
prediction never silently mixes simulator depth into a predicted run.

### GT smoke (not the reconstruction loop)

The launch defaults are `recon_depth_source:=gt` and `precapture_enable:=false`.
This path uses the simulator's depth and is a planner smoke test / benchmark harness,
**not** a full FAR reconstruction run; label its numbers as GT (simulator-depth) results:

```bash
bash scripts/run_far.sh colosseum gt_smoke                 # scene from configs/scenes/macarons.yaml
bash scripts/run_far.sh bridge run2 --start 3              # start pose 3 of the scene (1-5)
DRYRUN=1 bash scripts/run_far.sh redeemer run3 "frontier_done_ratio:=0.15"  # print args incl. extra and exit

# FAR26 scenes use a separate scene file
FAR_SCENES=$PWD/configs/scenes/far26.yaml bash scripts/run_far.sh factory run1 --start 1
```

The start pose must have the target structure within sensor range; otherwise no frontier
is found and the drone does not take off.

### Flight mode

By default the drone teleports between viewpoints: fastest for data production, and
captures are taken with the sim paused. `physical_flight:=true` makes it actually fly:

```bash
bash scripts/run_far.sh colosseum run1 "physical_flight:=true"
```

- Legs are flown by an SO3 geometric controller (`moveByRollPitchYawrateThrottle`, 50 Hz)
  tracking a jerk-limited reference (defaults: 10 m/s, 3 m/s², 2 m/s³; raise
  `flight_j_max`/`flight_a_max` to trade smoothness for speed).
- A capture is taken only when the drone rests level on a viewpoint: distance < 0.3 m,
  speed < 0.1 m/s, tilt < 0.5°, angular speed < 2°/s, held for 0.2 s. The sim is then
  paused for the capture, so the image geometry is identical to teleport mode.
- Frontier retirement counts captures, not flight time (see `dormant_at_capture`), so
  slow flight does not cause early termination.
- Teleport and physical flight produce comparable viewpoint counts; expect roughly 2-3x
  longer wall time for physical flight (bounded by the simulator and the controller
  settle gate).

### Simulator runtime config (settings.json and SE3Controller.json)

The simulator resolves `settings.json` in this order: the `-settings=` command-line
argument, the executable directory, the launch/working directory, then
`$HOME/Documents/AirSim/settings.json`. `run_scene_pkg.sh` launches the UE package
with `configs/simulator/` as its working directory and passes
`-settings=$SIM_CFG_DIR/settings.json`, so the repository file takes priority.
It also installs `configs/simulator/settings.json` to
`$HOME/Documents/AirSim/settings.json` only when that file does not already exist
(an existing user file is left untouched) for manual package launches.

The repository ships the inner-loop gains in
`configs/simulator/AirLib/Config/SE3Controller.json`. The simulator `SimpleFlight`
SE3 controller searches `SE3Controller.json` relative to the UE process working
directory (`AirLib/Config/SE3Controller.json` up to four parent levels, the legacy
`Plugins/AirSim/Source/AirLib/Config/...` variants, `SE3Controller.json`, then
`Config/SE3Controller.json`); launching through `run_scene_pkg.sh` therefore loads the
shipped gains. If you start a UE package manually, either run it with `configs/simulator/`
as the working directory or copy `AirLib/Config/SE3Controller.json` into one of the
search paths; otherwise the firmware logs
`SE3Controller: Config file not found, using defaults` and uses its compiled-in
defaults.

## Environment variables

Defaults are shown in parentheses; every variable can be overridden.

| Variable | Meaning |
|---|---|
| `FAR_DOCKER` (`far_noetic`) | container name used with `docker exec` |
| `FAR_WS` (`/root/far_ws`) | catkin workspace inside the container |
| `FAR_PYCLIENT` (`/root/far_ws/repo/planning/airsim360_pythonclient`) | simulator Python client path |
| `CAPDIR` (`$FAR_WS/captures`) | captured frames (container path) |
| `DUMPDIR` (`$FAR_WS/delivery`) | trajectory and map dumps (container path) |
| `FAR_CORE` (`cxx`) | planner backend, see below |
| `FAR_DISPLAY` (`$DISPLAY`, then `:1`) | X display used by RViz in the container |
| `RVIZ_ON` (`true`) | set `false` (or `NOVIZ=1`) for a headless planner run |

## Host-side scene launchers

`run_scene_pkg.sh` accepts `PKG_ROOT` (required), `PKG_DISP` (inherits `$DISPLAY`,
then `:1`), `CAP_OUT` (`./runs`), `TMO`, `PKG_TMO`, `DUMP_GRACE` and `EXTRA`.
It launches the packaged UE binary in its own process group, archives and removes only
the exact artifacts of this run name, and stops only the processes it started. Previous
results for the same run name are preserved under `$CAP_OUT/.archive/`. The launcher
validates `_cloud.npz` and `_traj.npz` inside the planner container and returns nonzero
for launch/package/timeout/process/copy/validation failures; the batch runner keeps going
after a failed scene and reports success/failed/missing counts.

```bash
# GT smoke (simulator depth)
SCENES="rome old_factory" PKG_ROOT=/path/to/Package FAR_DOCKER=far_noetic \
  bash scripts/host/run_far26_batch.sh gt_smoke

# one Macarons++ scene through the same host launcher (GT smoke)
FAR_SCENES_FILE=$PWD/configs/scenes/macarons.yaml \
  PKG_ROOT=/path/to/macarons/scenes FAR_DOCKER=far_noetic \
  bash scripts/host/run_scene_pkg.sh colosseum colosseum_gt

# one Macarons++ scene, full FAR loop
EXTRA="recon_depth_source:=vggt precapture_enable:=true" \
  FAR_SCENES_FILE=$PWD/configs/scenes/macarons.yaml \
  PKG_ROOT=/path/to/macarons/scenes FAR_DOCKER=far_noetic \
  bash scripts/host/run_scene_pkg.sh colosseum colosseum_full

# Full FAR closed loop (service running on port 41460)
SCENES="rome old_factory" EXTRA="recon_depth_source:=vggt precapture_enable:=true" \
  PKG_ROOT=/path/to/Package FAR_DOCKER=far_noetic \
  bash scripts/host/run_far26_batch.sh full_smoke

# non-default catkin workspace layout (e.g. devel under $FAR_WS/catkin):
PKG_ROOT=/path/to/Package FAR_DOCKER=far_noetic FAR_WS=/root/far_ws/catkin \
  CAPDIR=/root/far_ws/captures DUMPDIR=/root/far_ws/delivery \
  bash scripts/host/run_far26_batch.sh far26
```

## Parameters

All parameters are documented in `planning/airsim360_bridge/launch/plan_d_airsim360.launch`,
grouped as `[SCENE]` (derived from the task box by `scripts/far_params.py`), `[COMMON]`
(safe to tune), `[ADVANCED]` (algorithm internals) and `[DEBUG]` (experiments, indoor
tuning, display, tests). Pass any of them as extra roslaunch args, e.g.
`bash scripts/run_far.sh colosseum run1 "wp_min_step:=10"`.

## Adding a scene

Add an entry to `configs/scenes/macarons.yaml` (task box, GT file, UE package, start
poses). All planner scale parameters are derived from the task box by
`scripts/far_params.py`. An independent scene set can live in its own file and be
selected with `FAR_SCENES` (see `configs/scenes/far26.yaml`).

## Backends (`FAR_CORE`)

Default is `cxx`, the C++ core. If `planning/far_core/build/far_core*.so` has not been
built, the planner prints one warning and falls back to the Python reference instead of
failing. `overhead_coverage` falls back to the Python path when selected.

| Value | Effect |
|---|---|
| `py` | pure Python implementation |
| `cxx` | core operators use `far_core` (C++, default) |
| `vox,frontier,visib,astar` | choose per operator |

Pass `FAR_CORE=py` to disable the C++ core.
