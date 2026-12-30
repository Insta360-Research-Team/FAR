<div align="center">

# Fast Active Reconstruction by Omnidirectional View

[![ICLR 2027](https://img.shields.io/badge/ICLR_2027-%F0%9F%94%A5_Accepted-E3242B?style=flat-square)](https://insta360-research-team.github.io/FAR-Website/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.45434-e05d44?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.45434)
[![Project Page](https://img.shields.io/badge/Project_Page-Website-97ca00?style=flat-square&logo=googlechrome&logoColor=white)](https://insta360-research-team.github.io/FAR-Website/)
[![Hugging Face Model](https://img.shields.io/badge/Hugging_Face-Model-FFD21E?style=flat-square&logo=huggingface&logoColor=171717)](https://huggingface.co/Insta360-Research/FAR_weights)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging_Face-Dataset-FFD21E?style=flat-square&logo=huggingface&logoColor=171717)](https://huggingface.co/datasets/Insta360-Research/FAR_simulator)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**Hao Hu**<sup>1,2*</sup> · **Boyang Lan**<sup>1,3*</sup> · **Weibo Yao**<sup>1,4</sup> · **Yuhang Zhang**<sup>1‡</sup> · **Xiaolin Tang**<sup>1‡</sup> · **Jason Li**<sup>5</sup> · **Lai Jiang**<sup>3</sup> · **Lu Qi**<sup>1,6†</sup>

<sup>1</sup>Insta360 Research &nbsp; <sup>2</sup>Beijing Institute of Technology &nbsp; <sup>3</sup>Beihang University<br>
<sup>4</sup>South China University of Technology &nbsp; <sup>5</sup>Nanyang Technological University &nbsp; <sup>6</sup>Wuhan University

<sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author &nbsp;&nbsp; <sup>‡</sup>Project leader

</div>

---

<div align="center">

<img src="media/teaser.jpg" width="100%" alt="FAR teaser on Pisa: flight trajectories of FAR, MAGICIAN and EPIC with ground-truth depth, and of the FAR planner driven by FAR, PanoVGGT and DAP depth." />

*Controlled comparisons on Pisa. Top: FAR, MAGICIAN and EPIC planned on the same ground-truth depth. Bottom: the FAR planner driven by depth from our reconstruction model, PanoVGGT and DAP.*

</div>

---

FAR reconstructs outdoor scenes from a UAV carrying a 360° camera. A Spherical Ray Adapter turns panoramas and known poses into metric depth, and the planner picks the next viewpoint from the map it builds, with its resolution set automatically from the size of the scene.

On the 11 Macarons++ scenes it reaches **83.3%** coverage over a **1017 m** mean path from RGB alone, ahead of MAGICIAN planned on ground-truth depth (79.4%, 1400 m). Interactive flights are on the [project page](https://insta360-research-team.github.io/FAR-Website/).

## Contents

- [What is released](#what-is-released)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Citation](#citation)
- [Licence](#licence)

## What is released

| | Where | Contents |
|---|---|---|
| **Code** | This repository | Planner, reconstruction service, scene definitions, launchers, evaluation, and ground-truth point clouds for the 11 Macarons++ and 20 FAR26 scenes |
| **Weights** | [Hugging Face](https://huggingface.co/Insta360-Research/FAR_weights) | `far_v9.pt`, the inference checkpoint, with `far.json` |
| **Simulator** | [Hugging Face](https://huggingface.co/datasets/Insta360-Research/FAR_simulator) | Scene packages built on [AirSim360](https://github.com/Insta360-Research-Team/AirSim360): 11 Macarons++ scenes (UE 5.4) and 20 FAR26 scenes (UE 5.8) |

The launchers expect the downloaded scene packages under `PKG_ROOT`. SphereGlue and its SIFT weights, and the optional SkySeg ONNX file, come from their own upstream releases; see [`reconstruction/README.md`](reconstruction/README.md).

## Requirements

- Linux with `bash`, Docker, `flock`, `ss`, `setsid`, and Python 3 with NumPy and SciPy for evaluation.
- NVIDIA driver and the NVIDIA Container Toolkit. The reconstruction service needs a CUDA 12.8 GPU; 24 GB of VRAM is recommended.
- An X display, or a virtual one such as Xvfb. The scene package needs a display even when RViz is disabled.
- Ports 41451 (simulator RPC) and 41460 (reconstruction service) free. The planner container uses host networking.

[`docs/usage.md`](docs/usage.md#environment-and-setup) has the full list and the notes on missing libraries and settings lookup.

## Quick start

### 1. Build the planner container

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

Leave that container running. In a second terminal, build the ROS workspace inside it:

```bash
docker exec -it far_noetic bash
mkdir -p /root/far_ws/src && cd /root/far_ws
ln -sfn /root/far_ws/repo/planning/recon_planner /root/far_ws/src/recon_planner
ln -sfn /root/far_ws/repo/planning/airsim360_bridge /root/far_ws/src/airsim360_bridge
catkin_make
ln -sfn /root/far_ws/repo/benchmark_gt /root/far_ws/benchmark_gt
```

### 2. Prepare the external pieces

- **Reconstruction service.** Follow [`reconstruction/README.md`](reconstruction/README.md) for the Python 3.11 environment, the `far_v9.pt` checkpoint, the SphereGlue checkout and the start command. The service listens on `127.0.0.1:41460`. A ground-truth smoke run does not need it.
- **Simulator.** Point `PKG_ROOT` at the directory that holds the scene folders, for example the `macarons` directory of the simulator release. `scripts/host/run_scene_pkg.sh` starts the scene package and the planner together, installs `configs/simulator/settings.json` to `~/Documents/AirSim/settings.json` when that file is missing, and launches from `configs/simulator/`.

### 3. Run and score

```bash
# Ground-truth depth, to check the pipeline
FAR_SCENES_FILE=$PWD/configs/scenes/macarons.yaml \
  PKG_ROOT=/path/to/simulator/macarons \
  bash scripts/host/run_scene_pkg.sh colosseum colosseum_gt

# Full FAR: predicted depth in the loop (start the reconstruction service first)
EXTRA="recon_depth_source:=vggt precapture_enable:=true" \
  FAR_SCENES_FILE=$PWD/configs/scenes/macarons.yaml \
  PKG_ROOT=/path/to/simulator/macarons \
  bash scripts/host/run_scene_pkg.sh colosseum colosseum_vggt

# Coverage against the bundled ground truth (host, with NumPy and SciPy)
python3 scripts/eval_coverage.py --scene colosseum \
  --cloud runs/colosseum_vggt/colosseum_vggt_cloud.npz \
  --traj runs/colosseum_vggt/colosseum_vggt_traj.npz
```

If the simulator is already running, `scripts/run_far.sh` drives the planner on its own:

```bash
bash scripts/run_far.sh colosseum gt_smoke
bash scripts/run_far.sh colosseum vggt1 "recon_depth_source:=vggt precapture_enable:=true"
```

For the FAR26 scenes, use `FAR_SCENES=$PWD/configs/scenes/far26.yaml` and `PKG_ROOT=/path/to/simulator/far26`. Output from `run_scene_pkg.sh` lands in `./runs/<run>/`; output from `run_far.sh` lands in `./delivery/`.

## Repository layout

```
planning/recon_planner/           planner (ROS package)
planning/airsim360_bridge/        simulator bridge, depth back-projection, drone control
planning/airsim360_pythonclient/  vendored simulator Python RPC client (MIT)
planning/far_core/                C++ implementation of the planner operators (pybind11)
configs/scenes/                   scene definitions (Macarons++, FAR26)
configs/simulator/                simulator settings.json and SE3Controller.json
scripts/                          launchers, parameter derivation, evaluation
scripts/host/                     host-side orchestration for packaged UE scenes
benchmark_gt/                     ground-truth point clouds (Macarons++, FAR26)
docker/Dockerfile                 ROS Noetic planner image
reconstruction/                   predicted-depth service and model interface
media/                            teaser figure
docs/                             usage, data and evaluation, architecture
```

## Documentation

| Document | Content |
|---|---|
| [`docs/usage.md`](docs/usage.md) | Environment, run modes, flight mode, SE3 gains, parameters, adding scenes, host launchers |
| [`docs/data-and-eval.md`](docs/data-and-eval.md) | FAR26 dataset, ground-truth NPZ schema, coverage definition |
| [`docs/architecture.md`](docs/architecture.md) | Planner modules, C++ core, vendored simulator client |
| [`reconstruction/README.md`](reconstruction/README.md) | Reconstruction service: environment, model files, protocol |
| [`NOTICE`](NOTICE) | File-level provenance and the licensing split |

## Citation

```bibtex
@inproceedings{hu2027far,
  title     = {Fast Active Reconstruction by Omnidirectional View},
  author    = {Hu, Hao and Lan, Boyang and Yao, Weibo and Zhang, Yuhang and Tang, Xiaolin and Li, Jason and Jiang, Lai and Qi, Lu},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  eprint    = {2612.45434},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url       = {https://arxiv.org/abs/2612.45434}
}
```

## Licence

The planner and bridge (`planning/`, `scripts/`, `configs/`, `docker/`) are under the MIT License in [`LICENSE`](LICENSE), Copyright (c) 2026 Insta360. `reconstruction/` derives from VGGT-Ω and is under the FAIR Noncommercial Research License in [`reconstruction/LICENSE`](reconstruction/LICENSE); Meta-derived backbone files also carry DINOv3 terms, listed in [`reconstruction/THIRD_PARTY_NOTICES.md`](reconstruction/THIRD_PARTY_NOTICES.md). The vendored simulator Python client keeps its own MIT licence. Ground-truth clouds in `benchmark_gt/` and the separately distributed scene packages are not covered by the MIT licence; the scene packages are released separately under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0). [`NOTICE`](NOTICE) states the split per directory.

