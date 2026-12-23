# FAR panoramic reconstruction

FAR estimates radial depth in metres from level equirectangular (ERP) images and
synchronised camera poses. One server handles one flight. The planner connects over
a local socket and receives the newest view at the original image resolution.

## Inference path

| Paper component | Implementation | Role |
|---|---|---|
| Stage A · Pose-Conditioned Spherical Ray Adapter (SRA) | [SRA](far/sra.py), [ray transforms](far/rays.py), [VGGT-Ω](far/backbone/aggregator.py) | Condition the backbone on spherical rays and relative poses to predict raw radial depth. |
| Metric Alignment | [SphereGlue](far/sphereglue.py), [triangulation](far/anchors.py), [scale fit](far/alignment.py) | Filter matches by spherical epipolar geometry, triangulate from measured baselines and fit a shared log scale using a robust weighted median. |
| Stage B · Persistent Voxel Refinement | [refinement](far/voxels/refinement.py), [voxel map](far/voxels/store.py) | Fuse metric geometry and features, process active voxels with PTv3 and inject the interpolated features into a second backbone pass. |

[The full model](far/model.py) matches each window once. It fits the refined
depth to the same anchors and commits the accepted geometry. Each query subtracts
the previous contributions of overlapping frames. Only previously uncommitted
frames enter the persistent map.

If only the first scale fit succeeds, the service returns the aligned Stage A
depth with `refined=false` and skips the map update. If neither fit succeeds,
`write_allowed=false` and the response has no depth payload. A previous scale
can initialise refinement but cannot authorise publication.

## Environment

Run these commands from `reconstruction/` on Linux with a CUDA-capable GPU.
Supported environment: Python 3.11, PyTorch 2.8 with CUDA 12.8, and a
24 GB GPU (RTX 5090 D V2). If `pip install -r requirements.txt` resolves a CPU-only
PyTorch wheel, install the CUDA 12.8 build from the PyTorch wheel index instead.
The default ONNX Runtime package runs SkySeg on the CPU.
Keep this CUDA environment separate from the planner ROS container and from the
host NumPy/SciPy evaluation environment; do not install these requirements into
the ROS environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Model files

The v9 inference checkpoint contains the VGGT-Ω backbone, attention LoRA,
SRA, depth decoder and voxel refinement weights. One file covers Stage A and
Stage B. Metric alignment also requires SphereGlue and its SIFT weights.
The loader checks all active weights strictly. Model files and SphereGlue are
external to this checkout.

Starting from a clean checkout, the expected target paths (relative to
`reconstruction/`) are:

| Target path | Purpose / source |
|---|---|
| `checkpoints/far_v9.pt` | FAR v9 inference state dictionary (5.03 GB, original precision), from the FAR v9 model release. |
| `checkpoints/far.json` | Copy of the model release's `far.json`; pass `--config checkpoints/far.json`. It must match `configs/far.json` in this checkout (`83c4b76a...`). |
| `checkpoints/skyseg.onnx` | Optional SkySeg sky mask (176 MB). Omitting `--skyseg-weights` selects the planner's confidence fallback. |
| `third_party/sphereglue/model/sphereglue.py` | SphereGlue model script, loaded directly by `far/sphereglue.py`. |
| `third_party/sphereglue/model_weights/sift/autosaved.pt` | SphereGlue SIFT weights (73.8 MB). |
| `third_party/sphereglue/` | Full SphereGlue checkout at the pinned revision (the model script imports its sibling modules). |

Create the directories, copy the model release files (`far_v9.pt`,
`far.json`, `SHA256SUMS`, `LICENSE`, `README.md`) into `checkpoints/`, and verify:

```bash
mkdir -p checkpoints third_party
# copy the model release files into checkpoints/ first
(cd checkpoints && sha256sum -c SHA256SUMS)
cmp checkpoints/far.json configs/far.json
```

`SHA256SUMS` checks `far_v9.pt`, `far.json` and `LICENSE`; the expected hashes are
`372eb2d760aa346340d5864f68cd35e926b48139bccc84bcb8c240b51bc5d9ec  far_v9.pt`,
`83c4b76abe49f95e1e95b190a42e8bb743f6e9ace6d5b68be460a50076222731  far.json`.

Use the [SphereGlue checkout](https://github.com/vishalsharbidar/SphereGlue)
at the pinned revision. Install Git LFS to retrieve the SIFT weights. The service loads `model/sphereglue.py` from
`--sphereglue-root` and the weights from `model_weights/sift/autosaved.pt` under it;
use `--sphereglue-weights` to override the default weight location. If you obtain the
released minimal subset instead of cloning upstream, keep its `LICENSE`/attribution and
note that the upstream `requirements.txt` pins older package versions (torch 2.0.1); the
service environment is this repository's `requirements.txt` (torch 2.8).

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/vishalsharbidar/SphereGlue.git third_party/sphereglue
GIT_LFS_SKIP_SMUDGE=1 git -C third_party/sphereglue checkout 0cd63c73828a296a886de95cbe5b9ecd9ed44e1b
git -C third_party/sphereglue lfs pull --include="model_weights/sift/autosaved.pt"
echo "d78f1963c04ee72e0e1a5862008255471f49a1d7601f487e39e966dea840f892  third_party/sphereglue/model_weights/sift/autosaved.pt" | sha256sum -c -
```

The optional SkySeg mask is downloaded from its upstream repository. It is only
needed when `--skyseg-weights` is passed; without it the planner uses the
confidence fallback.

```bash
curl -fL https://huggingface.co/JianyuanWang/skyseg/resolve/bd346492ec3c129f134dd338a17f2d38a4ba33b8/skyseg.onnx -o checkpoints/skyseg.onnx
echo "ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39  checkpoints/skyseg.onnx" | sha256sum -c -
```

## Start the service

```bash
python tools/far_recon_server.py \
    --checkpoint checkpoints/far_v9.pt \
    --config checkpoints/far.json \
    --sphereglue-root third_party/sphereglue \
    --skyseg-weights checkpoints/skyseg.onnx \
    --port 41460 --deterministic
```

`--deterministic` enables deterministic PyTorch operations.
[The default config](configs/far.json) uses four frames at 512 × 1024,
a 1 m minimum baseline, a 200 m anchor cutoff and 2 m reconstruction voxels.
The cutoff filters anchors and map observations, leaving the returned depth
unclipped. The voxel map uses a temporary SQLite database and a bounded host
cache. Allow disk space in `TMPDIR` for the duration of the flight.

The service binds to `127.0.0.1`. In the [planner](../README.md#run),
set `recon_depth_source:=vggt` and `precapture_enable:=true`. The first frame
has no baseline and is skipped. The bridge resets flight state before frame zero.

## Protocol v3

The [server](far/server.py) and [planner client](../planning/airsim360_bridge/scripts/vggt_recon_client.py)
use two little-endian unsigned 64-bit lengths followed by a JSON header and binary
payload. Standalone clients should send `reset` before each flight. It clears
the window, scale prior, matching cache, counters and voxel map. Use `stat` to
inspect `frames_seen`, `committed_frames` and `voxels`.

Each `predict` request carries an increasing frame ID, a BGR8 panorama (raw
or PNG), an ENU position in metres and yaw in radians about NED down. Accepted
responses contain float32 depth, float32 confidence and an optional uint8 sky
mask, in that order. The client supports zlib compression.

## Licence

The reconstruction code derives from VGGT-Ω. See the [FAIR Noncommercial
Research License](LICENSE), the [third-party notices](THIRD_PARTY_NOTICES.md),
the [DINOv3 License text](third_party/DINOv3_LICENSE.md), and the repository
[NOTICE](../NOTICE).
