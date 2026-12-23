# Third-party notices for `reconstruction/`

This notice records the upstream provenance and license texts for files in this
directory. It does not replace or modify any upstream license. Insta360
additions and modifications in `reconstruction/` are distributed under the
FAIR Noncommercial Research License v1, because they are used together with
and derived from the licensed VGGT-Ω materials.

## VGGT-Ω

- Upstream: https://github.com/facebookresearch/VGGT-Omega
- Copyright: Meta Platforms, Inc. and affiliates
- License: FAIR Noncommercial Research License v1 (Last Updated: October 16, 2024)
- Full text: [`reconstruction/LICENSE`](LICENSE)
- Vendored license SHA-256: `27696e51930daf5d24222e2d9d65339f529153e853de0e2eb457133a1a6f5239`
- Scope: reconstruction code, model interfaces, and the FAR checkpoint. Do not
  use or distribute these materials for commercial purposes; redistributing
  them or derivative works requires the terms of the same license.

## DINOv3-derived backbone files

The following files under `reconstruction/far/backbone/` carry Meta copyright
headers derived from DINOv3/VGGT-Ω. Six of them explicitly reference the
DINOv3 License Agreement:

- `attention.py`
- `block.py`
- `ffn_layers.py`
- `layer_scale.py`
- `patch_embed.py`
- `rope_position_encoding.py`

The remaining Meta-derived files in the same directory are `aggregator.py`,
`dense_head.py`, `lora.py`, and `utils.py`; they are covered by the Meta
copyright header and the licenses referenced there.

- Upstream: https://github.com/facebookresearch/dinov3
- Copyright: Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
- License: DINOv3 License (Last Updated: August 19, 2025)
- Full text: [`reconstruction/third_party/DINOv3_LICENSE.md`](third_party/DINOv3_LICENSE.md)
- Vendored license SHA-256: `25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e`
- Redistribution of these files or derivative works must include the DINOv3
  License text and follow its terms, including its publication
  acknowledgement requirement.

## External components (not included in this repository)

- **SphereGlue** — https://github.com/vishalsharbidar/SphereGlue
  The model script and SIFT weights are obtained separately from upstream (see
  `reconstruction/README.md`). Upstream's license and attribution apply; no
  SphereGlue files are bundled here.
- **SkySeg** — https://huggingface.co/JianyuanWang/skyseg
  Optional ONNX sky-mask weights are downloaded separately by the user. The
  upstream repository's terms apply; no SkySeg weights are bundled here.
- **FAR checkpoint (`far_v9.pt`)** — provided separately in the FAR v9 model
  release. Its release license and checksums apply; it is not included here.
- **ROS / Ubuntu / PyTorch / ONNX Runtime and other Python packages** — installed
  by the user or container build, not redistributed in this repository; their
  own licenses apply.
