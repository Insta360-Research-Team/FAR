"""FAR panoramic reconstruction with known metric camera poses."""

import math

import numpy as np
import torch
from torch import nn

from .alignment import fit_scale
from .backbone.aggregator import Aggregator
from .backbone.dense_head import DenseHead
from .sra import SphericalRayAdapter
from .voxels.refinement import PersistentVoxelRefinement


def inference_state(state):
    """Load a FAR v9 state dictionary and map its architecture names."""
    if int(state["architecture_version"]) != 9:
        raise ValueError("Expected a FAR architecture v9 checkpoint")
    names = {"ucpe_adapter": "sra", "voxel_backend": "refinement"}
    result = {}
    for name, value in state.items():
        prefix, _, tail = name.partition(".")
        if prefix in {"camera_head", "sprope", "ray_adapter"}:
            continue
        key = f"{names[prefix]}.{tail}" if prefix in names else name
        if key in result:
            raise ValueError(f"Duplicate weight {key}")
        result[key] = value
    return result


class FAR(nn.Module):
    image_size = (512, 1024)

    def __init__(self, voxel_config):
        super().__init__()
        self.prior = 1.0
        self.aggregator = Aggregator()
        self.dense_head = DenseHead()
        self.sra = SphericalRayAdapter(1024, 24)
        self.refinement = PersistentVoxelRefinement(**voxel_config)
        self.register_buffer("architecture_version", torch.tensor(9))

    @classmethod
    def load(cls, path, voxel_config, device):
        # The original checkpoint includes the NumPy RNG state and all backbone weights.
        with torch.serialization.safe_globals(
            [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
        ):
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        model = cls(voxel_config)
        model.load_state_dict(inference_state(state.get("model", state)), strict=True)
        return model.eval().requires_grad_(False).to(device)

    def decode(self, images, features):
        depth, conf = self.dense_head(features, images, self.aggregator.patch_token_start)
        if depth.ndim == 5:
            depth = depth.squeeze(-1)
        if conf.ndim == 5:
            conf = conf.squeeze(-1)
        return depth, conf

    def forward(self, images, poses, rays, frame_ids, alignment):
        """Process one window [1,S,3,H,W]. Return only the newest radial depth in metres."""
        patches = self.aggregator.encode(images)
        first = self.aggregator(patches, poses, rays, self.sra)
        raw, first_conf = self.decode(images, first)
        # Match under the same autocast context as the backbone.
        anchors = alignment.anchors(images[0], poses[0])
        initial = fit_scale(raw.float(), anchors)
        # A weak measurement can still become observable after voxel refinement.
        metric = initial.apply(raw) if initial else raw * self.prior
        enc = patches.reshape(1, len(frame_ids), -1, patches.shape[-1])
        dec = first[-1][:, :, self.aggregator.patch_token_start :]
        features = torch.cat((enc, dec), dim=-1)
        injection, values = self.refinement(features, metric, poses, rays, frame_ids)
        second = self.aggregator(patches, poses, rays, self.sra, injection)
        refined, conf = self.decode(images, second)
        fit = fit_scale(refined.float(), anchors)
        if fit is None and initial is None:
            return dict(
                depth_m=None,
                write_allowed=False,
                reason="unreliable_metric_alignment",
                anchor_samples=len(anchors),
            )
        if fit is not None:
            depth = fit.apply(refined)
            scale = fit
        else:
            # If the second fit fails, the measured first pass is safe to serve.
            # There is no accepted refinement to commit.
            depth, conf, scale = metric, first_conf, initial
        confidence = 1.0 - torch.exp(-(conf - 1.0).clamp_min(0.0))
        if not bool((torch.isfinite(depth) & (depth > 0) & torch.isfinite(confidence)).all()):
            raise FloatingPointError("Invalid reconstructed depth or confidence")
        committed = self.refinement.commit(depth, poses, rays, values, frame_ids) if fit else 0
        self.prior = scale.factor
        return dict(
            depth_m=depth[0, -1].float(),
            confidence=confidence[0, -1].float(),
            write_allowed=True,
            refined=fit is not None,
            committed=committed,
            anchor_scale=math.exp(float(np.float32(scale.log_scale))),
            anchor_pairs=anchors.pairs_used,
            anchor_samples=scale.inliers,
            anchor_held=False,
        )
