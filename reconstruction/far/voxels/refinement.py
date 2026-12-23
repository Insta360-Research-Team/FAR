"""Metric back-projection, persistent voxel fusion, and feature read-back."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import pool_geometry
from .grid import kdtree_knn_interpolation, voxel_indices_from_points, voxel_linear_keys
from .point_transformer import Point, PointTransformerV3, PointTransformerV3Config
from .readback import DownBlock, ZeroConvBlock
from .store import GlobalVoxelStore, VoxelStoreConfig


@dataclass
class VoxelInjection:
    features: torch.Tensor
    token_residual: torch.Tensor
    layers: nn.ModuleList
    gates: nn.ParameterList

    def residual_for(self, site):
        layer = self.layers[site]
        projected = layer(self.features.to(layer.conv1.weight.dtype))
        return projected.permute(0, 2, 3, 1).flatten(1, 2) * self.gates[site].to(projected.dtype)


def fuse(indices, features, valid):
    """Sum G and count the valid observations in each occupied voxel."""
    rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    keys, inverse = torch.unique(voxel_linear_keys(indices)[rows], return_inverse=True)
    sums = features.new_zeros(len(keys), features.shape[-1])
    counts = features.new_zeros(len(keys))
    sums.index_add_(0, inverse, features[rows])
    counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=features.dtype))
    first = torch.zeros_like(keys)
    first.scatter_reduce_(
        0,
        inverse,
        torch.arange(len(inverse), device=indices.device),
        reduce="amin",
        include_self=False,
    )
    return indices[rows[first]], sums, counts


class PersistentVoxelRefinement(nn.Module):
    def __init__(self, *, voxel_size_m, block_edge_m, max_depth_m, max_query_voxels):
        super().__init__()
        self.size = voxel_size_m
        self.max_depth = max_depth_m
        self.budget = max_query_voxels
        self.store_config = VoxelStoreConfig(
            latent_dim=1024, voxel_size_m=self.size, block_edge_m=block_edge_m
        )
        self.store = GlobalVoxelStore(self.store_config)
        self.aligner = nn.Sequential(
            nn.Linear(3072, 1536), nn.GELU(), nn.Linear(1536, 1024), nn.GELU()
        )
        self.point_transformer = PointTransformerV3(PointTransformerV3Config())
        self.downsample = DownBlock()
        self.zero_conv = ZeroConvBlock()
        self.gate_scale = nn.Parameter(torch.ones(1))
        self.zero_conv_layers = nn.ModuleList(ZeroConvBlock() for _ in range(48))
        self.gate_scales = nn.ParameterList(nn.Parameter(torch.ones(1)) for _ in range(48))

    def reset(self):
        self.store.close()
        self.store = GlobalVoxelStore(self.store_config)

    def observe(self, depth, poses, rays, grid):
        points, valid = pool_geometry(
            depth_m=depth,
            transforms=poses,
            erp_rays=rays,
            patch_grid_size=grid,
            max_depth_m=self.max_depth,
        )
        return points, voxel_indices_from_points(points, self.size), valid

    def transform(self, indices, features):
        if len(indices) == 0:
            return features.new_zeros(0, self.point_transformer.config.out_channels)
        grid = indices - indices.min(dim=0, keepdim=True).values
        centres = (indices.float() + 0.5) * self.size
        relative = (centres - centres.mean(dim=0, keepdim=True)) / 250.0
        point = Point(
            feat=features.float(),
            coord=relative.float(),
            grid_coord=grid,
            batch=torch.zeros(len(indices), dtype=torch.long, device=indices.device),
        )
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self.point_transformer(point)["feat"].to(features.dtype)

    def forward(self, features, depth, poses, rays, frame_ids):
        """Query without writing. Only the accepted metric decode can update history."""
        s = len(frame_ids)
        h, w = depth.shape[-2] // 16, depth.shape[-1] // 16
        grid = (h * 2, w * 2)
        aligned = self.aligner(features.float()).reshape(s, h, w, -1).permute(0, 3, 1, 2).float()
        aligned = F.interpolate(aligned, size=grid, mode="bilinear", align_corners=False)
        values = aligned.permute(0, 2, 3, 1).reshape(s, -1, 1024)
        points, indices, valid = self.observe(depth, poses, rays, grid)
        live, sums, counts = fuse(indices.reshape(-1, 3), values.reshape(-1, 1024), valid.flatten())
        active = self.store.prepare_active(
            live_indices=live,
            live_feature_sum=sums,
            live_weight_sum=counts,
            overlap_frame_ids=frame_ids,
            budget=self.budget,
        )
        processed = self.transform(active.indices, active.features)
        read, _ = kdtree_knn_interpolation(
            points.reshape(-1, 3),
            active.indices,
            processed,
            voxel_size_m=self.size,
            neighbours=16,
            query_chunk=512,
        )
        read = torch.where(valid.reshape(-1, 1), read, torch.zeros_like(read))
        latent = self.downsample(read.reshape(s, *grid, -1).permute(0, 3, 1, 2).float())
        residual = (self.zero_conv(latent) * self.gate_scale).permute(0, 2, 3, 1).flatten(1, 2)
        return VoxelInjection(latent, residual, self.zero_conv_layers, self.gate_scales), values

    def commit(self, depth, poses, rays, values, frame_ids):
        # Reproject the published depth, reusing the aligned features. Running
        # PTv3 a second time here would produce an unused read-back.
        grid = (depth.shape[-2] // 8, depth.shape[-1] // 8)
        _, indices, valid = self.observe(depth, poses, rays, grid)
        per_frame = {}
        for i, key in enumerate(frame_ids):
            if self.store.contains_frame(key) or not valid[i].any():
                continue
            feats = values[i][valid[i]]
            per_frame[key] = (indices[i][valid[i]], feats, feats.new_ones(len(feats)))
        if per_frame:
            self.store.commit_new_frames(
                per_frame=per_frame, window_id=str(frame_ids[-1]), frame_ids=frame_ids
            )
        return len(per_frame)
