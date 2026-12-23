"""CPU tests for metric alignment, publication, and persistent fusion."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from far.alignment import Scale, fit_scale, pixels_to_rays
from far.anchors import MetricAnchors, build_metric_anchors, triangulate_pairs
from far.model import FAR, inference_state
from far.rays import token_T_rw
from far.voxels.refinement import fuse
from far.voxels.store import GlobalVoxelStore, VoxelStoreConfig


class GeometryTests(unittest.TestCase):
    def test_wrap_erp_longitude(self):
        rays = pixels_to_rays(8, 16)(np.array([[-0.25, 3.5], [15.75, 3.5]]))
        np.testing.assert_allclose(rays[0], rays[1])
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1)

    def test_sra_uses_relative_translation(self):
        poses = torch.eye(4)[None, None].repeat(1, 2, 1, 1)
        poses[0, 1, 0, 3] = 2
        rays = torch.tensor([0.0, 0.0, 1.0]).expand(1, 2, 3, 3)
        original = token_T_rw(poses, rays, prefix_tokens=1)
        poses[:, :, :3, 3] += torch.tensor([5.0, 6.0, 7.0])
        torch.testing.assert_close(token_T_rw(poses, rays, prefix_tokens=1), original)

    def test_metric_triangulation(self):
        a, b, _ = triangulate_pairs(
            np.array([[0.0, 0.0, 1.0]]),
            np.array([[-0.6, 0.0, 0.8]]),
            np.zeros(3),
            np.array([3.0, 0.0, 0.0]),
        )
        np.testing.assert_allclose(a, [4.0])
        np.testing.assert_allclose(b, [5.0])

    def test_stationary_window_skips_matching(self):
        matcher = Mock()
        anchors = build_metric_anchors(
            torch.zeros(2, 3, 4, 8),
            torch.eye(4).repeat(2, 1, 1),
            matcher=matcher,
            rays_from_pixels=pixels_to_rays(4, 8),
        )
        matcher.correspondences.assert_not_called()
        self.assertIsNone(fit_scale(torch.ones(2, 4, 8), anchors))

    def test_robust_metric_fit(self):
        anchors = MetricAnchors(
            np.zeros(12, dtype=int),
            np.zeros((12, 2)),
            np.array([6.0] * 11 + [300.0]),
            np.ones(12),
            1,
        )
        raw = torch.full((1, 2, 4, 8), 2.0)
        scale = fit_scale(raw, anchors)
        torch.testing.assert_close(scale.apply(raw), torch.full_like(raw, 6.0))
        self.assertIsNone(fit_scale(raw, anchors, min_anchors=13))

    def test_fp32_exponential(self):
        log_scale = 0.333333333
        self.assertEqual(
            Scale(log_scale, 10, 0).factor,
            torch.tensor(log_scale, dtype=torch.float32).exp().item(),
        )


class PublicationTests(unittest.TestCase):
    def predict(self, initial, final):
        # Two synthetic decodes yield different radial depth and confidence.
        aggregator = Mock(patch_token_start=1)
        aggregator.encode.return_value = torch.ones(2, 1, 1)
        aggregator.return_value = [torch.ones(1, 2, 2, 2)]
        refiner = Mock(return_value=(object(), object()))
        refiner.commit.return_value = 2
        alignment = Mock()
        alignment.anchors.return_value = MetricAnchors(
            np.zeros(0), np.zeros((0, 2)), np.zeros(0), np.zeros(0), 2
        )
        raw = torch.ones(1, 2, 2, 2)
        model = SimpleNamespace(
            aggregator=aggregator,
            refinement=refiner,
            sra=object(),
            prior=1.0,
            decode=Mock(side_effect=[(raw, raw), (raw * 5, raw * 2)]),
        )
        with patch("far.model.fit_scale", side_effect=[initial, final]):
            result = FAR.forward(
                model,
                torch.ones(1, 2, 3, 2, 2),
                torch.eye(4).repeat(1, 2, 1, 1),
                None,
                (1, 2),
                alignment,
            )
        alignment.anchors.assert_called_once()
        return result, refiner

    def test_refinement_receives_metric_depth_and_publishes_second_decode(self):
        result, refiner = self.predict(Scale(math.log(2.0), 10, 0), Scale(math.log(3.0), 12, 0))
        torch.testing.assert_close(refiner.call_args.args[1], torch.full((1, 2, 2, 2), 2.0))
        torch.testing.assert_close(result["depth_m"], torch.full((2, 2), 15.0))
        torch.testing.assert_close(result["confidence"], torch.full((2, 2), 1.0 - math.exp(-1)))
        refiner.commit.assert_called_once()
        torch.testing.assert_close(refiner.commit.call_args.args[0][0, -1], result["depth_m"])

    def test_no_evidence_blocks_publication_and_commit(self):
        result, refiner = self.predict(None, None)
        self.assertFalse(result["write_allowed"])
        self.assertIsNone(result["depth_m"])
        refiner.commit.assert_not_called()

    def test_failed_second_fit_falls_back_without_committing(self):
        result, refiner = self.predict(Scale(math.log(2.0), 10, 0), None)
        self.assertFalse(result["refined"])
        torch.testing.assert_close(result["depth_m"], torch.full((2, 2), 2.0))
        refiner.commit.assert_not_called()

    def test_checkpoint_translation_preserves_unknown_keys_for_strict_loading(self):
        state = inference_state(
            dict(
                architecture_version=9,
                **{
                    "ucpe_adapter.a": 1,
                    "voxel_backend.b": 2,
                    "unexpected.x": 3,
                    "camera_head.a": 4,
                },
            )
        )
        self.assertEqual(
            state, {"architecture_version": 9, "sra.a": 1, "refinement.b": 2, "unexpected.x": 3}
        )
        with self.assertRaises(ValueError):
            inference_state(dict(architecture_version=8))


class VoxelTests(unittest.TestCase):
    def setUp(self):
        self.store = GlobalVoxelStore(VoxelStoreConfig(latent_dim=1))
        self.addCleanup(self.store.close)
        self.index = torch.zeros((1, 3), dtype=torch.long)

    def write(self, key, frame_ids):
        entry = (self.index, torch.tensor([[float(key)]]), torch.ones(1))
        return self.store.commit_new_frames(
            per_frame={key: entry}, window_id=str(key), frame_ids=frame_ids
        )

    def test_repeated_window_is_idempotent(self):
        self.write(1, (1,))
        self.assertEqual(self.write(1, (1,)), 0)
        self.assertEqual(len(self.store), 1)

    def test_overlap_is_subtracted_across_multiple_commits(self):
        self.write(1, (1,))
        self.write(2, (1, 2))
        self.write(3, (1, 2, 3))
        # Live frames 2,3,4 each have a new feature of 10. Only frame 1 survives.
        active = self.store.prepare_active(
            live_indices=self.index,
            live_feature_sum=torch.tensor([[30.0]]),
            live_weight_sum=torch.tensor([3.0]),
            overlap_frame_ids=(2, 3, 4),
            budget=10,
        )
        self.assertAlmostEqual(active.features.item(), 31.0 / 4)
        self.write(4, (2, 3, 4))
        self.assertFalse(self.store.contains_frame(1))
        self.assertTrue(self.store.contains_frame(2))

    def test_invalid_observations_do_not_contribute(self):
        _, sums, counts = fuse(
            self.index.expand(3, 3),
            torch.tensor([[1.0], [2.0], [4.0]]),
            torch.tensor([True, False, True]),
        )
        self.assertEqual((sums.item(), counts.item()), (5.0, 2.0))
