import importlib.util
import unittest

import torch

from models.radar_lidar_stage2.benchmark_backbones import FINE_GRID_SPCONV, build_backbone
from models.radar_lidar_stage2.sparse_geometry import GRID


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("spconv"),
                     "CUDA SpConv required")
class RadarSpConvSingleDownsampleTest(unittest.TestCase):
    def test_bottleneck_keeps_coarse_sites_and_restores_fine_output(self):
        parents = torch.tensor([[0, 7, 9, 3], [0, 8, 9, 3], [0, 8, 10, 4], [1, 7, 9, 3]],
                               device="cuda")
        features = torch.randn((len(parents), 256), device="cuda")
        present = torch.tensor([True, False, True, False], device="cuda")
        times = torch.tensor([999, 333], device="cuda")
        shapes = []

        def capture(_, __, output):
            shapes.append((output.indices.clone(), tuple(output.spatial_shape), output.features.shape[1]))

        model = build_backbone(FINE_GRID_SPCONV, spconv_levels=3, point_offsets=True,
                               spconv_one_downsample=True).cuda()
        for transition in model.down:
            transition.register_forward_hook(capture)
        prediction = model(parents, features, features, features, present, times)
        self.assertEqual(model.widths, (64, 128, 256))
        self.assertEqual(prediction.shape, features.shape)
        self.assertEqual([width for _, _, width in shapes], [128, 256])
        self.assertEqual(shapes[0][1], tuple(size // 2 for size in GRID.shape_zyx))
        self.assertEqual(shapes[0][1], shapes[1][1])
        torch.testing.assert_close(shapes[0][0], shapes[1][0])
        offsets = model.point_offset_head(prediction)
        self.assertEqual(offsets.shape, (len(parents), 3))
        (prediction.square().mean() + (offsets - 0.1).square().mean()).backward()
        gradient = model.down[1].weight.grad
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0)
