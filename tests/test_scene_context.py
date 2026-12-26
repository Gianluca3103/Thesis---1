"""CPU contract tests for the full-view context training and conditioning path."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from HDD_Model.fast_spconv import FastInputs
from HDD_Model.scene_context import SceneAutoencoder, SceneResiduals, target_grid
from HDD_Model.train_scene_context import reconstruction_counts, summary


class SceneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.net = SceneAutoencoder(shape=(8, 16, 16))
        self.cells = torch.tensor([[0, 3, 5, 6], [1, 2, 1, 4], [1, 0, 15, 7]], dtype=torch.int32)
        self.codes = torch.randn(3, 256)

    def test_xyz_to_zyx_and_exact_micro_iou(self):
        truth = target_grid(self.cells, 2, self.net.shape)
        self.assertTrue(truth[1, 7, 15, 0])
        self.assertEqual(int(truth.sum()), 3)
        scores = torch.full(truth.shape, -1.)
        scores[truth] = 0.  # exact threshold ties are positives
        scores[0, 6, 5, 3] = -1.
        scores[1, 1, 1, 1] = 1.
        result = summary(reconstruction_counts(scores, truth))
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (2,1,1))
        self.assertEqual(result["exact_iou"], .5)

    def test_dense_reconstruction_from_coarse_only(self):
        fine, mid, coarse = self.net.encode(self.cells, self.codes, 2)
        self.assertEqual(fine.shape, (2,8,8,16,16))
        self.assertEqual(mid.shape, (2,32,4,8,8))
        self.assertEqual(coarse.shape, (2,128,2,4,4))
        logits = self.net.decode(coarse)
        self.assertEqual(logits.shape, (2,8,16,16))
        logits.square().mean().backward()
        for p in self.net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0.)

    def test_nonlocal_context_does_not_mix_views(self):
        a = self.net.encode(self.cells, self.codes, 2)[-1]
        b = self.net.encode(self.cells[:2], self.codes[:2], 2)[-1]
        torch.testing.assert_close(a[0], b[0])
        # Opposite corner in the same scene receives the global descriptor.
        self.assertFalse(torch.allclose(a[1,96:,0,0,3], b[1,96:,0,0,3]))

    def test_scene_features_never_read_targets_or_gates(self):
        class FakeVoxel(nn.Module):
            def forward(self, cells):
                self.seen = cells
                return cells, torch.ones((len(cells),256))
        class FakeScene:
            def encode(self, source, codes, batch_size):
                return source
        voxel = FakeVoxel()
        fast = FastInputs.__new__(FastInputs)
        fast.encoder = SimpleNamespace(lidar_model=voxel, scene_codec=FakeScene())
        rows = [dict(faulty_xyz=torch.tensor([[1.,-1.,0.], [27.,8.,.3]]))]
        a = fast.scene_maps(rows, "cpu")
        self.assertEqual(len(a), 2)
        rows[0].update(full_clean_xyz=torch.randn(11,3), fine_zyx=torch.zeros(1,3))
        torch.testing.assert_close(a, fast.scene_maps(rows, "cpu"))

    def test_variant_and_coordinate_order(self):
        maps = self.net.encode(self.cells, self.codes, 2)
        widths = (64,128,256)
        for variant in ["B", "C"]:
            adapters = SceneResiduals(variant, widths)
            idx = torch.tensor([[1,1,2,3],[0,0,0,0]], dtype=torch.int32)
            for level, width in enumerate(widths):
                inputs = torch.randn(2, width)
                actual = adapters(level, idx, maps, inputs)
                torch.testing.assert_close(actual, inputs)
                if variant == "B" and level != 2:
                    self.assertIs(actual, inputs)
                    continue
                layer = adapters.adapters[str(level)]
                nn.init.normal_(layer[1].weight)
                out = adapters(level, idx, maps, inputs)
                expected = torch.stack([maps[level][1,:,1,2,3],maps[level][0,:,0,0,0]])
                torch.testing.assert_close(out, inputs+layer(expected))
                self.assertEqual(out.shape, inputs.shape)

if __name__ == "__main__":
    unittest.main()
