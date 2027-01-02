import unittest
import torch
import numpy as np
from .pp_features import key, raw_stats, similarity


class Features(unittest.TestCase):
    def test_alignment(self):
        a = key(torch.tensor([[0,0,3,2],[0,0,2,3]]))
        x = torch.eye(2)
        ref = a,x,x
        same = similarity(ref,(a[::-1],x.flip(0),x))
        self.assertAlmostEqual(same["union_cos"],1,places=5)
        part = similarity(ref,(a[:1],x[:1],x*2))
        self.assertEqual(part["pillar_iou"],.5)
        self.assertEqual(part["matched_cos"],1)
        self.assertAlmostEqual(part["union_cos"],.5**.5,places=5)
        self.assertAlmostEqual(part["bev_rel_error"],1)
        with self.assertRaises(ValueError):
            key(torch.zeros((2,4)))

    def test_crop(self):
        r = raw_stats(np.array([[-1,0,0,0],[1,1,1,0],[31,0,0,1]]))
        self.assertEqual(r["points"],2)
        self.assertEqual(r["far30"],1)
        self.assertEqual(r["zero_fraction"],.5)
