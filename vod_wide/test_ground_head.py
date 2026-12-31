import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from .ground_head import Ground, best_height, epoch, examples, grid, merge, repaired_keys, split_ids


class GroundTests(unittest.TestCase):
    def test_merge(self):
        points = np.array([[10.1,.1,.125],[10.3,.1,.125],[10.5,.1,.125],[.1,10.1,.125]],"f4")
        keys = repaired_keys(points)
        out = merge(points[:1],keys,keys[1:2],np.eye(4))
        np.testing.assert_array_equal(out,points[[0,2]])
        np.testing.assert_array_equal(merge(points[:1],keys[:0],[],np.eye(4)),points[:1])

    def test_labels(self):
        with tempfile.TemporaryDirectory() as d:
            src, parent = Path(d)/"fog",Path(d)/"clean"
            for p in (src,parent):
                (p/"prepared").mkdir(parents=True)
            np.savez(src/"prepared/1.npz",observed=[1,4],unsupported=False)
            np.savez(parent/"prepared/1.npz",target=[1,2,3],ng=[3])
            np.savez(src/"prepared/2.npz",unsupported=True)
            rows = examples(src,parent,["1","2"])
            self.assertEqual(len(rows),1)
            np.testing.assert_array_equal(rows[0][1],[2])

    def test_heldout(self):
        ids = {"train":["a","b"],"val":["c"]}
        split = {"train":[["a",4]],"val":[["b",4]]}
        self.assertEqual(split_ids(split,ids)["val"],["b"])
        for invalid in ([["a",4]],[["c",4]],[["b",1]]):
            with self.assertRaises(ValueError):
                split_ids(dict(split,val=invalid),ids)

    def test_head(self):
        torch.set_num_threads(2)
        x = grid([np.array([2,4])],"cpu")
        self.assertTrue(x[0,2,0,0])
        model = Ground()
        logits = model(x)
        self.assertEqual(logits.shape,x.shape)
        logits.mean().backward()
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())
        value, z = best_height(x.float()*5,x)
        self.assertEqual(value.max().item(),0)

    def test_train_and_validate(self):
        torch.set_num_threads(2)
        net = Ground()
        data = [(np.array([5,12]), np.array([3,40]))]
        before = net.head.bias.detach().clone()
        loss,_ = epoch(net,data,1,torch.optim.AdamW(net.parameters()))
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before,net.head.bias))
        _, scores = epoch(net,data,1,calibrate=True)
        self.assertEqual(scores[0]["missing"],2)
        self.assertGreaterEqual(scores[0]["added"],scores[-1]["added"])
