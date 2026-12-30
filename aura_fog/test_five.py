import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import torch

from HDD_Model.shards import unpack_record, SceneWriter, write_json
from HDD_Model.ssd_cache import IndexedRows, index_shard
from .five_cache import convert, latest_five, raw
from .five_score import score


class Five(unittest.TestCase):
    def test_age_per_radar(self):
        points = np.zeros((40, 7), np.float32)
        points[:, 6] = np.tile(np.arange(-19, 1), 2)
        points[:, 3] = np.arange(40)
        np.testing.assert_array_equal(latest_five(points)[:, 3], [15,16,17,18,19,35,36,37,38,39])
        points[1, 6] = 1
        with self.assertRaises(ValueError):
            latest_five(points)

    def test_real_gate_and_empty_fallback(self):
        xyz = np.column_stack((np.full(200, 8.), np.linspace(-4, 4, 200), np.zeros(200))).astype("f")
        fid = "0"
        seed = raw.frame_seed(3103, "train", fid)
        keep = raw.kept_points(xyz, .4, seed)
        region = raw.partial_azimuth_region(xyz, .4, seed)
        points = np.zeros((400,7), np.float32)
        points[:,:3] = np.repeat(xyz[::2], 4, axis=0)
        points[:,6] = np.tile([-18,-9,-4,0],100)
        gate = SimpleNamespace(history=SimpleNamespace(at=lambda *args: points), cfg={"seed":3103},
                               shift=None, coverage=[raw.FULL_GRID])
        row = dict(frame_id=fid, full_clean_xyz=torch.from_numpy(xyz), fault_kind="partial_loss_40",
                   faulty_xyz=torch.from_numpy(xyz[keep]), clean_ground_mask=torch.zeros(200,dtype=torch.bool),
                   fine_zyx=torch.from_numpy(raw.gate_coordinates(points, region)).long(),
                   filtered_radar=raw.filter_and_crop(torch.from_numpy(points), min_radar_voxels=6))
        label, blob = convert(row, "train", gate)
        self.assertEqual(label, "front")
        new = unpack_record(blob)
        self.assertTrue(torch.equal(new["faulty_xyz"], row["faulty_xyz"]))
        self.assertTrue((new["filtered_radar"][:,6] >= -4).all())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"train").mkdir()
            (root/"index/train").mkdir(parents=True)
            with SceneWriter(root/"train", "scene-0000-00", 2**20) as writer:
                writer.add(fid, blob)
            shard = writer.files[0]
            write_json(root/"manifest.json", {"splits":{"train":writer.files}})
            index_shard(root/"train"/shard["file"], root/"index/train", shard)
            for view, key, field in (("stage2","fine_zyx","fine_zyx"), ("radar","points","filtered_radar")):
                records = IndexedRows(root, root/"index", "train", view, 3103)
                self.assertTrue(torch.equal(records[0][key], new[field]))
            from HDD_Model.ssd_cache import mapped
            mapped.cache_clear()
        points[:,6] = -5
        row["filtered_radar"] = raw.filter_and_crop(torch.from_numpy(points), min_radar_voxels=6)
        self.assertEqual(convert(row,"train",gate), ("empty_radar",None))
        new["fine_zyx"] = new["fine_zyx"][:0]
        counts = score(new, row["fine_zyx"], 3103, torch.zeros(0,dtype=torch.bool))
        self.assertEqual(counts["empty_gate"],1)
        self.assertGreater(counts["missing"],0)
        self.assertEqual(counts["hit"],0)
