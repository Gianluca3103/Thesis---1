"""CPU fixtures. Use the same staged wide coordinates as the Ubuntu launcher."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from baselines.common.data import Data, partition, save, transform, xyz
from baselines.evaluation.metrics import metrics, preservation, distribution
from baselines.evaluation.regions import Masks, boxes, crop, repair, GRID
from baselines.evaluation.report import evaluate
from baselines.radar_diffusion.adapter import bev, decode
from baselines.run import parse
from vod_a.release import splits,read


class Geometry(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[10,0,0],[11,0,0]],'f')
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_splits(self):
        if 'VOD' not in os.environ:
            self.skipTest('Set VOD to verify exact official IDs')
        ids = splits(Path(os.environ['VOD']))
        d = partition(ids)
        self.assertEqual([len(d[k]) for k in ('train','dev','final','buffer')],[4631,413,1296,95])
        held = {int(f)+i for f in d['final']+d['dev'] for i in range(-19,20)}
        self.assertFalse(held.intersection(map(int,d['train'])))
        ids['train'][0] = '99999'
        with self.assertRaises(ValueError):
            partition(ids)

    def test_no_final_training(self):
        data = Data.__new__(Data)
        data.ids = dict(train=[],dev=[])
        with self.assertRaises(ValueError):
            data.pair('00000','L0')
        for args in ('train --model lidiff --run a --split final',
                     'evaluate --run a --split final --limit 3','pilot --split final'):
            with self.assertRaises(SystemExit), patch('sys.stderr'):
                parse(args.split())

    def test_distances(self):
        a,b = self.p[:1],self.p
        row = metrics(a,b)
        self.assertEqual(row['p2gt_m'],0)
        self.assertEqual(row['gt2p_m'],.5)
        self.assertEqual(row['ucd_m'],.5)
        self.assertEqual(row['umhd_m'],.5)
        self.assertEqual(row['mhd_median_m'],.25)
        self.assertEqual(row['chamfer_m'],.25)
        self.assertEqual(row['mhd_m'],.5)
        self.assertAlmostEqual(row['f_0.2'],2/3)
        self.assertEqual(row['iou_0.5'],.5)
        self.assertEqual(row['depth_rmse_m'],0)
        self.assertEqual(metrics(b,a)['chamfer_m'],.25)
        self.assertEqual(metrics(a,b[1:])['depth_mae_m'],1)
        self.assertEqual(metrics(a,b[1:])['jsd_3d_bits'],1)
        self.assertEqual(preservation(a,b,b),.5)

    def test_legacy(self):
        # The legacy Validation adapter imports external HDD data dependencies.
        # Its numerical primitives and region masks need no dataset.
        import vod_a
        with patch.object(vod_a,'inputs',SimpleNamespace(),create=True):
            from vod_wide import point_metrics as old
        for a,b in [(self.p[:1],self.p),(self.p[:0],self.p),(self.p,self.p)]:
            m = old.summarize(old.compare(b,a,{})['measured'])
            new = metrics(a,b)
            self.assertEqual(m['chamfer_m'],new['chamfer_m'])
            self.assertEqual(m['fscore_0p2'],new['f_0.2'])

    def test_exact_iou(self):
        a = np.array([[1.099,0.,0.]])
        b = np.array([[1.101,0.,0.]])
        m = metrics(a,b)
        self.assertEqual(m['iou_0.1'],0)
        self.assertEqual(m['iou_0.2'],1)
        self.assertEqual(m['f_0.1'],1)
        self.assertEqual(distribution(a,a,.2),(1,0))
        self.assertIsNone(metrics(a[:0],a)['chamfer_m'])
        self.assertEqual(metrics(a[:0],a)['f_0.4'],0)
        self.assertIsNone(metrics(a[:0],b[:0])['iou_0.2'])

    def test_pose_map_stays_in_split(self):
        data = Data.__new__(Data)
        data.ids = dict(train=['00020','00021'],dev=['00022'],final=['00019'])
        def pose(fid):
            m = np.eye(4)
            m[0,3] = int(fid)
            return m
        data.pose = pose
        seen = []
        def read_frame(fid,level):
            seen.append(fid)
            return np.array([[2,0,0,.4]],'f')
        data.scans = SimpleNamespace(radar5=lambda fid:np.array([[0,0,0,0,0,0,-1]]),
                                     scan=read_frame)
        out = data.local_map('00020',np.array([[2,0,0,.5]],'f'),4)
        np.testing.assert_array_equal(out[:,0],[2,3])
        self.assertEqual(seen,['00021'])
        with self.assertRaises(ValueError):
            data.local_map('00019',out,1)

    def test_sensor_frame(self):
        mat = np.eye(4)
        mat[:3,3] = [2,1,-1]
        mat[:2,:2] = [[0,-1],[1,0]]
        np.testing.assert_array_equal(transform(transform(self.p,mat),np.linalg.inv(mat)),self.p)
        pts = np.array([[1,0,0],[51.2,0,0],[2,9,0],[5,0,2]],'f')
        np.testing.assert_array_equal(crop(pts,np.eye(4)),pts[:1])
        with self.assertRaises(ValueError):
            xyz(np.array([[np.inf,0,0]]))

    def test_radar_height(self):
        p = np.array([[2,3,0],[2,3,1],[32,0,0]],'f')
        recovered = decode(bev(p)[0].numpy())
        self.assertEqual(recovered.shape,(1,3))
        np.testing.assert_allclose(recovered,p[1:2],atol=30/512)

    def test_fault_gate_and_repair(self):
        p = self.p
        radar = np.array([[11,y,0] for y in np.arange(-.75,.76,.25)])
        mask = Masks(p,p[:1],radar,np.eye(4),[],'00100')
        self.assertEqual(len(mask.clean['fault']),2)
        self.assertEqual(len(mask.clean['missing']),1)
        self.assertTrue(mask.supported.all())
        none = Masks(p,p[:1],radar[:5],np.eye(4),[],'00100')
        self.assertFalse(none.supported.any())
        self.assertEqual(len(none.clean['fault']),2)
        np.testing.assert_array_equal(repair(p[:1],p,np.full(GRID.size,5)),p)
        np.testing.assert_array_equal(repair(p[:1],p,np.zeros(GRID.size)),p[:1])

    def test_report_and_export(self):
        p = self.p
        folder = self.root/'label_2'
        folder.mkdir()
        (folder/'00003.txt').write_text('Car 0 0 0 0 0 0 0 2 1 1 10 1 0 0\n')
        points = np.array([[x,y,-1.7] for x in range(3,12) for y in range(-2,3)],'f')
        clean = np.concatenate((p,points))
        mask = Masks(clean,p,p,np.eye(4),boxes(folder/'00003.txt'),'00003')
        self.assertEqual(len(mask.clean['ground']),len(points))
        self.assertEqual(len(mask.clean['objects']),1)
        data = SimpleNamespace(ids={'train':['00002'],'dev':['00003']},
            scans=SimpleNamespace(lidar=self.root),out=self.root,home=self.root,sweeps=5,
            observed=lambda f,l: clean if l=='L0' else p,
            calib=lambda f:(np.eye(4),np.eye(4)),radar=lambda f:(p,np.eye(4)))
        path = self.root/'predictions/example/dev/L4/00003.npy'
        save(path,clean)
        with self.assertRaises(FileExistsError):
            save(path,p)
        args = parse('pilot --levels L4 --methods example'.split())
        evaluate(args,data)
        report = self.root/'reports/pilot'
        table = read(report/'comparison.json')
        self.assertEqual(len(table),28)
        self.assertTrue((report/'frames.csv').is_file())
        self.assertTrue((report/'preview/L4/example.png').is_file())
        self.assertEqual(next(r['chamfer_m'] for r in table if r['method']=='example'
                              and r['region']=='fault'),0)
