"""CPU contract tests for the resumable release benchmark."""
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from vod_a.release import read,write
from baselines import overnight as run
from baselines.common.data import save
from baselines.evaluation.report import aggregate
from baselines.released import na2d,match


class Overnight(unittest.TestCase):
    def test_attention(self):
        torch.manual_seed(4)
        q,k,v = torch.randn(3,2,4,7,2,3,dtype=torch.float64)
        out = na2d(q,k,v,(3,5),(1,1),.7)
        for i in range(4):
            for j in range(7):
                a,b = min(1,max(0,i-1)),min(2,max(0,j-2))
                x = q[:,i,j]
                y,z = [t[:,a:a+3,b:b+5].reshape(2,15,2,3) for t in (k,v)]
                weights = (.7*(x[:,None]*y).sum(-1)).softmax(1)
                torch.testing.assert_close(out[:,i,j],(weights[...,None]*z).sum(1))

    def test_matching(self):
        a = SimpleNamespace(C=torch.tensor([[0,1,1,1],[0,9,1,0]]))
        b = SimpleNamespace(C=torch.tensor([[0,7,1,1],[0,2,1,1]]),F=torch.tensor([10,20]))
        torch.testing.assert_close(match(None,a,b),torch.tensor([20,10]))

    def test_means(self):
        entries = [dict(method='m',level='L4',region='full',fid=str(i),missing_cells=i,
                        supported_missing=1,chamfer_m=i if i<3 else None) for i in (1,2,3)]
        means = run.Means()
        for row in entries:
            means.add('a',[row])
        self.assertEqual(means.summary(3),[dict(aggregate(entries)[0],cohort='a',scored=3,target=3,complete=True)])

    def test_interrupted_and_resumed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'label_2').mkdir()
            (root/'label_2/00003.txt').write_text('')
            p = np.array([[10,0,0],[11,1,0]],'f')
            data = SimpleNamespace(ids={'final':['00003']},home=root,out=root,sweeps=5,
                scans=SimpleNamespace(lidar=root),calib=lambda f:(np.eye(4),np.eye(4)),
                radar=lambda f:(p,np.eye(4)),observed=lambda f,l:p if l=='L0' else p[:1])
            pairs = [('00003','L4'),('00003','L0')]
            pool = SimpleNamespace(imap=map)
            write(root/'gpu_errors.json',{})
            future = Future()
            future.set_result({})
            (root/'repairs').mkdir()
            np.savez(root/'repairs/00000.npz',**{'00003_4':p[1:],'00003_0':p[:0]})
            run.init_worker(data,root,np.zeros(676),True)
            with patch.dict(run.JOBS,{'test':'test'},clear=True),patch.object(run,'space'),\
                    patch('baselines.evaluation.report.preview'),patch.dict('os.environ',SOURCE5=str(root)):
                for i,(fid,level) in enumerate(pairs):
                    path = root/'predictions'/(run.RUN+'_test')/'final'/level/(fid+'.npy')
                    save(path,p)
                    self.assertFalse(run.ready(data,'test',(fid,level)))
                    write(path.with_suffix('.json'),dict(latency_ms=1.))
                    self.assertEqual(run.monitor(data,pairs,root,pool,future),bool(i))
                    status = read(root/'status.json')
                    self.assertEqual(status['matched'],i+1)
                    self.assertEqual(status['scored']['controls'],2)
                    summary = read(root/'comparison.json')
                    self.assertEqual(len(summary),25*(i+1))
                    self.assertEqual({r['level'] for r in summary},set(l for f,l in pairs[:i+1]))
                    self.assertEqual({r['method'] for r in summary},
                                     {'observed','radar_insert','test','test_repair','r2_repaired'})
                    fault = read(root/'fault.json')
                    self.assertEqual({r['level'] for r in fault},{'L4'})
                    self.assertEqual(next(r['chamfer_m'] for r in fault if r['method']=='r2_repaired'),0.)

    def test_worker_failure_isolated(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = SimpleNamespace(home=root,out=root)
            pairs = [('00003','L4'),('00003','L3')]
            calls = []

            def worker(cmd,**kwargs):
                job = cmd[-2]
                calls.append(job)
                if job=='a2c_teacher':
                    raise RuntimeError('test error')
                fid,level = pairs[calls.count(job)-1]
                for tag in run.tags(job):
                    path = root/'predictions'/(run.RUN+'_'+tag)/'final'/level/(fid+'.npy')
                    save(path,np.ones((2,3),'f'))
                    write(path.with_suffix('.json'),{})

            with patch.object(run,'setup',return_value=root),patch.object(run,'space'), \
                    patch.object(run.subprocess,'run',side_effect=worker), \
                    patch.object(run.traceback,'print_exc'),patch.dict('os.environ',PYTHONPATH=str(root)):
                errors = run.gpu(data,pairs,root)
                self.assertEqual(set(errors),{'a2c_teacher'})
                self.assertEqual(calls[:4],list(run.JOBS))
                self.assertEqual(calls.count('lidiff'),2)
                calls.clear()
                run.gpu(data,pairs,root)
                self.assertEqual(calls,['a2c_teacher'])
