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
from baselines import handoff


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
                job = cmd[-1]
                self.assertIn('utf8',cmd)
                self.assertEqual(kwargs['env']['PYTHONUTF8'],'1')
                self.assertNotIn('timeout',kwargs)
                calls.append(job)
                if job=='a2c_teacher':
                    raise RuntimeError('test error')
                for fid,level in pairs:
                    for tag in run.tags(job):
                        path = root/'predictions'/run.prediction_name(tag)/'final'/level/(fid+'.npy')
                        save(path,np.ones((2,3),'f'))
                        write(path.with_suffix('.json'),{})

            with patch.object(run,'setup',return_value=root),patch.object(run,'space'), \
                    patch.object(run.subprocess,'run',side_effect=worker), \
                    patch.object(run.traceback,'print_exc'),patch.dict('os.environ',PYTHONPATH=str(root)):
                signals = {job:SimpleNamespace(wait=lambda job=job:calls.append(job+' scored'))
                           for job in run.JOBS}
                errors = run.gpu(data,pairs,root,signals)
                self.assertEqual(set(errors),{'a2c_teacher'})
                self.assertEqual(calls,['a2c_student','a2c_student scored','a2c_teacher',
                                       'lidiff','lidiff scored','patchscene','patchscene scored'])
                calls.clear()
                run.gpu(data,pairs,root)
                self.assertEqual(calls,['a2c_teacher'])

    def test_scheduler_restarts_on_cpu(self):
        # The shared Stage II interpreter does not need the LiDiff packages.
        with patch.dict('sys.modules',yaml=None):
            from baselines.lidiff.adapter import Model as LiDiff

        class Schedule:
            config = {'steps':50}
            cuda = False

            @classmethod
            def from_config(cls,config):
                assert config==cls.config
                return cls()

            def set_timesteps(self,steps):
                assert not self.cuda and steps==50

        model = LiDiff.__new__(LiDiff)
        model.steps = 50
        def complete(points):
            self.assertFalse(model.net.dpm_scheduler.cuda)
            model.net.dpm_scheduler.cuda = True
            return points,points
        model.net = SimpleNamespace(hparams={'data':{'num_points':10}},dpm_scheduler=Schedule(),
                                    complete_scan=complete)
        for _ in range(2):
            old = model.net.dpm_scheduler
            old.cuda = True
            model.predict(np.array([[6,0,0]],'f'),'00003')
            self.assertIsNot(old,model.net.dpm_scheduler)

    def test_checkpoint_and_plan_guards(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'radar5/reports/released_v1'
            plan = dict(weights={},code={'overnight.py':'new'},inputs='fixed')
            write(folder/'serial_plan.json',plan)
            handoff.check_plan(folder,plan)
            with self.assertRaises(ValueError):
                handoff.check_plan(folder,dict(plan,inputs='modified'))
            path = root/'radar5/predictions/released_v1_a2c_teacher/final/L1/00012.npy'
            save(path,np.ones((1,3),'f'))
            write(path.with_suffix('.json'),dict(points=1))
            write(path.with_name('00013.json'),dict(points=1))
            dest = handoff.snapshot(root,folder,plan,'test')
            self.assertEqual(read(dest/'resume.json')['counts'],{'released_v1_a2c_teacher':1})
            self.assertEqual(read(dest/'serial_plan.json'),plan)
            self.assertTrue(path.is_file())

    def test_reject_gpu_pid(self):
        with TemporaryDirectory() as tmp:
            proc = Path(tmp)
            (proc/'cmdline').write_bytes(b'python\x00-u\x00-m\x00baselines.overnight\x00patchscene\x00480\x00')
            with self.assertRaises(ValueError):
                handoff.controller(proc,proc)

    def test_handoff_leaves_inflight_gpu_alone(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmd = [b'python',b'-u',b'-m',b'baselines.overnight']
            tasks = root/'10/task/10'
            tasks.mkdir(parents=True)
            (tasks/'children').write_text('11 12 13 14 15 16 17')
            for pid in range(11,18):
                proc = root/str(pid)
                proc.mkdir()
                args = cmd+([b'a2c_teacher',b'480'] if pid==17 else [])
                (proc/'cmdline').write_bytes(b'\0'.join(args))
                (proc/'stat').write_text(f'{pid} (python) S 10 0')
            with (patch.object(handoff,'Path',return_value=root),
                  patch.object(handoff,'controller',return_value=(cmd,'log')),
                  patch.object(handoff.os,'pidfd_open',create=True,side_effect=lambda n:n),
                  patch.object(handoff.os,'close'),
                  patch.object(handoff.signal,'pidfd_send_signal',create=True) as send):
                handoff.retire(10,root)
                self.assertEqual([call.args[0] for call in send.call_args_list],list(range(10,17)))
                send.reset_mock()
                (tasks/'children').write_text('11 17')
                with self.assertRaises(ValueError):
                    handoff.retire(10,root)
                send.assert_not_called()
