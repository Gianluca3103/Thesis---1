"""Development-only synthetic tests for accelerated inference and resumption."""
from copy import deepcopy
from concurrent.futures import Future
from threading import Event
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np
import torch

from baselines.released import match
from geometry_speed import runner,worker,switch
from geometry_speed.kernels import Matcher,configuration
from scripts.watch_vod_geometry import Display
from vod_a.release import read,write


class Speed(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_exact_lookup_and_invalidation(self):
        x = NS(C=torch.tensor([[0,1,0,0],[0,2,0,0],[0,7,0,0]]))
        y = NS(C=torch.tensor([[0,0,0,0],[0,2,0,0],[0,7,0,0]]),F=torch.tensor([[2],[3],[5]]))
        matcher = Matcher(audit=True)
        for _ in range(2):
            torch.testing.assert_close(matcher(x,y),match(None,x,y))
        self.assertEqual(matcher.hits,1)
        y.F += 8
        torch.testing.assert_close(matcher(x,y),match(None,x,y))
        x.C[1,1] = 8
        torch.testing.assert_close(matcher(x,y),match(None,x,y))
        y.C = y.C.flip(0)
        torch.testing.assert_close(matcher(x,y),match(None,x,y))
        y.C,y.F = y.C[:1],y.F[:1]
        torch.testing.assert_close(matcher(x,y),match(None,x,y))
        self.assertEqual(matcher.verified,6)
        self.assertEqual(matcher.hits,3)

    def test_gpu_ties_and_bounds(self):
        x = NS(C=torch.tensor([[0,1,0,0],[0,2,0,0]]))
        y = NS(C=torch.tensor([[0,0,0,0],[0,2,0,0]]),F=torch.tensor([[2],[3]]))
        matcher = Matcher(gpu=True,audit=True)
        with patch('geometry_speed.kernels.gpu_neighbors',return_value=(
                torch.tensor([[1.,1.],[0.,4.]]),torch.tensor([[1,0],[1,0]]))):
            torch.testing.assert_close(matcher(x,y),match(None,x,y))
            x.C[1,1] = 3000
            torch.testing.assert_close(matcher(x,y),match(None,x,y))
            self.assertEqual(matcher.gpu_calls,1)

    def test_patch_chunking_and_restore(self):
        class Denoise(torch.nn.Module):
            def forward(self,x,t):
                return x+t
        denoise = Denoise()
        model = NS(steps=50,manual=1,net=NS(ema_model=NS(denoise_fn=denoise)))
        with configuration(model,'patchscene10','4'):
            self.assertEqual((model.steps,model.manual),(10,4))
            x = torch.arange(7)
            torch.testing.assert_close(denoise(x,x),2*x)
        self.assertEqual((model.steps,model.manual),(50,1))

    def test_selection_rejects_drift_small_gain_and_missing_audit(self):
        def probe(option,ms,cd,verified):
            rows = [dict(fid=str(i),level='L2',latency_ms=ms,peak_mib=1,
                         quality={'raw':dict(cd=cd,f=.3,points=1000)}) for i in range(3)]
            return dict(option=option,rows=rows,audit=dict(verified=verified))
        ref = probe('original',100,.1,0)
        slow = probe('cached',96,.1,800)
        fast = probe('keops',50,.1,800)
        choose = lambda *probes:runner.choose('lidiff',[ref,*probes])['selected']
        self.assertEqual(choose(slow),'original')
        self.assertEqual(choose(slow,fast),'keops')
        self.assertEqual(choose(probe('cached',35,.11,800)),'original')
        self.assertEqual(choose(probe('cached',35,.1,0)),'original')
        bad = deepcopy(fast)
        bad['rows'][0]['fid']='new'
        with self.assertRaises(ValueError):
            choose(bad)

    def test_partial_preserved(self):
        paths = {k:self.root/k/'L2/00001.npy' for k in ('raw','refined')}
        p = paths['raw']
        p.parent.mkdir(parents=True)
        np.save(p,np.ones((3,3)))
        write(p.with_suffix('.json'),dict(points=3))
        worker.preserve_partial(paths,self.root/'archive')
        self.assertFalse(p.exists())
        self.assertEqual(len(list((self.root/'archive').rglob('raw_L2_00001.*'))),2)

    def test_separate_patch_progress_and_live_switch_boundary(self):
        d = Display(self.root,True)
        plan = dict(ids=['01311'],levels=['L4'])
        write(d.folder/'serial_plan.json',plan)
        write(d.folder/'status.json',dict(state='running',scored={}))
        write(d.folder/'queue.json',dict(active='patchscene10',phase='development benchmark 2'))
        self.assertIn('development benchmark 2','\n'.join(d.lines(80)))
        self.assertIn('released_v1_patchscene10',d.files('patchscene10',0)[0].parts)
        self.assertIn('released_v1_v2_lidiff',d.files('lidiff',0)[0].parts)
        with patch.object(switch.run,'ready',side_effect=[False,True]):
            switch.boundary(None,'lidiff',plan)
        with patch.object(switch.run,'ready',return_value=False),self.assertRaises(TimeoutError):
            switch.boundary(None,'lidiff',plan,timeout=-1)

    def test_dev_only(self):
        data = NS(ids=dict(dev=['1','3','7'],final=['9']))
        self.assertEqual(worker.dev_pairs(data),[('1','L4'),('3','L2'),('7','L0')])

    def test_scoring_and_timing(self):
        run = runner.run
        folder = self.root/'reports/optimized_v1'
        pair = ('00001','L4')
        (self.root/'label_2').mkdir()
        (self.root/'label_2/00001.txt').write_text('')
        p = np.array([[10,0,0],[11,1,0]],'f')
        data = NS(ids={'final':['00001']},home=self.root,out=self.root,sweeps=5,
                  scans=NS(lidar=self.root),calib=lambda f:(np.eye(4),np.eye(4)),
                  radar=lambda f:(p,np.eye(4)),observed=lambda f,l:p if l=='L0' else p[:1])
        jobs = dict(a2c_student='a2cflow',a2c_teacher='a2cflow',**runner.MODELS)
        events = {job:Event() for job in jobs}
        for job in jobs:
            for tag in run.tags(job):
                path = self.root/'predictions'/run.prediction_name(tag)/'final/L4/00001.npy'
                worker.save(path,p)
                write(path.with_suffix('.json'),dict(implementation='cached',latency_ms=125))
        write(folder/'gpu_errors.json',{})
        run.init_worker(data,folder,np.zeros(676),False)
        done = Future()
        done.set_result({})
        with patch.dict(run.JOBS,jobs,clear=True),patch.object(run,'space'),patch('baselines.evaluation.report.preview'):
            self.assertTrue(run.monitor(data,[pair],folder,NS(imap=map),done,True,events))
            self.assertTrue(all(signal.is_set() for signal in events.values()))
            methods = {r['method'] for r in read(folder/'comparison.json')}
            self.assertTrue({'lidiff','lidiff_refined','patchscene10','patchscene10_repair'}<=methods)
            self.assertNotIn('patchscene',methods)
            runner.timing(data,folder,'lidiff',[pair])
            self.assertEqual(read(folder/'lidiff.timing.json')['cached']['median_ms'],125)

    def test_switch_timeout_resumes_old_controller(self):
        proc = self.root/'100'
        (proc/'task/100').mkdir(parents=True)
        (proc/'stat').write_text('100 (python) T 1')
        (proc/'task/100/children').write_text('101 102 103 104 105 106 107')
        write(self.root/'queue.json',dict(active='lidiff'))
        for n in range(101,108):
            child = self.root/str(n)
            child.mkdir()
            (child/'stat').write_text(f'{n} (python) S 100')
            cmd = switch.CONTROL if n!=107 else [b'-X',b'utf8',*switch.CONTROL,b'lidiff']
            (child/'cmdline').write_bytes(b'python\0'+b'\0'.join(cmd))
        import pathlib
        resolve = lambda s:self.root if s=='/proc' else pathlib.Path(s)
        with (patch.object(switch,'find',return_value=(proc,'log')),
              patch.object(switch,'validate') as validate,patch.object(switch,'snapshot'),
              patch.object(switch,'Path',side_effect=resolve),
              patch.object(switch.os,'pidfd_open',create=True,side_effect=lambda n:n),
              patch.object(switch.os,'close'),
              patch.object(switch.signal,'SIGSTOP',19,create=True),
              patch.object(switch.signal,'SIGCONT',18,create=True),
              patch.object(switch.signal,'pidfd_send_signal',create=True) as send,
              patch.object(switch,'boundary',side_effect=TimeoutError)):
            with self.assertRaises(TimeoutError):
                switch.switch(NS(out=self.root),self.root,{})
            logs = {c.args[0].name:c.args[2] for c in validate.call_args_list}
            self.assertEqual(logs.pop('107'),self.root/'lidiff.log')
            self.assertEqual(logs,{str(n):'log' for n in range(100,107)})
            self.assertEqual([x.args for x in send.call_args_list if x.args[1]],[(100,19),(100,18)])
            self.assertEqual(sorted(x.args[0] for x in send.call_args_list if not x.args[1]),list(range(100,108)))

    def test_reject_wrong_worker_log(self):
        proc = self.root/'107'
        proc.mkdir()
        cmd = [b'-X',b'utf8',*switch.CONTROL,b'lidiff']
        with (patch.object(switch,'args',return_value=cmd),
              patch.object(switch.os,'getuid',return_value=proc.stat().st_uid,create=True),
              patch.object(Path,'samefile',side_effect=[True,False])):
            with self.assertRaisesRegex(RuntimeError,'107 fd/1 .*lidiff.log'):
                switch.validate(proc,self.root,self.root/'lidiff.log',cmd)

    def test_missing_python_pidfd(self):
        with (patch.object(switch.os,'pidfd_open',None,create=True),
              patch.object(switch.os,'O_DIRECTORY',65536,create=True),
              patch.object(switch.os,'O_CLOEXEC',524288,create=True),
              patch.object(switch.os,'open',return_value=43) as opened,
              patch.object(switch.signal,'pidfd_send_signal',None,create=True),
              patch.object(switch.ctypes,'CDLL') as libc):
            fd = switch.open_process(Path('/proc/123'))
            self.assertEqual(opened.call_args.args[0],Path('/proc/123'))
            switch.signal_process(fd,0)
            libc.return_value.pidfd_send_signal.assert_called_once_with(43,0,None,0)

    def test_descriptor_permission_error_is_preserved(self):
        with (patch.object(switch.os,'pidfd_open',side_effect=PermissionError(),create=True),
              patch.object(switch.os,'open') as opened):
            with self.assertRaises(PermissionError):
                switch.open_process(Path('/proc/123'))
            opened.assert_not_called()

    def test_reuse_and_resume(self):
        data = NS(home=self.root)
        old = self.root/'reports/released_v1'
        new = self.root/'reports/optimized_v1'
        pair = ('00001','L4')
        for job in ['controls','a2c_student','a2c_teacher','lidiff','patchscene']:
            write(runner.run.shard(old,job,pair),[job])
        with patch.object(runner.run,'ready',return_value=True):
            runner.reuse(data,new,old,[pair])
            runner.reuse(data,new,old,[pair])
        self.assertEqual(read(runner.run.shard(new,'lidiff',pair)),['lidiff'])
        self.assertFalse(runner.run.shard(new,'patchscene',pair).exists())
        self.assertFalse(runner.run.shard(new,'patchscene10',pair).exists())
        self.assertTrue(runner.run.shard(old,'patchscene',pair).exists())
