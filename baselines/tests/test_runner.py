"""Check training and held-out inference control flow with synthetic CPU networks."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import torch
import numpy as np
from baselines.common import engine
from baselines.patchscene.adapter import chunked
from baselines.run import parse
from vod_a.release import read, write


class Model:
    def __init__(self):
        self.net = torch.nn.Linear(1,1,bias=False)
        torch.nn.init.zeros_(self.net.weight)

    def loss(self,batch):
        return (self.net(torch.ones(len(batch),1))-1.).square().mean()

    def optimizer(self,lr):
        return torch.optim.SGD(self.net.parameters(),lr)

    def predict(self,x,fid):
        return {'raw':x}


class Runner(unittest.TestCase):
    def test_batch_and_chunks(self):
        order = list(engine.batches(list('12345678'),0,2,0,2))
        other = list(engine.batches(list('12345678'),0,2,1,2))
        self.assertEqual(len(set(x[0] for rows in order+other for x in rows)),8)
        f = lambda x,t,pos: x+t+pos
        x = torch.arange(5)
        torch.testing.assert_close(chunked(f,2)(x,x,pos=x),3*x)

    def test_resume_and_select(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write(out/'inputs.json',{'test':1})
            data = SimpleNamespace(out=out,home=out,ids={'train':['00001','00002'],'dev':['00003']},
                                   pair=lambda *a, **k:(None,None),sweeps=5)
            cfg = dict(epochs=3,batch=1,lr=.1)
            a = parse('train --model radar_diffusion --run fixture'.split())
            a.folder = out/'training/fixture'
            def stop(path,state):
                engine.atomic_original(path,state)
                if path.name=='latest.pth':
                    raise InterruptedError()
            with patch.object(engine,'build',side_effect=lambda *args:(Model(),cfg)), \
                    patch.object(torch.cuda,'reset_peak_memory_stats'), \
                    patch.object(torch.cuda,'max_memory_allocated',return_value=0), \
                    patch.object(engine,'atomic_original',engine.atomic,create=True):
                with patch.object(engine,'atomic',stop),self.assertRaises(InterruptedError):
                    engine.train(a,data)
                engine.train(a,data)
                engine.train(a,data)
                history = read(a.folder/'metrics.json')
                self.assertEqual(len(history),3)
                self.assertLess(history[-1]['dev_loss'],history[0]['dev_loss'])
                self.assertEqual(engine.load(a.folder/'selected.ckpt')['epoch'],3)
                self.assertEqual(engine.load(a.folder/'latest.pth')['step'],6)

    def test_radar_does_not_read_lidar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/'inputs.json',{})
            data = SimpleNamespace(out=root,home=root,ids={'dev':['00002']},sweeps=5,
                                   radar=lambda fid:np.array([[2,3,1]],dtype='f'))
            a = parse('infer --model radar_diffusion --run fixture'.split())
            a.folder = root
            net = Model()
            state = dict(state_dict=net.net.state_dict(),identity=dict(input=engine.sha(root/'inputs.json'),
                         model=a.model,flow_stage='teacher'))
            engine.atomic(root/'selected.ckpt',state)
            with patch.object(engine,'build',return_value=(net,{'commit':'fixture'})), \
                    patch.object(torch.cuda,'reset_peak_memory_stats'),patch.object(torch.cuda,'synchronize'), \
                    patch.object(torch.cuda,'max_memory_allocated',return_value=0):
                engine.infer(a,data)
            for level in a.levels:
                np.testing.assert_array_equal(np.load(root/'predictions/fixture/dev'/level/'00002.npy'),
                                              data.radar('00002'))
