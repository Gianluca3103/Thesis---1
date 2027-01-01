"""Synthetic evaluation progress without loading a model or the dataset."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

from scripts.watch_vod_geometry import Display


class Progress(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.display = Display(Path(tmp.name))
        self.folder = self.display.folder
        self.folder.mkdir(parents=True)
        self.plan = dict(ids=['00001','00002'],levels=['L4','L3','L2','L1','L0'])

    def put(self, name, data):
        (self.folder/(name+'.json')).write_text(json.dumps(data),encoding='utf-8')

    def screen(self):
        return '\n'.join(self.display.lines(79))

    def test_attach_and_switch(self):
        self.assertIn('Waiting',self.screen())
        self.put('plan',self.plan)
        self.put('status',dict(state='running',scored={'controls':10,'a2c_teacher':5}))
        self.put('gpu_errors',dict(lidiff='failed'))
        (self.folder/'a2c_teacher.log').touch()
        self.assertIn('Latest model log  A2CFlow Teacher',self.screen())
        self.assertIn('FAILED',self.screen())
        self.put('serial_plan',self.plan)
        self.put('queue',dict(active='lidiff'))
        self.put('gpu_errors',{})
        self.assertIn('Active  LiDiff + refine',self.screen())
        self.assertNotIn('FAILED',self.screen())
        for marker in self.display.files('lidiff',0):
            self.assertIn('released_v1_v2_lidiff',str(marker))
            marker.parent.mkdir(parents=True)
            marker.write_text('{}')
            self.assertIn('Next unsaved scan  00001  L4',self.screen())
            marker.with_suffix('.npy').touch()
        self.assertIn('Next unsaved scan  00001  L3',self.screen())

    def test_live_and_stale(self):
        self.put('serial_plan',self.plan)
        self.put('queue',dict(active='a2c_student'))
        self.put('status',dict(state='running',scored={'a2c_student':2}))
        self.screen()
        for i in range(6):
            marker, = self.display.files('a2c_student',i)
            marker.parent.mkdir(parents=True,exist_ok=True)
            marker.with_suffix('.npy').touch()
            marker.write_text('{}')
            os.utime(marker,(1000+i*2,1000+i*2))
        self.assertIn('6/10',self.screen())
        self.assertIn('2.00 s/scan',self.screen())
        self.assertIn('0:08',self.screen())
        self.assertIn('Scored 2/10',self.screen())
        old = time.time()-180
        os.utime(self.folder/'status.json',(old,old))
        self.assertIn('status stale',self.screen())
        self.assertNotIn('Active  A2CFlow',self.screen())
