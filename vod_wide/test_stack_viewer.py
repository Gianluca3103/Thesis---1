"""Local-only stack preview contract tests with the staged VoD R2 grid."""
import base64
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading
import unittest
from unittest.mock import patch, Mock

import numpy as np

from . import stack_viewer as sv
from . import future


def unpack(row,field):
    return np.frombuffer(base64.b64decode(row[field]),dtype="<u4")


class Viewer(unittest.TestCase):
    def setUp(self):
        sv.grid_check()
        self.current = np.array([[5.,0.,0.],[8.,2.,-1.6]],"f4")
        # A new voxel can gain non-ground evidence after first being seen as ground.
        self.future = [np.array([[10.,0.,0.],[6.,3.,-1.66],[3.,1.,0.]],"f4")]*5
        self.future += [np.array([[6.,3.,-1.51],[30.,0.,1.]],"f4")]*5

    def test_equal_to_training_both_horizons(self):
        plane = (np.array([0.,0.,-1.67]),None)
        with patch.object(future,"plane_support",return_value=plane):
            cache,hidden,_ = future.additions(self.current,self.future,np.eye(4),1)
        with patch.object(sv.future,"plane_support",return_value=plane):
            rows,blocked,ground = sv.layers(self.current,self.future,np.eye(4),"00544",cache)
        self.assertTrue(ground)
        self.assertEqual(len(rows),11)
        self.assertEqual((hidden,blocked),(5,5))
        self.assertEqual(len(unpack(rows[1],"points")),6)
        for tag in ("ng","full"):
            for h in (5,10):
                seen = np.concatenate([unpack(r,tag) for r in rows[1:h+1]])
                np.testing.assert_array_equal(np.sort(seen),cache[tag+str(h)])
        self.assertGreater(len(cache["ng10"]),len(cache["ng5"]))
        self.assertEqual(len(unpack(rows[6],"ng")),2)
        cache["ng10"] = cache["ng10"][:0]
        with patch.object(sv.future,"plane_support",return_value=plane), self.assertRaises(ValueError):
            sv.layers(self.current,self.future,np.eye(4),"00544",cache)

    def test_no_ground_fit_or_empty_window(self):
        rows,_,supported = sv.layers(self.current,[],np.eye(4),"01312")
        self.assertFalse(supported)
        self.assertEqual(len(rows),1)
        self.assertEqual(len(unpack(rows[0],"full")),2)
        self.assertEqual(len(unpack(rows[0],"ng")),0)
        rows,_,_ = sv.layers(self.current,self.future,np.eye(4),"00544")
        self.assertEqual(sum(len(unpack(r,"full")) for r in rows[1:]),0)
        self.assertGreater(len(unpack(rows[1],"points")),0)

    def test_local_server_restricts_frames_and_hosts(self):
        stacks = Mock(ids=["00544"],train={"00544"})
        stacks.view.return_value = {"id":"00544"}
        with ThreadingHTTPServer(("127.0.0.1",0),sv.handler(stacks)) as server:
            thread = threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                def get(path,headers=None):
                    c = HTTPConnection("127.0.0.1",server.server_port,timeout=3)
                    c.request("GET",path,headers=headers or {})
                    r = c.getresponse()
                    result = r.status,r.read()
                    c.close()
                    return result
                self.assertIn(b"LiDAR stack explorer",get("/")[1])
                self.assertEqual(json.loads(get("/index.json")[1]),["00544"])
                for _ in range(2):
                    self.assertEqual(json.loads(get("/frame/00544")[1]),{"id":"00544"})
                stacks.view.assert_called_once_with("00544")
                self.assertEqual(get("/frame/00545")[0],404)
                self.assertEqual(get("/frame/../sources.json")[0],404)
                self.assertEqual(get("/index.json",{"Host":"other.invalid"})[0],403)
            finally:
                server.shutdown()
                thread.join()


if __name__=="__main__":
    unittest.main()
