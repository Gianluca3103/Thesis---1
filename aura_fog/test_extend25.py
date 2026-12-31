"""Exercise scene selection and restart without network or sensor payloads."""
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch

import pandas as pd

from . import extend25 as a


class TestExpansion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"scenes").mkdir()
        (self.root/".filtered-download").mkdir()
        self.ids = [str(i) for i in range(625)]
        self.index(self.ids[:375])
        self.rows = pd.DataFrame([dict(scene_id=i,scene_path="scenes/"+i,
            dataset_scene_json=json.dumps({"counts":{"boxes_3d_annotated_keyframes":40}}))
            for i in self.ids])

    def index(self, ids):
        (self.root/"dataset.json").write_text(json.dumps({"scenes":[{"scene_id":i} for i in ids]}))

    def test_expansion_and_repeat(self):
        with patch.object(a,"plan_scenes",return_value=list(self.rows.iloc[375:].itertuples())) as plan:
            rows = a.extend(self.root,None,self.rows,set())
            self.assertEqual(len(rows)*40*2,50000)
            self.assertEqual(plan.call_args.args[2],set(self.ids[:375]))
            self.index(self.ids)
            self.assertEqual(len(a.extend(self.root,None,self.rows,set())),625)
            plan.assert_called_once()

    def test_overlap(self):
        with patch.object(a,"plan_scenes",return_value=list(self.rows.iloc[374:624].itertuples())):
            with self.assertRaises(ValueError):
                a.extend(self.root,None,self.rows,set())

    def test_unrelated_data(self):
        self.index(["other"])
        with self.assertRaises(ValueError):
            a.extend(self.root,None,self.rows,set())
