import tempfile
import unittest
from pathlib import Path
from vod_pod.xy_stage import stage, BACKBONE


class TestOverlay(unittest.TestCase):
    def test_isolated_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"source", Path(tmp)/"overlay"
            (src/BACKBONE).parent.mkdir(parents=True)
            (dst/"HDD_Model").mkdir(parents=True)
            original = "def forward():\n    for level in range(3):\n        if True:\n            skips.append(sparse)\n"
            (src/BACKBONE).write_text(original)
            trainer = dst/"HDD_Model/train.py"
            trainer.write_text("def attach():\n    if True:\n        if True:\n            model.fusion.use_context_only()\n")
            stage(src,dst)
            self.assertEqual((src/BACKBONE).read_text(),original)
            self.assertIn("level == 2",(dst/BACKBONE).read_text())
            self.assertIn("HorizontalLevel()",trainer.read_text())
            self.assertIn("xy_width=512",(dst/"vod_wide/unified.py").read_text())
            self.assertIn("input_channels=148",(dst/"vod_a/train.py").read_text())
            self.assertIn("xy_level",(dst/"vod_a/train.py").read_text())

    def test_shape(self):
        zyx = (20,256,256)
        for stride in ((2,2,2),(2,2,2),(1,2,2)):
            zyx = tuple(n//s for n,s in zip(zyx,stride))
        self.assertEqual(zyx,(5,32,32))
