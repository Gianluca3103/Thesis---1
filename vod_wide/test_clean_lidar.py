"""CPU-only fixtures for the Ubuntu clean detector workflow."""
import hashlib
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

import vod_a
from vod_a.release import SEED
from . import clean_lidar as cl, detector_download as dl, safd_adapter as safd


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_digest_and_archive(self):
        path = self.root/"weights.pth"
        with ZipFile(path, "w") as archive:
            archive.writestr("a/data.pkl", b"untrusted bytes")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        dl.verify(path, len(data), digest)
        with self.assertRaises(ValueError):
            dl.verify(path, len(data), "0"*64)
        with self.assertRaises(ValueError):
            dl.verify(path, len(data)+1, digest)
        self.assertEqual(set(dl.FILES), {"ppl_epoch_40.pth", "svefusion_vod.pth"})

    def test_guard(self):
        data = NS(training=True, beta="clear", added=None)
        cl.clean_data(data)
        for key, value in (("training", False), ("beta", "0.200"), ("added", {})):
            with patch.object(data, key, value), self.assertRaises(ValueError):
                cl.clean_data(data)

    def test_skip_existing_sve(self):
        cl.write(self.root/"inventory.json", {"selected_sve": {"epoch": 80}})
        cl.run("train", cl.SVE, self.root, self.root, self.root, {}, self.root)

    def test_clean_rel_inputs_and_optimizer(self):
        # Import with a CPU fixture standing in for the CUDA-only detector module.
        spec = importlib.util.spec_from_file_location("fixture_rel", Path(__file__).with_name("clean_rel.py"))
        rel = importlib.util.module_from_spec(spec)
        fake = NS(VoD=NS(get_pc=lambda data, idx: ("clear", "radar5", idx)))
        with patch.object(vod_a, "detectors", fake, create=True), \
                patch.dict("sys.modules", {"vod_rel.train": NS(FogDataset=object)}):
            spec.loader.exec_module(rel)
        data = rel.CleanREL()
        data.beta, data.added, data.arm = "clear", None, "rel"
        self.assertEqual(data.get_pc("00111"), ("clear", "radar5", "00111"))
        for key, value in (("beta", "0.200"), ("added", {}), ("arm", "l4dr")):
            with patch.object(data, key, value), self.assertRaises(ValueError):
                data.get_pc("00111")
        model = torch.nn.Linear(1, 1)
        fake.trainer = NS(model_fn_decorator=lambda: lambda m, x: (m(x).square().sum(), {}, {}))
        opt, sched = rel.optimizer(model, 5, 4)
        rel.step(model, opt, sched, torch.ones((2, 1)))
        opt2, sched2 = rel.optimizer(model, 5, 4)
        opt2.load_state_dict(opt.state_dict())
        sched2.load_state_dict(sched.state_dict())
        self.assertEqual(sched2.last_epoch, 1)
        self.assertEqual(sched.get_last_lr(), sched2.get_last_lr())

    def test_native_scatter_and_gradient(self):
        x = torch.tensor([[-2., 4.], [1., 3.], [-3., 6.]], requires_grad=True)
        index = torch.tensor([1, 0, 1])
        avg = safd.scatter_mean(x, index)
        top, _ = safd.scatter_max(x, index)
        torch.testing.assert_close(avg, torch.tensor([[1., 3.], [-2.5, 5.]]))
        torch.testing.assert_close(top, torch.tensor([[1., 3.], [-2., 6.]]))
        (avg.sum()+top.sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_reuse_requires_matching_identity(self):
        identity = dict(training="clean", detector=cl.PP, split="split", epochs=80,
                        config="cfg", version="trainer", batch=8, seed=SEED)
        path = self.root/"old.pth"
        previous = lambda: cl.select_previous([path], identity, self.root, {})
        data = dict(epoch=10, model={"p": torch.tensor(1)}, identity=identity, optimizer={"a": 1})
        torch.save(data, path)
        self.assertEqual(previous(), path)
        for key in ("training", "detector", "split", "config", "version", "batch", "seed"):
            torch.save(dict(data, identity={**identity, key: "changed"}), path)
            self.assertIsNone(previous(), key)
        torch.save(dict(data, optimizer=None), path)
        self.assertIsNone(previous())
        torch.save(dict(data, epoch=80, optimizer=None), path)
        self.assertEqual(previous(), path)

    def test_resume_and_best_are_separate(self):
        # Exercise the actual epoch loop with tiny stand-ins, no real data or GPU.
        root, ids = self.root, {"train": ["00001"], "val": ["00002"]}
        work = root/"work"
        output = work/cl.PP
        base = root/"upstream/tools/cfgs/dataset_configs"
        base.mkdir(parents=True)
        (base/"LiDAR_VoD.yaml").write_text("base")
        output.mkdir(parents=True)
        (output/"PP_lidar.yaml").write_text("pp")
        cfg = NS(OPTIMIZATION=NS(NUM_EPOCHS=3))
        data = NS(training=True, added=None, beta="clear")
        class Dataset:
            def __len__(self):
                return 1
        class Batches(list):
            generator = torch.Generator()
        train = Dataset()
        train.__dict__.update(vars(data))
        trainer = NS(set_random_seed=lambda seed: None,
                     training_model=lambda *a: torch.nn.Linear(1, 1),
                     build_optimizer=lambda model, cfg: torch.optim.SGD(model.parameters(), 0.1),
                     loader=lambda *a, **k: Batches([1]),
                     build_scheduler=lambda *a: (None, None))
        seen = []
        def step(model, opt, cfg, sample, step, sched, epoch):
            seen.append(epoch)
            if seen == [1, 2]:
                raise RuntimeError("interruption")
            return 0.2
        det = NS(__file__=__file__, trainer=trainer, epoch_step=step,
                 annotations=lambda *args: [], VoD=lambda *args: train)
        scores = [8., 10., 9.]
        def validation(*args):
            return {"AP_3d": {"R40_moderate": {"mAP": scores.pop(0)}}}
        def launch():
            cl.run("train", cl.PP, root, work, root, ids, root)
        with patch.object(vod_a, "detectors", det, create=True), patch.object(cl, "Scans"), \
                patch.object(cl, "configure", return_value=cfg), patch.object(cl, "validate", validation), \
                patch.object(cl, "save", lambda path, state: torch.save(state, path)), \
                patch.object(torch.cuda, "get_device_name", return_value="fixture"), \
                patch.dict(os.environ, VALIDATE_EVERY="1", PP_BATCH="2", DETECTOR_WORKERS="0"):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                launch()
            launch()
            launch()
        self.assertEqual(seen, [1, 2, 2, 3])
        self.assertEqual(torch.load(output/"best_map.pth", weights_only=True)["epoch"], 2)
        last = torch.load(output/"latest.pth", weights_only=True)
        self.assertEqual(last["epoch"], 3)
        self.assertEqual(len(last["history"]), 3)


if __name__ == "__main__":
    unittest.main()
