"""Feed the pinned clean, measured, radar and scene trainers only VoD fit/tuning rows."""
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from HDD_Model.shards import worker_sockets
from vod_a.release import SEED, read
from .stage import DIMS


class View(Dataset):
    def __init__(self, cache, split, view, seed):
        if split not in ("train", "val"):
            raise ValueError("Encoder training cannot use official validation")
        self.base = cache.parent/"prepared"
        self.key = {"clean":"target", "faulty":"observed", "radar":"radar"}[view]
        self.ids = read(cache/"manifest.json")["nonempty"][split][self.key]
        self.seed = seed
        self.generator = torch.Generator()
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.generator.manual_seed(self.seed+epoch)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        fid = self.ids[idx]
        with np.load(self.base/(fid+".npz"), allow_pickle=False) as data:
            a = data[self.key]
        if self.key == "radar":
            return dict(frame_id=fid, points=torch.from_numpy(a))
        xyz = np.stack(np.unravel_index(a, DIMS), axis=1).astype("i4")
        return dict(frame_id=fid, cells=torch.from_numpy(xyz))


def make_loader(cache, split, batch_size, *, workers, seed, view, collate, **unused):
    data = View(cache, split, view, seed)
    return DataLoader(data, batch_size=batch_size, shuffle=split=="train", generator=data.generator,
                      num_workers=workers, persistent_workers=workers>0, pin_memory=True,
                      collate_fn=collate, worker_init_fn=worker_sockets)


def fit(out, workers, *, faulty_only=False):
    from HDD_Model.encoders import train_encoders
    from HDD_Model.train_scene_context import train
    device = torch.device("cuda")
    phases = (("faulty",5),) if faulty_only else (("clean",5), ("faulty",5), ("radar",100))
    for phase, epochs in phases:
        torch.manual_seed(SEED)
        print(f"VoD {phase} encoder | {epochs} epochs | {out}")
        args = SimpleNamespace(phase=phase, encoder_epochs=epochs, output=out/"models",
                               cache=out/"cache", workers=workers, seed=SEED, batch_size=4,
                               ssd_index=True, buffer_mib=256, benchmark_frames=0)
        train_encoders(args, device)
        torch.cuda.empty_cache()
    train(out, device, epochs=5, batch_size=2, workers=workers, seed=SEED, skip_test=True)
