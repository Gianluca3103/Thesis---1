"""Fit one L4 measured LiDAR codec and supply history-specific frozen radar encoders."""
from functools import partial
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from HDD_Model import encoders, train_scene_context
from HDD_Model.shards import worker_sockets
from vod_fog.cache import SHAPE, _json
from .experiment_b_data import save_once
from .five_cache import RUN
from .r2_compare import read, sha256
from .r2_metrics import require
from .radius_data import SEED
from .run_radius import parameters

ENC = Path("aeva20_5_5_100_x0_t999/models/autoencoders")
CLEAN = Path("clean_lidar/best.ckpt")
FAULTY = Path("faulty_lidar_voxel/best.ckpt")
RADAR = Path("radar_voxel/best.ckpt")


class View(Dataset):
    def __init__(self, root, split, view, seed):
        require(split in ("train","val") and view in ("faulty","radar"), "Bad pretraining request")
        self.ids = read(root/"radar5/prepared/nonempty.json")[split][view]
        self.folder, self.view = root/"frames"/split, view
        self.generator, self.seed = torch.Generator(), seed
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.generator.manual_seed(self.seed+epoch)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        fid = self.ids[index]
        with np.load(self.folder/(fid+".npz"), allow_pickle=False) as d:
            if self.view == "radar":
                return dict(points=torch.from_numpy(d["radar5"]), frame_id=fid)
            cells = np.argwhere(np.unpackbits(d["observed"]).reshape(SHAPE)).astype("i4")
            return dict(cells=torch.from_numpy(cells), frame_id=fid)


def loader(root, cache, split, batch_size, *, seed, view, workers, collate, **unused):
    data = View(root, split, view, seed)
    return DataLoader(data, batch_size=batch_size, generator=data.generator, shuffle=split=="train",
                      num_workers=workers, persistent_workers=workers>0, pin_memory=True,
                      collate_fn=collate, worker_init_fn=worker_sockets)


def verify(path, digest):
    state = torch.load(path, map_location="meta", weights_only=True)
    require(state["identity"]["manifest_sha256"] == digest, f"Wrong encoder cohort at {path}")
    return state


def copy_selected(src, dest):
    """NTFS mounts need not support symlinks. Never overwrite an existing selection."""
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        shutil.copyfile(src, tmp)
        require(sha256(src)==sha256(tmp), f"Copy failed at {dest}")
        tmp.replace(dest)
    require(sha256(src)==sha256(dest), f"Selected encoder changed at {dest}")


def fit_lidar(root, workers, device):
    shared = root/"shared"
    clean = shared/ENC/CLEAN
    teacher = encoders.build_lidar_autoencoder(width=64, levels=0).to(device)
    teacher.load_state_dict(torch.load(clean,map_location="cpu",weights_only=True)["model_state"])
    teacher.eval().requires_grad_(False)
    faulty = encoders.LidarLatentEncoder("voxelnet", 64, fine_grid=True).to(device)
    digest = sha256(shared/"cache/manifest.json")
    args = SimpleNamespace(cache=shared/"cache", output=(shared/ENC).parent,
                           ssd_index=True, buffer_mib=256, workers=workers, seed=SEED,
                           benchmark_frames=0, encoder_epochs=5, batch_size=4)

    def run(data, optimizer, label):
        return encoders.faulty_epoch(faulty, teacher, data, device, optimizer, label)

    with patch.object(encoders, "make_loader", partial(loader, root)):
        encoders.fit(args, faulty, "faulty_lidar_voxel", "faulty", encoders.clean_collate, run,
                     dict(variant="voxelnet", width=64, fine_grid=True, decoder_sha256=sha256(clean),
                          source_fault_manifest_sha256={s:digest for s in ("train","val")}),
                     lr=3e-4, batch_size=4, loss_key="loss", metric_key="iou")
    del faulty, teacher
    with patch.object(train_scene_context, "make_loader", partial(loader, root)):
        train_scene_context.train(shared, device, epochs=5, batch_size=2, workers=workers,
                                  seed=SEED, skip_test=True)


def radar_five(work, root, parent, workers, device):
    """Reuse an already completed, matched five-sweep self-AE, else train on L4's radar."""
    old = work/RUN
    candidate = old/"models/autoencoders"/RADAR
    manifest = old/"cache/manifest.json"
    rec = root/"radar5/radar_source.json"
    if rec.exists():
        choice = read(rec)
    else:
        choice = {"source":"paired"}
        if candidate.exists() and manifest.is_file() and candidate.with_name("last.ckpt").exists():
            cfg = read(manifest)["config"]
            if cfg.get("sweeps")==5 and cfg.get("parent_sha256")==parent:
                digest = sha256(manifest)
                if verify(candidate.with_name("last.ckpt"), digest)["epoch"] >= 100:
                    verify(candidate, digest)
                    choice = dict(source="five_self_ae", digest=digest, sha=sha256(candidate))
        save_once(rec, _json(choice))
    if choice["source"] == "five_self_ae":
        print("Reusing completed five-sweep radar VoxelNet from the matching AEVA parent")
        require(sha256(candidate)==choice["sha"], "Five-sweep encoder changed")
        return candidate, choice["digest"]
    print("Training five-sweep radar VoxelNet on paired radar | 100 epochs | resumes automatically")
    torch.manual_seed(SEED)
    args = SimpleNamespace(cache=root/"shared/cache", output=root/"radar5/models", workers=workers,
                           seed=SEED, ssd_index=True, buffer_mib=256, benchmark_frames=0,
                           encoder_epochs=100, batch_size=4)
    with patch.object(encoders, "make_loader", partial(loader,root)):
        encoders.train_radar(args, device)
    return args.output/"autoencoders"/RADAR, sha256(args.cache/"manifest.json")


def pretrain(work, root, workers):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    original, shared = work/ENC, root/"shared"
    parent = sha256(work/"cache/manifest.json")
    require(read(root/"plan.json")["parent"] == parent, "Changed source manifest")
    verify(original/CLEAN, parent)
    verify(original/RADAR, parent)
    (shared/"cache").mkdir(exist_ok=True, parents=True)
    save_once(shared/"cache/manifest.json", _json(dict(parent=parent, plan=sha256(root/"plan.json"),
        implementation=sha256(Path(__file__)), inputs=sha256(root/"radar5/prepared/nonempty.json"),
        clean=sha256(original/CLEAN), level=4, radar_epochs_if_needed=100)))
    copy_selected(original/CLEAN, shared/ENC/CLEAN)
    print("Reusing clean teacher. Training L4 measured VoxelNet and full-scene codec once (5 + 5 epochs)")
    fit_lidar(root, workers, device)
    digest = sha256(shared/"cache/manifest.json")
    verify(shared/ENC/FAULTY, digest)
    verify(shared/train_scene_context.TAG/"best.ckpt", digest)
    torch.cuda.empty_cache()
    five, five_hash = radar_five(work, root, parent, workers, device)
    for n,radar,radar_hash in ((5,five,five_hash),(20,original/RADAR,parent)):
        verify(radar, radar_hash)
        folder = root/f"radar{n}"/"frozen"
        for path in (CLEAN,FAULTY):
            copy_selected(shared/ENC/path, folder/path)
        copy_selected(radar, folder/RADAR)
        save_once(folder/"sources.json", _json(dict(sweeps=n, clean=parent, measured=digest,
            radar=radar_hash, files={path.as_posix():sha256(folder/path) for path in (CLEAN,FAULTY,RADAR)})))


def settings(root, n):
    shared = root/"shared"
    args = parameters(shared)
    args.encoders = root/f"radar{n}"/"frozen"
    info = read(args.encoders/"sources.json")
    # The pinned single-manifest validator cannot handle a clean parent plus
    # derived L4 and radar caches. Check all three digests and their bindings here.
    require(info["sweeps"]==n and info["clean"]==read(root/"plan.json")["parent"]
            and info["measured"]==sha256(shared/"cache/manifest.json"), "Mismatched encoder bundle")
    for path, key in ((CLEAN,"clean"),(FAULTY,"measured"),(RADAR,"radar")):
        verify(args.encoders/path, info[key])
        require(sha256(args.encoders/path)==info["files"][path.as_posix()], f"Modified {path}")
    args.ssd_index = None
    return args


if __name__ == "__main__":
    pretrain(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
