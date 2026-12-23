"""Sequential, lossless frame records with bounded RAM shuffling."""

import io
import json
import os
import random
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, RandomSampler


def write_json(path, value):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def pack_record(frame_id, clean, keep, ground, radar, gate, fault, *, compressed=False):
    stream = io.BytesIO()
    save = np.savez_compressed if compressed else np.savez
    save(stream, frame_id=frame_id, clean=np.asarray(clean, dtype=np.float32),
         keep=np.packbits(keep), ground=np.packbits(ground),
         radar=np.asarray(radar, dtype=np.float32), gate=np.asarray(gate, dtype=np.int16),
         fault=fault)
    return stream.getvalue()


def unpack_record(blob, view="stage2"):
    with np.load(io.BytesIO(blob), allow_pickle=False) as record:
        frame_id = str(record["frame_id"])
        if view == "radar":
            return {"frame_id": frame_id, "points": torch.from_numpy(record["radar"])}
        clean = record["clean"]
        if view == "clean":
            return {"frame_id": frame_id, "xyz": torch.from_numpy(clean)}
        n = len(clean)
        keep = np.unpackbits(record["keep"], count=n).astype(bool)
        if view == "faulty":
            return {"frame_id": frame_id, "xyz": torch.from_numpy(clean[keep])}
        ground = np.unpackbits(record["ground"], count=n).astype(bool)
        non_ground = torch.from_numpy(clean[~ground])
        return {"frame_id": frame_id, "fault_kind": str(record["fault"]),
                "full_clean_xyz": torch.from_numpy(clean),
                "faulty_xyz": torch.from_numpy(clean[keep]),
                "filtered_radar": torch.from_numpy(record["radar"]),
                "fine_zyx": torch.from_numpy(record["gate"]).long(),
                "clean_ground_mask": torch.from_numpy(ground),
                "non_ground_xyz": non_ground, "radar_target_xyz": non_ground}


class SceneWriter:
    """Publish shards atomically and commit the scene only after its last shard."""

    def __init__(self, directory, name, limit):
        self.directory, self.name, self.limit = directory, name, limit
        self.files = []
        self.tar = None
        self.count = self.size = 0

    def _close(self):
        if self.tar is None:
            return
        self.tar.close()
        self.tar = None
        os.replace(self.temporary, self.destination)
        self.files.append({"file": self.destination.name, "count": self.count,
                           "bytes": self.destination.stat().st_size})

    def add(self, frame_id, blob):
        if self.tar is None or self.size + len(blob) > self.limit:
            self._close()
            self.destination = self.directory / f"{self.name}-{len(self.files):02d}.tar"
            self.temporary = self.destination.with_suffix(".tar.part")
            self.tar = tarfile.open(self.temporary, "w|")
            self.size = self.count = 0
        member = tarfile.TarInfo(f"{frame_id}.npz")
        member.size = len(blob)
        self.tar.addfile(member, io.BytesIO(blob))
        self.size += len(blob) + 1024
        self.count += 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self._close()
        elif self.tar is not None:
            self.tar.close()
            self.temporary.unlink(missing_ok=True)


class ShardRows(IterableDataset):
    def __init__(self, root, split, *, buffer_bytes=0, seed=3103, view="stage2"):
        self.root = Path(root)
        self.split = split
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.shards = manifest["splits"][split]
        self.buffer_bytes = buffer_bytes
        self.seed = seed
        self.view = view
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        if not len(self):
            raise ValueError(f"No usable examples in {split}")

    def set_epoch(self, epoch):
        self.epoch.fill_(epoch)

    def __len__(self):
        return sum(shard["count"] for shard in self.shards)

    def _blobs(self, shards):
        for shard in shards:
            path = self.root / self.split / shard["file"]
            if path.stat().st_size != shard["bytes"]:
                raise OSError(f"Shard size changed: {path}")
            count = 0
            with tarfile.open(path, "r|", bufsize=1024 * 1024) as archive:
                for member in archive:
                    if not member.isfile() or not member.name.endswith(".npz"):
                        raise OSError(f"Unexpected record in {path}: {member.name}")
                    with archive.extractfile(member) as record:
                        blob = record.read()
                    if len(blob) != member.size:
                        raise OSError(f"Truncated record in {path}: {member.name}")
                    count += 1
                    yield blob
            if count != shard["count"]:
                raise OSError(f"Wrong record count in {path}")

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        if worker is not None and worker.num_workers != 1:
            raise RuntimeError("The HDD loader uses one reader per drive")
        rng = random.Random(self.seed + int(self.epoch))
        shards = self.shards.copy()
        if not self.buffer_bytes:
            for blob in self._blobs(shards):
                yield unpack_record(blob, self.view)
            return
        rng.shuffle(shards)
        pool, size = [], 0
        for blob in self._blobs(shards):
            pool.append(blob)
            size += len(blob)
            while size > self.buffer_bytes:
                index = rng.randrange(len(pool))
                pool[index], pool[-1] = pool[-1], pool[index]
                item = pool.pop()
                size -= len(item)
                yield unpack_record(item, self.view)
        rng.shuffle(pool)
        while pool:
            yield unpack_record(pool.pop(), self.view)


def as_rows(rows):
    return rows


def worker_sockets(_):
    # NTFS on SSD2 cannot host the Unix sockets used by PyTorch workers.
    if Path("/dev/shm").is_dir():
        tempfile.tempdir = "/dev/shm"


def make_loader(root, split, batch_size, *, buffer_mib=256, workers=1, seed=3103,
                view="stage2", collate=as_rows, index=None):
    sampler = None
    if index is None:
        dataset = ShardRows(root, split, buffer_bytes=buffer_mib * 2**20 if split == "train" else 0,
                            seed=seed, view=view)
    else:
        from .ssd_cache import IndexedRows
        dataset = IndexedRows(root, index, split, view, seed)
        if split == "train":
            sampler = RandomSampler(dataset, generator=dataset.generator)
        else:
            # Training workers stay alive while validation runs.
            workers = min(workers, 4)
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers, collate_fn=collate,
                      sampler=sampler, worker_init_fn=worker_sockets,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
                      prefetch_factor=(1 if index is not None else 2) if workers else None)
