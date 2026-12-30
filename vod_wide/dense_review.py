"""Review sampled L4 inner validation frames from one retained dense R2 EMA."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from vod_a.release import EVAL, SEED, Scans, fixed, read, sha, write
from . import review
from .dense_detection import RUNS, run_path
from .dense_snapshot import pin


def identify(root, args):
    """Match both percentages as printed by the trainer. inner_20 is an epoch."""
    if len(args) == 4 and args[0] == "match":
        epoch = int(args[1])
        wanted = tuple(f"{float(x.rstrip('%')):.3f}" for x in args[2:])
        matches = []
        for n, h in RUNS:
            history = run_path(root, n, h)/"r2/history.json"
            if not history.is_file():
                continue
            for row in read(history):
                if row["epoch"] == epoch:
                    scores = row["val"]["fixed"]
                    pair = tuple(f"{100*scores[k]:.3f}" for k in ("fault_area_iou", "scene_iou"))
                    print(f"Radar {n}, future +{h}, epoch {epoch} | fault {pair[0]}% | scene {pair[1]}%")
                    if pair == wanted:
                        matches.append((n, h))
        if len(matches) != 1:
            raise ValueError(f"Expected one run matching {wanted}, found {matches}. "
                             "Specify RADAR_SWEEPS FUTURE_SCANS EPOCH explicitly.")
        n, h = matches[0]
    elif len(args) == 3:
        n, h, epoch = map(int, args)
    else:
        raise ValueError("Use match EPOCH FAULT_PERCENT SCENE_PERCENT or RADAR_SWEEPS FUTURE_SCANS EPOCH")
    review.check((n, h) in RUNS and epoch > 0, "Invalid dense experiment")
    return n, h, epoch


def select(rows, count, frames):
    review.check(len(rows) > 0 and all(level == 4 for _, level in rows), "Expected L4 validation")
    ids = {fid: i for i, (fid, _) in enumerate(rows)}
    review.check(len(ids) == len(rows), "Repeated validation IDs")
    if frames:
        names = [s.strip().zfill(5) for s in frames.split(",")]
        review.check(len(set(names)) == len(names) and all(f in ids for f in names),
                     "FRAMES must be unique inner validation IDs")
        return [ids[f] for f in names]
    review.check(count > 0, "SAMPLES must be positive")
    return np.linspace(0, len(rows)-1, min(len(rows), count), dtype=int).tolist()


def render(ds, i, scans, n, model):
    import torch
    from . import dense
    from vod_a import inputs

    fid, level = ds.rows[i]
    scores = ds.p[i]
    review.check(level == 4 and scores.shape == (676,) and np.isfinite(scores).all(),
                 "Invalid L4 or localization scores for "+fid)
    with inputs.sample(ds.cache, fid, ds.parent) as data:
        obs = data["observed"]
        radar = data["radar"]
        sites = np.argwhere(np.unpackbits(data["support"]).reshape(dense.train.SHAPE)).astype(np.int32)
        row = inputs.select_sites(obs, sites, scores, ds.cutoff)
        row.update(frame_id=str(2*int(fid)), filtered_radar=torch.from_numpy(radar))
        # Same per-frame noise and single-view batch as inner validation, without loss inputs.
        with torch.no_grad():
            predictions, _ = dense.safe_inference([row], *model)
        points = dense.additions(row, obs, *predictions[0], .5)
        target, ng = data["target"], data["ng"]

    transform = inputs.geometry(scans, fid)
    inv = np.linalg.inv(transform)
    clean = inputs.region(scans.scan(fid, "clear"), inv)[:, :3]
    measured = inputs.region(scans.scan(fid, EVAL[4]), inv)[:, :3]
    review.check(np.array_equal(np.unique(dense.keys(clean)), target) and
                 np.array_equal(np.unique(dense.keys(measured)), obs),
                 "Cached and displayed occupancies differ for "+fid)
    active = inputs.gate_keys(row["fine_zyx"].numpy())
    layers, stats = review.partition(obs, target, ng, inputs.gate_keys(sites), active,
                                     review.repaired_keys(points))
    counts = dense.exact(clean, measured, {"fixed": points})
    for name, key in (("measured", "rawFault"), ("fixed", "repairedFault")):
        c = counts[name]
        stats[key] = c["area_hit"]/c["area_union"] if c["area_union"] else None
    stats["outsideFP"] = counts["fixed"]["outside_fp"]
    regions = dense.point_metrics.regions(clean, measured, {"fixed": points})
    for region, key in (("fault", "faultF"), ("far30", "farF")):
        stats[key] = [dense.point_metrics.summarize(regions[region][name])["fscore_0p2"]
                      for name in ("measured", "fixed")]
    raw = review.raw_radar(scans, fid, n, transform)
    return dict(id=fid, level=4, sweeps=n, points=dict(
        clean=review.xyz(clean), measured=review.xyz(measured), raw=review.xyz(raw),
        radar=review.xyz(radar)), cells=layers, stats=stats, boxes=review.boxes(scans, fid),
        scores=scores.tolist(), ages=review.packed(-radar[:, 6], "u1"))


def prepare(root, out, n, h, epoch):
    import torch
    live = run_path(root, n, h)
    review.check((live/"experiment.json").is_file(), f"Missing dense experiment {live}")
    # Reuse an existing detector snapshot when available, never create or modify one.
    snapshot = run_path(root/"snapshots"/f"epoch{epoch}", n, h)
    if not (out/"r2/best_fault_area.ckpt").exists() and (snapshot/"r2/best_fault_area.ckpt").is_file():
        checkpoint = pin(live, snapshot, epoch)
    else:
        checkpoint = pin(live, out, epoch)

    from . import dense
    torch.set_num_threads(1)
    vod = Path(os.environ["VOD"])
    source = Path(os.environ["L4_SOURCE"])/f"radar{n}"
    cache = source/"prepared"
    _, _, digest = dense.setup(vod, source, out, root, n, h)
    review.check(digest == sha(live/"experiment.json"), "Dense experiment or trainer source changed")
    fixed(out/"viewer.json", dict(epoch=epoch, threshold=.5, experiment=digest,
                                  checkpoint=sha(checkpoint), version=1))
    ds = dense.train.FogRows(cache, "val")
    indices = select(ds.rows, int(os.getenv("SAMPLES", "16")), os.getenv("FRAMES"))
    ids = [ds.rows[i][0] for i in indices]
    print(f"Reviewing {len(ids)}/{len(ds)} inner validation frames | L4 | R2 cutoff 0.500")
    folder = out/"frames"
    folder.mkdir(exist_ok=True)
    model = None
    for j, (fid, i) in enumerate(zip(ids, indices), 1):
        path = folder/(fid+".json.gz")
        if path.is_file():
            print(f"[{j}/{len(ids)}] {fid} cached")
            continue
        if model is None:
            scans = Scans(vod, read(source/"release.json"))
            review.check(torch.cuda.is_available(), "CUDA required to preview new frames")
            torch.cuda.set_per_process_memory_fraction(.22, 0)
            torch.manual_seed(SEED)
            model = dense.load_net(checkpoint, dense.settings(source), {"epoch": epoch}, digest,
                                   cache, torch.device("cuda"), radius=1.6, digest_key="future_supervision")
        frame = render(ds, i, scans, n, model)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(review.encode(frame), compresslevel=1))
        tmp.replace(path)
        stats = frame["stats"]
        print(f"[{j}/{len(ids)}] {fid} | {stats['eligible']:,} eligible | "
              f"{stats['hits']:,}/{stats['added']:,} additions match clean voxels")
    info = dict(epoch=epoch, preview=True, future=h, total=len(ds), cutoff=ds.cutoff/dense.train.SCALE,
                threshold=.5, summary={}, detection={})
    write(out/"index.json", dict(ids=ids, info=info))
    print("Previews saved in", folder)


class Preview:
    def __init__(self, out, n):
        self.folder, self.n = out/"frames", n
        index = read(out/"index.json")
        self.ids, self.info = index["ids"], index["info"]

    def frame(self, i, level):
        review.check(level == 4, "This checkpoint preview is L4 only")
        fid = self.ids[i]
        review.check(fid.isdigit() and len(fid) == 5, "Invalid frame ID")
        data = json.loads(gzip.decompress((self.folder/(fid+".json.gz")).read_bytes()))
        review.check((data["id"], data["level"], data["sweeps"]) == (fid, 4, self.n),
                     "Mismatched preview frame")
        return data


def main():
    root = Path(os.environ["DENSE"])
    n, h, epoch = identify(root, sys.argv[2:])
    out = run_path(root/"previews"/f"epoch{epoch}", n, h)
    if sys.argv[1] == "prepare":
        print(f"VoD R2 | {n} radar sweeps | future +{h} training targets | EMA epoch {epoch}")
        prepare(root, out, n, h, epoch)
    elif sys.argv[1] == "serve":
        review.serve({n: Preview(out, n)}, int(os.getenv("PORT", "8776")))
    else:
        raise ValueError("Expected prepare or serve")


if __name__ == "__main__":
    main()
