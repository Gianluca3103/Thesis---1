"""Evaluate a specific retained dense R2 EMA before its training run finishes."""
import csv
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from vod_a.release import SEED, read, sha, write, fixed
from . import dense_detection as dd


def pin(live, out, epoch):
    """Read each atomically replaced file once. Never reopen the live path to copy it."""
    import torch

    if live.resolve() == out.resolve():
        raise ValueError("A snapshot needs its own directory")
    folder = live/"r2"
    target = out/"r2/best_fault_area.ckpt"
    digest = sha(live/"experiment.json")
    candidates = [target] if target.exists() else [
        out/"captured.ckpt", folder/f"saved_for_epoch{epoch}.ckpt",
        folder/"best_fault_area.ckpt", folder/"last.ckpt"]
    available = []
    for path in candidates:
        if not path.is_file():
            continue
        data = torch.load(path, map_location="cpu", weights_only=True)
        if path.name == "last.ckpt":
            history = data["history"]
            available.append(f"latest={history[-1]['epoch']}")
            saved = data["best"]
            if saved["epoch"] != epoch and history[-1]["epoch"] == epoch:
                saved = dict(epoch=epoch, model=data["ema_model"], identity=data["identity"],
                             weights="ema", score=history[-1]["val"]["fixed"]["fault_area_iou"])
        else:
            saved = data
        available.append(f"{path.name} EMA={saved['epoch']}")
        if saved["epoch"] != epoch:
            continue
        if (saved["weights"] != "ema" or not saved["model"] or
                saved["identity"]["training"]["future_supervision"] != digest):
            raise ValueError(f"Wrong EMA or dense experiment in {path}")
        if path != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            torch.save(saved, tmp)
            tmp.replace(target)
        print(f"Verified EMA epoch {epoch} | recorded inner fault IoU @0.5 {saved['score']:.3%}")
        print("Snapshot", target)
        return target
    raise FileNotFoundError(f"EMA epoch {epoch} unavailable in {folder}. Found {', '.join(available)}. "
                            "Training history has metrics only. No different epoch was substituted.")


def calibrate(source, out, digest, epoch):
    import torch
    from . import dense

    torch.manual_seed(SEED)
    folder = out/"r2"
    checkpoint = folder/"best_fault_area.ckpt"
    cache = source/"prepared"
    device = torch.device("cuda")
    net, decoder, fast, alpha, opt, _, _ = dense.load_net(
        checkpoint, dense.settings(source), {"epoch": epoch}, digest, cache, device,
        radius=1.6, digest_key="future_supervision")
    val = dense.train.loader(SimpleNamespace(cache=cache, workers=1, val_batch=1), "val")
    with torch.no_grad():
        scores = dense.train.evaluate(val, net, decoder, fast, alpha, opt, device,
                                      sweep=True, out=folder)
    scores["total_loss"] = opt.mse_weight*scores["x0_mse"] + opt.bce_weight*scores["wbce"]
    threshold = round(1000*scores["best_grid"]["threshold"])/1000
    print(f"Inner validation | {len(val.dataset)} frames | @0.5 {scores['fixed']['fault_area_iou']:.3%}"
          f" | @{threshold:.3f} {scores['best_grid']['fault_area_iou']:.3%}")
    write(folder/"results.json", dict(epoch=epoch, checkpoint=str(checkpoint),
          xgb_cutoff=read(cache/"ready.json")["cutoff"]/dense.train.SCALE,
          threshold=threshold, inner_tuning=scores))


def reconstruct(root, out, n, h, epoch):
    import torch
    from . import dense

    vod = Path(os.environ["VOD"])
    source = Path(os.environ["L4_SOURCE"])/f"radar{n}"
    torch.set_num_threads(1)
    _, _, digest = dense.setup(vod, source, out, root, n, h)
    if digest != sha(dd.run_path(root, n, h)/"experiment.json"):
        raise ValueError("Snapshot code or settings differ from the dense training run")
    checkpoint = out/"r2/best_fault_area.ckpt"
    fixed(out/"snapshot.json", dict(epoch=epoch, checkpoint=sha(checkpoint), experiment=digest))
    if not (out/"r2/results.json").exists():
        calibrate(source, out, digest, epoch)
        torch.cuda.empty_cache()
    elif read(out/"r2/results.json")["epoch"] != epoch:
        raise ValueError("Mismatched snapshot threshold")
    dense.evaluate(vod, source, out, root, n, h)
    for r in read(out/"official.json"):
        if r["region"] == "fault":
            print(f"Official {r['views']} | {r['policy']} | scene IoU {r['scene_iou']:.3%}"
                  f" | fault IoU {r['fault_area_iou']:.3%} | {dense.point_metrics.line(r)}")


def table(snapshot, n, h):
    folder = dd.run_path(snapshot/"detection", n, h)
    rows = []
    for name in dd.NAMES:
        if not (folder/f"{name}-4-repaired_fixed.json").exists():
            continue
        for use_fixed in (True, False):
            row = dd.comparison(folder, n, h, name, use_fixed=use_fixed)
            row["policy"] = "fixed" if use_fixed else "calibrated"
            rows.append(row)
    if not rows:
        raise ValueError("No complete detector comparisons")
    path = folder/"comparison.csv"
    with path.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)
    print("\nOfficial VoD | 1,296 frames | KITTI 3D mAP_R40 Moderate (%)")
    print("Detector       R2 cutoff           Clean   Faulty   Reconstructed   Gain (pp)")
    for r in rows:
        print(f"{r['detector']:13} {r['policy']:10} {r['threshold']:.3f}  "
              f"{r['clean_mAP']:7.2f}  {r['faulty_mAP']:7.2f}  "
              f"{r['reconstructed_mAP']:14.2f}  {r['gain_mAP_pp']:+9.2f}")
    print("Detector results", path)


def main():
    phase = sys.argv[1]
    n, h, epoch = map(int, sys.argv[2:5])
    if (n, h) not in dd.RUNS or epoch < 1:
        raise ValueError("Expected radar 5/20, future 5/10 and a positive epoch")
    root = Path(os.environ["DENSE"])
    snapshot = root/"snapshots"/f"epoch{epoch}"
    out = dd.run_path(snapshot, n, h)
    if phase == "pin":
        pin(dd.run_path(root, n, h), out, epoch)
        return
    if phase != "reconstruct" and phase not in dd.NAMES:
        raise ValueError(phase)
    import torch
    wait = False
    while True:
        busy = dd.training(root)
        minimum = 12288 if busy else 8192
        if dd.free_mib() >= minimum:
            break
        if not wait:
            print("Waiting for GPU headroom on the selected GPU", flush=True)
            wait = True
        time.sleep(20)
    if phase == "reconstruct":
        if busy:
            torch.cuda.set_per_process_memory_fraction(.22, 0)
        reconstruct(root, out, n, h, epoch)
    else:
        dd.worker(snapshot, n, h, phase, busy, include_fixed=True)
        table(snapshot, n, h)


if __name__ == "__main__":
    main()
