"""Clean-only PointPillars and SAFDNet in the existing detector environment."""
import os
from pathlib import Path
import sys
import tempfile
import time

import torch
from tqdm import tqdm
import yaml

from vod_a.release import SEED, Scans, fixed, read, sha, splits, write
from vod_a.scores import ap
from . import clean_detectors as clean, safd_adapter
from .stage import EXTENT

PP = "PP_lidar"
SAFD = "SAFDNet"
SVE = "SVEFusion"
REL = "REL_independent"
BATCHES = {PP: ("PP_BATCH", "8"), SAFD: ("SAFD_BATCH", "4"),
           SVE: ("SVE_BATCH", "8"), REL: ("REL_BATCH", "4")}


def configure(det, upstream, out, scans, name, adapter, batch):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        # REL shares only the local fusion loader and anchor specification.
        source = {REL: "L4DR", SVE: SVE}.get(name, PP)
        det.config(upstream, Path(tmp), scans, source)
        text = (Path(tmp)/(source+".yaml")).read_text()
    if name == SAFD:
        data = yaml.safe_load(text)["DATA_CONFIG"]
        spec = safd_adapter.settings(adapter, data, 50, batch)
        text = yaml.safe_dump(spec, sort_keys=False)
    path = out/(name+".yaml")
    if path.exists() and path.read_text() != text:
        raise ValueError(f"Different clean configuration at {path}. Use a separate OUT.")
    path.write_text(text)
    cfg = cfg_from_yaml_file(str(path), EasyDict())
    expected = "Fusion" if name in (SVE, REL) else "LiDAR"
    if (cfg.DATA_CONFIG.SENSOR != expected or tuple(cfg.DATA_CONFIG.POINT_CLOUD_RANGE) != EXTENT
            or "gt_sampling" not in cfg.DATA_CONFIG.DATA_AUGMENTOR.DISABLE_AUG_LIST):
        raise ValueError("Wrong detector input or augmentation settings")
    if name == SAFD and (cfg.MODEL.BACKBONE_3D.NAME != "SparseHEDNet" or not cfg.MODEL.BACKBONE_3D.AFD):
        raise ValueError("SAFDNet adaptive feature diffusion must be active")
    if name == REL and any(a["feature_map_stride"] != 2 for a in cfg.MODEL.DENSE_HEAD.ANCHOR_GENERATOR_CONFIG):
        raise ValueError("Independent REL requires stride-two anchors")
    return cfg


def select_previous(candidates, identity, detector, ids):
    matches = []
    for path in candidates:
        if not path.is_file():
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
            clean.check_state(path, state, PP, ids, identity["split"], detector,
                              identity["epochs"], allow_earlier=True)
            meta = state["identity"]
            if any(meta.get(k) != identity[k] for k in ("config", "seed", "version")):
                raise ValueError("Training settings or trainer revision differ")
            if state["epoch"] < identity["epochs"] and (not state.get("optimizer")
                                                        or meta["batch"] != identity["batch"]):
                raise ValueError("Cannot resume this optimizer/batch combination")
            matches.append((state["epoch"], path))
            del state
        except Exception as exc:
            print("Skipped existing checkpoint", path, str(exc)[:240])
    return max(matches, default=(0, None))[1]


def inventory(root, out, detector, ids):
    fixed(out/"ids.json", ids)
    sve = Path(os.environ["SVE_CKPT"])
    candidates = [sve, root/"experiment_A_l4dr_range_v1/detectors/SVEFusion-clean.pth",
                  root/"experiment_A_r2_5f/SVEFusion-clean.pth"]
    spec = clean.find_sve(candidates, ids, sha(out/"ids.json"), detector, 80)
    r5 = root/"experiment_A_l4dr_L4_only_v1/radar5"
    r2, policy = r5/"r2/best_fault_area.ckpt", r5/"repairs/policy.json"
    files = {str(f): f.is_file() and f.stat().st_size > 0 for f in (sve, r2, policy)}
    for f, ok in files.items():
        print("Found" if ok else "Unavailable", f)
    print("Compatible clean SVEFusion:", spec or "none. The public release stays separate.")
    write(out/"inventory.json", dict(files=files, selected_sve=spec, split=sha(out/"ids.json")))


def clean_data(dataset):
    if dataset.beta != "clear" or dataset.added is not None or not dataset.training:
        raise ValueError("Training requires unmodified clean LiDAR")


def save(path, state):
    from common import atomic
    atomic(path, lambda stream: torch.save(state, stream))


def dataset_for(det, name, cfg, scans, infos, training=False):
    if name == REL:
        from .clean_rel import CleanREL
        return CleanREL(cfg, scans, infos, "rel", train=training, beta="clear")
    return det.VoD(cfg, scans, SVE if name == SVE else PP, infos, training)


def validate(det, cfg, model, scans, infos, workers, batch, name):
    val = dataset_for(det, name, cfg, scans, infos)
    if val.training or val.beta != "clear" or val.added is not None:
        raise ValueError("Expected clean validation scans")
    det.trainer.set_random_seed(SEED)
    preds, stats = det.trainer.predict(model, val, workers, 1 if name in (SVE, REL) else batch)
    return dict(AP_3d=ap([r["annos"] for r in infos], preds), resources=stats)


def smoke(det, cfg, model, dataset, scans, infos, batch, name):
    # Use training IDs only. Backpropagate without applying an optimizer step.
    loader = det.trainer.loader(dataset, batch, 0, shuffle=True, seed=SEED)
    model.train()
    loss, _, _ = det.trainer.model_fn_decorator()(model, next(iter(loader)))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite initial loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    if not norm.item() > 0:
        raise RuntimeError("Zero gradient")
    model.zero_grad(set_to_none=True)
    probe = dataset_for(det, name, cfg, scans, infos[:2])
    preds, _ = det.trainer.predict(model, probe, 0, 1)
    if len(preds) != 2:
        raise ValueError("Incomplete inference probe")
    return dict(loss=loss.item(), gradient_norm=norm.item(), inference_frames=len(preds))


def run(action, name, root, work, detector, ids, vod):
    if name == SVE:
        existing = read(work/"inventory.json")["selected_sve"]
        if existing:
            print("Keeping verified clean SVEFusion, skipping new run", existing)
            return
    from vod_a import detectors as det
    workers = int(os.getenv("DETECTOR_WORKERS", "4"))
    batch = int(os.getenv(*BATCHES[name]))
    every = int(os.getenv("VALIDATE_EVERY", "5"))
    if not 0 <= workers <= 24 or min(batch, every) < 1:
        raise ValueError("Use 0–24 workers and positive batch and validation intervals")
    out = work/name
    fixed(out/"ids.json", ids)
    adapter = work/"safd_runtime"
    backend = {PP: "pillar", SVE: "SVEFusion", REL: "independent"}.get(name)
    if name == SAFD:
        from pcdet import __file__ as loaded
        if Path(loaded).resolve().parent != adapter.resolve()/"pcdet":
            raise RuntimeError(f"SAFDNet adapter not active, loaded {loaded}")
        backend = safd_adapter.scatter_backend()
    scans = Scans(vod, {})
    cfg = configure(det, detector/"upstream", out, scans, name, adapter, batch)
    epochs = int(cfg.OPTIMIZATION.NUM_EPOCHS)
    base_yaml = "Vod_fusion.yaml" if name in (SVE, REL) else "LiDAR_VoD.yaml"
    identity = dict(training="clean", detector=name, split=sha(out/"ids.json"),
                    config=sha(out/(name+".yaml")), epochs=epochs, batch=batch, seed=SEED,
                    version=sha(Path(det.__file__)), backend=backend, validate_every=every,
                    driver=sha(Path(__file__)), base=sha(detector/"upstream/tools/cfgs/dataset_configs"/base_yaml))
    if name == REL:
        from . import clean_rel
        from vod_rel import model as rel_model, train as rel_train
        identity["rel"] = [sha(Path(m.__file__)) for m in (clean_rel, rel_model, rel_train)]
    if name == SAFD:
        identity.update(upstream=safd_adapter.REV, adapter=sha(Path(safd_adapter.__file__)))
    latest = out/"latest.pth"
    previous = None
    if name == PP and not latest.exists():
        previous = select_previous([root/p/"detectors/PP_lidar-clean.pth" for p in
                    ("clean_detectors_v1", "experiment_A_l4dr_range_v1", "experiment_A_r2_5f")],
                    identity, detector, ids)
    print(name, "existing weights", latest if latest.exists() else previous, "backend", backend)
    print("GPU", torch.cuda.get_device_name(0), "batch", batch, "workers", workers)
    det.trainer.set_random_seed(SEED)
    empty = dataset_for(det, name, cfg, scans, [])
    infos = det.annotations(empty, ids["train"], "train", out, workers)
    train = dataset_for(det, name, cfg, scans, infos, True)
    clean_data(train)
    model = rel_train.REL(cfg, train).cuda() if name == REL else det.trainer.training_model(cfg, train, "fp32")
    state = None
    if latest.exists() or previous:
        state = torch.load(latest if latest.exists() else previous, map_location="cpu", weights_only=True)
        if latest.exists() and state["identity"] != identity:
            raise ValueError(f"Resume identity mismatch at {latest}")
        model.load_state_dict(state["model"], strict=True)
    if action == "smoke":
        result = smoke(det, cfg, model, train, scans, infos, batch, name)
        write(out/"smoke.json", dict(identity=identity, **result))
        print(name, "smoke passed", result)
        return
    loader = det.trainer.loader(train, batch, workers, shuffle=True, seed=SEED)
    if name == REL:
        opt, sched = clean_rel.optimizer(model, epochs, len(loader))
    else:
        opt = det.trainer.build_optimizer(model, cfg.OPTIMIZATION)
        sched, _ = det.trainer.build_scheduler(opt, len(loader), epochs, -1, cfg.OPTIMIZATION)
    completed, best, history = 0, -1., []
    if state is not None:
        completed = int(state["epoch"])
        if completed < epochs:
            opt.load_state_dict(state["optimizer"])
            if name == REL:
                sched.load_state_dict(state["scheduler"])
        if latest.exists():
            best, history = state["best"], state["history"]
            write(out/"metrics.json", history)
            if completed == epochs:
                print(name, "already complete", latest)
                return
        else:
            original_batch = state["identity"]["batch"]
            history = [dict(epoch=completed, resumed_from=str(previous),
                            original_batch=original_batch)] if completed < epochs else []
        print("Resuming or reusing", name, "epoch", completed)
        del state
    val = det.annotations(empty, ids["val"], "val", out, workers)
    for epoch in range(min(completed+1, epochs), epochs+1):
        row = dict(epoch=epoch, detector=name)
        if epoch > completed:
            clean_data(train)
            model.train()
            det.trainer.set_random_seed(SEED+epoch)
            loader.generator.manual_seed(SEED+epoch)
            if name == REL:
                train.epoch_seed = SEED+epoch
            start, total = time.perf_counter(), 0.
            bar = tqdm(loader, desc=f"{name} clean {epoch}/{epochs}", unit="batch", mininterval=5)
            for i, sample in enumerate(bar):
                if name == REL:
                    total += clean_rel.step(model, opt, sched, sample)
                else:
                    total += det.epoch_step(model, opt, cfg, sample, (epoch-1)*len(loader)+i, sched, epoch)
                bar.set_postfix(loss=f"{total/(i+1):.4f}", refresh=False)
            seconds = max(time.perf_counter()-start, 1e-9)
            row.update(loss=total/len(loader), seconds=seconds, frames_per_second=len(train)/seconds)
        elif previous:
            row["reused_from"] = str(previous)
            row["original_batch"] = original_batch
        if epoch % every == 0 or epoch == epochs:
            row.update(validate(det, cfg, model, scans, val, workers, batch, name))
            score = row["AP_3d"]["R40_moderate"]["mAP"]
            if score > best:
                best = score
                save(out/"best_map.pth", dict(identity=identity, model=model.state_dict(), epoch=epoch, best=best))
        history.append(row)
        save(latest, dict(identity=identity, epoch=epoch, model=model.state_dict(),
                          scheduler=sched.state_dict() if name == REL else None,
                          optimizer=opt.state_dict(), history=history, best=best))
        write(out/"metrics.json", history)
        print(name, "epoch", epoch, "train loss", row.get("loss"), "frames/s",
              row.get("frames_per_second"), "clean mAP", row.get("AP_3d", {}).get("R40_moderate"),
              "best", best, flush=True)


if __name__ == "__main__":
    action, name = sys.argv[1:3]
    root, work, detector, vod = (Path(os.environ[k]) for k in ("ROOT", "OUT", "DETECTOR", "VOD"))
    ids = splits(vod)
    if action == "inventory":
        inventory(root, work, detector, ids)
    elif action in ("smoke", "train") and name in BATCHES:
        run(action, name, root, work, detector, ids, vod)
    else:
        raise SystemExit("Expected inventory, smoke or train")
