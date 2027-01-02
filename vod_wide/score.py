"""One frozen detector and one raw baseline per detector across both histories."""
import csv
import os
from pathlib import Path
import shutil
import sys

from vod_a.release import EVAL, SEED, Scans, fixed, read, read_repairs, sha, write
from vod_a.scores import NAMES, report
from .stage import EXTENT


def clean(det, cfg, empty, name, old, shared, ids, workers, reuse=None):
    import torch
    previous = old/(name+"-clean.pth")
    current = shared/previous.name
    if reuse is not None:
        current = reuse/"detectors"/previous.name
    path = current if current.is_file() else previous
    batch = int(os.getenv("DETECTOR_BATCH", "8"))
    epochs = int(cfg.OPTIMIZATION.NUM_EPOCHS)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["identity"]
        if not (meta["detector"]==name and meta["training"]=="clean" and
                meta["split"]==sha(shared/"ids.json") and meta["epochs"]==epochs and
                0 < state["epoch"] <= epochs):
            raise ValueError(f"Unmatched clean detector {path}")
        if state["epoch"]==epochs:
            model = det.trainer.training_model(cfg,empty,"fp32")
            model.load_state_dict(state["model"],strict=True)
            print(f"Frozen {name} | clean epoch {epochs} | {path}")
            return model,path
        if reuse is not None:
            raise RuntimeError(f"Incomplete frozen detector {path}. L4 never trains detectors.")
        batch = meta["batch"]
        print(f"Continuing incomplete clean {name} from {state['epoch']}/{epochs} in {shared}")
        del state
        if path==previous:
            shutil.copyfile(previous,current.with_suffix(".part"))
            current.with_suffix(".part").replace(current)
    else:
        if reuse is not None:
            raise FileNotFoundError(f"No completed frozen {name} in {old} or {reuse}/detectors")
        print(f"No prior clean {name} found. Training once on clear VoD only.")
    training = det.annotations(empty,ids["train"],"train",shared,workers)
    train = det.VoD(cfg,empty.scans,name,training,True)
    return det.train_clean(cfg,train,shared,workers,batch),current


def score(name, old, shared, runs, reuse=None, *, levels=None, score_dirs=None,
          raw_only_levels=(), include_dense_fixed=False, frozen=None, config_name=None,
          fixed_only=False):
    from vod_a import detectors as det
    workers = int(os.getenv("DETECTOR_WORKERS","4"))
    ids = read(old/"ids.json")
    frames = ids["val"]
    files = read(old/"release.json")
    fixed(shared/"ids.json",ids)
    scans = Scans(os.environ["VOD"],files)
    if config_name and frozen is None:
        raise ValueError("An alternate detector configuration requires a frozen loader")
    config_name = config_name or name
    cfg = det.config(Path(os.environ["DETECTOR"])/"upstream",shared,scans,config_name)
    if tuple(cfg.DATA_CONFIG.POINT_CLOUD_RANGE) != EXTENT:
        raise ValueError("Detector has a different range: "+name)
    empty = det.VoD(cfg,scans,config_name,[])
    dataset_type = det.VoD
    if name=="L4DR":
        model,path = det.official(cfg,empty,scans),Path(files["VoD_KITTI.pth"])
    elif frozen is not None:
        model,path,dataset_type = frozen(det,cfg,empty)
    else:
        model,path = clean(det,cfg,empty,name,old,shared,ids,workers,reuse)
    model.eval().requires_grad_(False)
    infos = det.annotations(empty,frames,"val",shared,workers)
    gt = [v["annos"] for v in infos]
    dataset = dataset_type(cfg,scans,name,infos)
    identity = dict(detector=name,checkpoint=sha(path), frames=len(frames),
                    ids=sha(shared/"ids.json"), config=sha(shared/(config_name+".yaml")),
                    code=sha(Path(det.__file__)), scoring=sha(Path(det.__file__).with_name("scores.py")))
    for out in runs:
        if read(out/"ids.json")!=ids or read(out/"release.json")!=files:
            raise ValueError("Mismatched official validation split or release")
        policy = sha(out/"repairs/policy.json")
        for i,beta in enumerate(EVAL):
            if levels is not None and i not in levels:
                continue
            dataset.beta = beta
            arms = ("raw",) if i in raw_only_levels else ("raw","repaired")
            if fixed_only and i == 4 and i not in raw_only_levels:
                arms = ("raw", "repaired_fixed")
            elif include_dense_fixed and i == 4 and i not in raw_only_levels:
                arms += ("repaired_fixed",)
            for arm in arms:
                file = f"{name}-{i}-{arm}.json"
                target = (score_dirs[out] if score_dirs is not None else out/"scores")/file
                common = shared/"scores"/file if arm=="raw" else target
                key = dict(**identity, beta=beta,arm=arm,repairs=policy if arm!="raw" else None)
                if reuse is not None and arm=="raw" and not common.exists():
                    baseline = reuse/"detectors/scores"/file
                    if baseline.is_file():
                        cached = read(baseline)
                        if all(cached.get(k)==v for k,v in key.items()):
                            print("Reusing raw detector scores",baseline)
                            write(common,cached)
                if common.exists():
                    row = read(common)
                    if any(row[k]!=v for k,v in key.items()):
                        raise ValueError("Detector or prediction inputs changed: "+str(common))
                else:
                    field = "fixed" if arm == "repaired_fixed" else i
                    dataset.added = read_repairs(out,frames,field) if arm!="raw" else None
                    det.trainer.set_random_seed(SEED)
                    print(name, out.name, beta, arm, len(frames))
                    pred,stats = det.trainer.predict(model,dataset,workers,1)
                    scores = det.ap(gt,pred)
                    print("KITTI 3D AP_R40 Moderate",scores["R40_moderate"])
                    row = dict(**key,AP_3d=scores,resources=stats)
                    write(common,row)
                if arm=="raw":
                    write(target,row)


def compare(parent, runs, reuse=None):
    table = []
    for out in runs:
        report(out)
        with (out/"comparison.csv").open(newline="") as src:
            for row in csv.DictReader(src):
                if reuse is not None:
                    # Only compare to an earlier run scored by the identical detector.
                    name = f"{row['detector']}-{row['level']}-repaired.json"
                    before = reuse/out.name/"scores"/name
                    row.update(mild_repaired_mAP="", L4_minus_mild_pp="")
                    if before.exists():
                        old, new = read(before), read(out/"scores"/name)
                        keys = ("ids","beta","checkpoint","config","frames","code","scoring")
                        if all(old[k]==new[k] for k in keys):
                            prior = old["AP_3d"]["R40_moderate"]["mAP"]
                            row.update(mild_repaired_mAP=prior,
                                       L4_minus_mild_pp=float(row["repaired_mAP"])-prior)
                table.append(dict(reconstruction=out.name,**row))
    with (parent/"comparison.csv").open("w",newline="") as dest:
        writer = csv.DictWriter(dest,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("Combined detector comparison",parent/"comparison.csv")


if __name__=="__main__":
    parent = Path(os.environ["WIDE"])
    reuse = Path(os.environ["MILD_RUN"]) if os.environ.get("MILD_RUN") else None
    runs = [parent/k for k in sys.argv[2:]]
    if sys.argv[1]=="report":
        compare(parent,runs,reuse)
    elif sys.argv[1] in NAMES:
        score(sys.argv[1],Path(os.environ["OLD"]),parent/"detectors",runs,reuse)
    else:
        raise SystemExit("Expected detector name or report")
