"""Deploy frozen VoD XGBoost and EMA R2. No access to clean reference scans for fog."""
import os
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from HDD_Model.train import build_spconv
from aura_fog.localization import Fusion, centers
from aura_fog.r2_compare import gate_keys
from aura_fog.r2_metrics import require
from aura_fog.radius_eval import safe_inference
from aura_fog.radius_model import FaultInputs, ProbabilityR2
from aura_fog.run_radius import parameters
from .inputs import geometry, support, measurement, predict, select_sites, save_npz
from .release import SEED, EVAL, read_repairs, Scans, sha, fixed, read, write


def additions(row, observed, probabilities, allowed, cutoff):
    voxels = gate_keys(row["fine_zyx"].numpy())
    require(np.array_equal(allowed, ~np.isin(voxels, observed)), "Measured-site mask mismatch")
    selected_mask = allowed & (probabilities >= np.float32(cutoff))
    selected = voxels[selected_mask]
    require(len(np.unique(selected))==len(selected), "Duplicate additions")
    if "predicted_offsets" in row:
        from vod_wide.loss_trials import place
        return place(selected, row["predicted_offsets"][selected_mask])
    return centers(selected).astype("f4")


def main(work, vod, out, *, settings=None):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    scans = Scans(vod,read(out/"release.json"))
    frames = read(out/"ids.json")["val"]
    root = out/"repairs"
    cache = out/"prepared"
    localizer = Fusion.load(cache)
    localizer[1].booster.set_param({"nthread":1})
    prepared = read(cache/"ready.json")
    cutoff = prepared["cutoff"]
    sweeps = prepared["plan"]["radar_frames"]
    summary = read(out/"r2/results.json")
    path = out/"r2/best_fault_area.ckpt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved["epoch"]==summary["epoch"] and saved["identity"]["training"]["gate_plan"]
            ==sha(cache/"ready.json"), "R2/localizer checkpoint mismatch")
    decoder,cond,base,opt,alpha,identity = build_spconv(settings or parameters(work),device)
    for k in ("lidar_checkpoint_sha256","faulty_lidar_checkpoint_sha256","radar_checkpoint_sha256"):
        require(identity[k]==saved["identity"][k],"Different encoder "+k)
    require(identity["training"]["scene_sha256"]==saved["identity"]["training"]["scene_sha256"],
            "Different frozen scene encoder")
    net = ProbabilityR2(base)
    net.load_state_dict(saved["model"],strict=True)
    net.eval()
    fast = FaultInputs(cond.eval(),batched=True)
    fixed(root/"policy.json",dict(r2=sha(path), xgb=sha(cache/"xgboost.json"),
          ready=sha(cache/"ready.json"), cutoff=cutoff, threshold=summary["threshold"],
          code=sha(Path(__file__)), frames=sha(out/"ids.json")))
    print(f"Frozen R2 EMA epoch {saved['epoch']} | occupancy {summary['threshold']} | includes clear control")
    for start in range(0,len(frames),48):
        part = root/f"{start:05d}.npz"
        if part.exists():
            continue
        chunk = frames[start:start+48]
        data = {}
        for fid in tqdm(chunk,desc=f"Repair {start+1}-{start+len(chunk)}/{len(frames)}"):
            t = geometry(scans,fid)
            inv = np.linalg.inv(t)
            radar,sites = support(scans,fid,t,sweeps)
            observed, features = zip(*(measurement(scans.scan(fid,b),inv,radar,sweeps) for b in EVAL))
            scores = predict(*localizer,features)
            require(np.isfinite(scores).all(), "Nonfinite fault probability")
            for level in range(len(EVAL)):
                obs = observed[level]
                row = select_sites(obs,sites,scores[level],cutoff)
                row.update(frame_id=str(2*int(fid)),filtered_radar=torch.from_numpy(radar))
                # Deliberately use the same noise seed per frame across severities.
                pred,_ = safe_inference([row],net,decoder,fast,alpha,opt,device,False)
                data[f"{fid}_{level}"] = additions(row,obs,*pred[0],summary["threshold"])
        save_npz(part,**data)
    report = {}
    for level in range(len(EVAL)):
        cloud = read_repairs(out,frames,level)
        counts = [len(v) for v in cloud.values()]
        report[EVAL[level]] = dict(frames=len(counts),unchanged=counts.count(0),added=sum(counts))
    write(root/"summary.json",report)
    print(report)
    return report


if __name__=="__main__":
    main(*(Path(os.environ[k]) for k in ("FROZEN","VOD","OUT")))
