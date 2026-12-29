"""Evaluate the frozen AURA Context R2 checkpoint with and without AEVA fog localization.

Run bash scripts/run_aura_r2_fog.sh from the fog branch on SSD2. The launcher
loads R2 source from a pinned, separate tree. No optimizer or threshold search
runs. A repeated command reuses complete paired view counts. Use --limit 2
for a small separate smoke test, or --split val to evaluate validation data.

R2 takes the entire radar-supported scan for a fog fault. The two XGBoost
policies restrict the sparse inputs to flagged tiles intersected with that
same radar support. Measured points and simulated fog echoes remain in all
three reconstructions. The checkpoint was trained on synthetic sector losses.
This tests transfer to synthetic fog without training on it.
"""

import argparse
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch
from tqdm import tqdm

from HDD_Model import build_cache as raw
from HDD_Model.fast_spconv import FastInputs
from HDD_Model.gradient_probe import checkpoint_settings
from HDD_Model.train import build_spconv, sha256
from HDD_Model.view_context_samples import check_report
from scripts import train_stage2_minkowski_completion as core

from .localization import Fusion, Radar, keys, observe
from .localization_data import schedule
from .r2_metrics import ARMS, GRID, finish, mask, require, score
from vod_fog.cache import _atomic, _json, _sha

R2_REV = "e07530fd24d7d844a7da7d1377b7fbe2bdd7be22"
R2_RUN = "aeva20_5_5_100_x0_Context_R2"
CUTS = ("healthy_1pct", "iou")
EMPTY = np.empty(0, np.int32)


def read(path):
    return json.loads(path.read_bytes())


class OriginalGate:
    """Recreate the original 20-sweep support from unfiltered radar and extrinsics."""
    def __init__(self, dataset, cfg):
        self.dataset, self.cfg = dataset, cfg
        self.scene = None
        require(cfg["sweeps"] == raw.SWEEPS == 20 and cfg["min_voxels"] == raw.MIN_VOXELS == 6
                and cfg["radius"] == raw.RADIUS == 1.6 and cfg["radar_coverage"] == raw.RADAR_COVERAGE
                and cfg["radars"] == list(map(list, raw.RADARS)), "Radar configuration mismatch")

    def load(self, index, scene_id):
        scene = self.dataset[index]
        require(scene.scene_id == scene_id, "AURA split or scene order mismatch")
        frames = [raw.FZIAURAFrame.from_sample(
            s, index=i, scene_id=scene_id, scene_name=scene.name, scene_path=scene.path,
            scene_index=scene.index, scene=scene, availability=scene.availability)
            for i, s in enumerate(scene.load_samples())]
        self.history = raw.RadarHistory(scene, frames)
        cal = frames[0].calibration()
        available = set(cal.sensor_ids("lidar"))
        height = [s for s in raw.LIDARS[:2] if s in available] or [
            s for s in self.cfg["lidars"] if s in available]
        self.shift = np.array([0, 0, np.mean([cal.base_from_sensor("lidar/"+s)[2,3] for s in height])])
        centers = raw.LOW + (np.indices(raw.SHAPE).reshape(3,-1).T[:, ::-1] + .5)*raw.VOXEL
        self.coverage = []
        for sensors, orientation in zip(raw.RADARS, raw.ORIENTATIONS):
            transforms = [np.linalg.inv(cal.base_from_sensor("radar/"+s)) for s in sensors]
            inside = raw.radar_coverage(centers*orientation+self.shift, transforms)
            self.coverage.append(inside.reshape(raw.SHAPE))
        self.scene = scene_id

    def __call__(self, scene, fid, cached):
        index, local = divmod(int(fid), 10000)
        time, side = divmod(local, 2)
        require(self.dataset.scene_ids[index] == scene, f"Unknown scene for {fid}")
        if self.scene != scene:
            self.load(index, scene)
        radar = self.history.at(time, raw.RADARS[side], self.shift, raw.ORIENTATIONS[side])
        require(radar is not None, f"Incomplete radar history for {fid}")
        check = raw.filter_and_crop(torch.from_numpy(radar), min_radar_voxels=6).numpy()
        require(np.array_equal(check, cached), f"20-sweep radar differs from R2 cache at {fid}")
        # A full-scan fog footprint has no azimuth boundary. Cache the support
        # predicate for this view, then intersect each localizer mask before SpConv.
        return raw.gate_coordinates(radar, {"kind":"full_scan"}, self.coverage[side])


def gate_keys(zyx):
    z,y,x = zyx.astype(np.int32, copy=False).T
    return (raw.SHAPE[1]*x+y)*raw.SHAPE[0]+z


def tile_scores(healthy, fusion, lidar, radar, side):
    x = healthy.features(side, observe(GRID, lidar, radar))
    p = fusion.scores(x)["5_xgboost"]
    require(p.shape == (256,) and np.all(np.isfinite(p)), "Invalid localization scores")
    return np.floor(p.astype(float)*10000).astype(int)


def selections(gate, scores, thresholds):
    tiles = GRID.tile(gate)
    result = {"R2": np.arange(len(gate))}
    for arm, policy in zip(ARMS[2:], CUTS):
        flags = scores >= round(thresholds[policy]*10000)
        result[arm] = np.flatnonzero(flags[tiles])
    return result


class Reconstructor:
    def __init__(self, work, device):
        directory = work/R2_RUN/"models/spconv"
        path = directory/"best_in_gate_iou.ckpt"
        if not path.is_file():
            path = work.parent/"Gianluca/Context_R2.ckpt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.cutoff = check_report("R2", saved, read(directory/"threshold_results.json"))
        args = checkpoint_settings(work, saved["identity"])
        decoder, cond, model, options, alpha, expected = build_spconv(args, device)
        require(expected == saved["identity"] and options.validation_steps == 4
                and options.prediction_type == "x0", "R2 weights or encoders do not match")
        model.load_state_dict(saved["model"], strict=True)
        self.decoder, self.model = decoder.eval(), model.eval()
        self.fast = FastInputs(cond.eval(), batched=True)
        self.opt, self.alpha, self.device = options, alpha, device
        self.info = dict(checkpoint=str(path), sha256=sha256(path), epoch=saved["epoch"],
                         seed=options.seed, threshold=self.cutoff, revision=R2_REV)
        print(f"Context R2 | EMA epoch {saved['epoch']} | frozen validation cutoff {self.cutoff:.4f}")

    def noise(self, fid, n):
        # Identical parent order and generator as the original full-scan evaluation.
        # The restricted runs gather by position in this tensor, not by subset rank.
        empty = torch.empty((n,0), device=self.device)
        return core._frame_noise(self.model, empty, empty, [fid], self.opt.seed, [n])

    def predict(self, fid, xyz, radar, sites, noise):
        rows = [dict(frame_id=fid, faulty_xyz=torch.from_numpy(xyz),
                     filtered_radar=torch.from_numpy(radar), fine_zyx=torch.from_numpy(sites))]
        fine, parents, _, _, faulty, present, cond, _, observed = core._prepare(
            rows, self.decoder, self.device, training_target=False, conditioner=self.fast)
        opt = self.opt
        # The upstream function creates its own noise. Supply the paired tensor only
        # during this synchronous call, leaving its four DDIM updates unchanged.
        def paired_noise(model, coords, like, ids, seed, counts):
            require(ids == [fid] and counts == [len(noise)] and coords is parents
                    and noise.shape == (len(parents),model.diffusion_channels), "Noise ordering changed")
            return noise
        with patch.object(core, "_frame_noise", paired_noise):
            x0 = core._sample(self.model, parents, faulty/opt.latent_scale, present, cond,
                              self.alpha, [fid], steps=opt.validation_steps, seed=opt.seed,
                              gradient_steps=0, prediction_type=opt.prediction_type, x0_clip=opt.x0_clip,
                              scene_maps=core._scene_maps(self.model, self.fast, rows, self.device),
                              site_counts=[len(sites)])
        decoded = core.decode_codes(self.decoder, parents,
                                    core.diffusion_to_lidar(self.model,x0)*opt.latent_scale)
        logits = (decoded.logits if decoded.coordinates is fine else
                  core.gather_logits(decoded.coordinates, decoded.logits, fine))
        require(logits.shape == (len(sites),) and torch.isfinite(logits).all().item(),
                f"Invalid occupancy output for {fid}")
        return (~observed).cpu().numpy(), (logits.sigmoid() >= self.cutoff).cpu().numpy()


def compare(fid, lidar, radar, sites, scores, thresholds, recon, noise):
    """No clean scene, true mask or simulator information is accepted here."""
    xyz = np.ascontiguousarray(lidar[:,:3])
    observed = np.unique(keys(xyz))
    occupied = mask(observed)
    gate = gate_keys(sites)
    results = {"fog_input":(EMPTY, EMPTY)}
    memo = {}
    for arm, idx in selections(gate, scores, thresholds).items():
        if not len(idx) or not len(xyz):
            results[arm] = (EMPTY, EMPTY)
            continue
        # Masks are nested scalar thresholds on one score map. Equal counts
        # imply equal gates, including the case of all tiles selected.
        if len(idx) not in memo:
            valid = ~occupied[gate[idx]]
            if valid.any():
                eps = noise if len(idx)==len(sites) else noise[torch.as_tensor(idx,device=noise.device)]
                allowed, predicted = recon.predict(fid, xyz, radar, sites[idx], eps)
                require(np.array_equal(allowed, valid), f"Voxelization differs for {fid}")
                memo[len(idx)] = (gate[idx][valid], gate[idx][valid & predicted])
            else:
                memo[len(idx)] = (EMPTY, EMPTY)
        results[arm] = memo[len(idx)]
    return observed, results


def evaluate_view(root, view, gate, models, thresholds, recon):
    split, fid, scene = view
    side = int(fid)%2
    with np.load(root/"inputs"/split/f"{fid}.npz",allow_pickle=False) as src:
        radar = src["radar"]
        pooled_xyz = src["xyz"]
        desc = Radar(GRID, radar)
        # Decode one condition at a time. Never pass the shared pool or indices to a predictor.
        conditions = []
        for level in range(5):
            idx = np.cumsum(src[f"L{level}_delta"],dtype=np.int32)
            require(not (idx<0).any() and not (idx>=len(pooled_xyz)).any(), "Invalid sensor rows")
            lidar = np.column_stack((pooled_xyz[idx],src[f"L{level}_signal"]))
            scores = tile_scores(*models, lidar, desc, side)
            conditions.append((lidar,scores))

    sites = gate(scene, fid, radar)
    noise = recon.noise(fid, len(sites))
    frozen = [compare(fid, lidar, radar, sites, scores, thresholds, recon, noise)
              for lidar, scores in conditions]
    # The first access to ground truth comes after ALL five predictions are frozen.
    records = []
    with np.load(root/"ground_truth"/split/f"{fid}.npz",allow_pickle=False) as truth:
        clean = truth["clean"]
        require(np.array_equal(clean,frozen[0][0]), f"Unmatched L0 occupancy at {fid}")
        for level, (observed, predictions) in enumerate(frozen):
            counts = score(observed, clean, truth[f"L{level}_missing"],
                           truth[f"L{level}_missing_non_ground"], predictions)
            records.append(dict(frame=fid, scene=scene, side=("front","rear")[side],level=level,
                                no_lidar=not len(observed), arms=counts))
    return records


def run(args):
    torch.set_num_threads(1)
    require(torch.cuda.is_available(), "Use the Stage II CUDA environment")
    split = args.split
    views, config = schedule(args.fog, False)
    cfg = read(args.fog/"config.json")
    meta = read(args.xgb/"report.json")
    require(cfg["manifest_sha256"] == sha256(args.work/"cache/manifest.json")
            and cfg["config"]["source_index"] == sha256(args.data/"dataset.json")
            and cfg["config"]["source_availability"] == sha256(args.data/"available_data.json"),
            "Original radar dataset, R2 or AEVA fog cache do not match")
    require(meta["cache_config"] == config and meta["mode"] == "scene-split"
            and meta["tile_metres"] == 2 and meta["fit_tiles_limit"] is None
            and meta["views"] == {s:len(v) for s,v in views.items()}, "XGBoost cache or split mismatch")
    thresholds = read(args.xgb/"thresholds.json")["5_xgboost"]
    for policy in CUTS:
        ref = [r["threshold"] for r in meta["metrics"] if r["method"]=="5_xgboost"
               and r["policy"]==policy and r["split"]=="val" and r["side"]==r["level"]=="all"]
        require(ref == [thresholds[policy]] and 0 <= ref[0] <= 1, "XGBoost cutoff mismatch")
        print(f"XGBoost {policy} | frozen validation cutoff {ref[0]:.4f}")
    models = Fusion.load(args.xgb)
    require(models[0].grid.metres == 2 and models[1].booster is not None, "Missing 2 m XGBoost model")
    models[1].booster.set_param({"nthread":1, "device":"cpu"})
    data = raw.FZIAURADataset(args.data,split=split,cache_scenes=False)
    gate = OriginalGate(data, cfg["config"])
    recon = Reconstructor(args.work, torch.device("cuda"))
    selected = views[split][:args.limit]
    identity = dict(version=1, split=split, views=len(selected), limit=args.limit,
                    scene_plan=_sha(_json(selected)), cache=config, r2=recon.info,
                    xgboost={n:sha256(args.xgb/n) for n in ("models.npz","xgboost.json","thresholds.json")},
                    tile_cutoffs={p:thresholds[p] for p in CUTS},
                    implementation=[sha256(Path(__file__)),sha256(Path(__file__).with_name("r2_metrics.py"))])
    out = args.work/"diagnostics"/("r2-fog-"+split+"-"+_sha(_json(identity))[:12])
    saved = out/"counts"
    saved.mkdir(parents=True,exist_ok=True)
    _atomic(out/"settings.json",_json(identity))
    print(f"{len(selected):,} {split} views × 5 levels | paired raw radar gate | {out}")
    records = []
    with torch.no_grad():
        for view in tqdm(selected,unit="view",desc="R2 fog comparison"):
            file = saved/f"{view[1]}.json"
            if file.exists():
                result = read(file)
                require(len(result)==5 and all(r["frame"]==view[1] and r["scene"]==view[2] and
                        r["level"]==i and set(r["arms"])==set(ARMS) for i,r in enumerate(result)),
                        f"Unexpected saved counts {file}")
            else:
                require(shutil.disk_usage(out).free > 256*2**20, "Low disk space. Free space and resume.")
                result = evaluate_view(args.fog,view,gate,models,thresholds,recon)
                _atomic(file,_json(result))
            records.extend(result)
    require(len(records)==5*len(selected), "Incomplete paired comparison")
    print(f"Empty LiDAR inputs kept unchanged: {sum(r['no_lidar'] for r in records)}")
    finish(out,identity,records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work","fog","data","xgb"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--split",choices=("test","val"),default="test")
    p.add_argument("--limit",type=int,help="A separate partial evaluation for smoke testing")
    args = p.parse_args()
    if args.limit is not None and args.limit<1:
        p.error("Expected a positive view count")
    run(args)
