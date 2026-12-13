"""Compare five frozen-decoder Stage-II checkpoints on identical test frames.

Each model receives only faulty LiDAR and radar during its full-noise rollout.
Clean LiDAR is used afterward for display and occupancy scores. Every voxel is
kept in the self-contained HTML and the exported PLY/NPZ files.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import html
import json
from pathlib import Path
import random

import numpy as np
import torch

from models.lidar_minkowski_ae import SparseVoxelAutoencoder, _keys
from models.radar_lidar_stage2.benchmark_backbones import build_backbone
from models.radar_lidar_stage2.clean_selected_metrics import (
    full_frame_voxels, voxel_centers)
from models.radar_lidar_stage2.eligible_occupancy_metrics import (
    occupancy_counts, summarize_counts)
from models.radar_lidar_stage2.minkowski_completion import decode_codes, gather_logits
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from models.radar_lidar_stage2.stage2_io import sha256
from scripts.train_stage2_minkowski_completion import (
    REVISION, _dataset, _prepare, _sample, _to_bzyx)
from scripts.visualize_stage2_lpcr import _write_ply


ARCHITECTURES = (
    "minkowski_unet", "spconv_unet", "trellis_transformer",
    "voxel_mamba", "tfdm_mamba")
FAULTS = ("partial_loss_30", "partial_loss_40", "partial_loss_50")
COLORS = ("#55dfab", "#ffb35e", "#e987c7", "#bb9dff", "#f3db6b")


def select_frames(frame_ids: list[str], faults: dict[str, str],
                  count: int, seed: int) -> list[str]:
    """Seeded, round-robin partial-loss sample; no model score is consulted."""
    if count < 1 or len(frame_ids) != len(set(frame_ids)):
        raise ValueError("Need a positive count and unique frame IDs")
    groups = {fault: [frame_id for frame_id in frame_ids
                      if faults.get(frame_id) == fault] for fault in FAULTS}
    if any(not members for members in groups.values()):
        raise ValueError("All three partial-loss faults need frames")
    rng = random.Random(seed)
    for members in groups.values():
        rng.shuffle(members)
    selected = []
    for index in range(count):
        group = groups[FAULTS[index % len(FAULTS)]]
        position = index // len(FAULTS)
        if position >= len(group):
            raise ValueError("Requested more frames than the fault split contains")
        selected.append(group[position])
    return selected


def _score(predicted: torch.Tensor, target: torch.Tensor) -> dict:
    return summarize_counts(occupancy_counts(predicted, target,
                                              tolerance_m=0.2))


def _center_list(cells: torch.Tensor) -> list[list[float]]:
    return np.round(voxel_centers(cells), 3).tolist()


def _viewer(path: Path, record: dict) -> None:
    layers = [
        {"name": "Clean target", "color": "#e9f2f7",
         "points": _center_list(record["clean"])},
        {"name": "Faulty LiDAR", "color": "#64b9f4",
         "points": _center_list(record["faulty"])}]
    for color, name in zip(COLORS, ARCHITECTURES):
        layers.append({"name": name, "color": color,
                       "points": _center_list(record["models"][name]["added"])})
    payload = json.dumps({
        "frame": record["frame_id"], "fault": record["fault"],
        "baseline": record["baseline"], "layers": layers,
        "models": {name: {"epoch": record["models"][name]["epoch"],
                          "threshold": record["models"][name]["threshold"],
                          "full": record["models"][name]["full"],
                          "missing": record["models"][name]["missing"]}
                   for name in ARCHITECTURES}},
        separators=(",", ":")).replace("<", "\\u003c")
    markup = r'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Five Stage II reconstructions</title>
<style>body{margin:0;padding:16px;background:#101820;color:#edf4fa;font:14px system-ui}
a{color:#9dcafb}h1{font-size:21px}p{color:#c8d6e1}button{background:#263c4b;color:#edf4fa;border:1px solid #6c8493;border-radius:4px;padding:5px 9px;cursor:pointer}
.controls,.layers{display:flex;gap:8px 14px;flex-wrap:wrap;align-items:center;margin:10px 0}
label{white-space:nowrap}table{border-collapse:collapse;margin:12px 0}td,th{border:1px solid #557080;padding:5px 9px;text-align:right}th:first-child,td:first-child{text-align:left}
canvas{width:100%;height:68vh;min-height:430px;background:#08131d;touch-action:none;cursor:grab;border:1px solid #3b5164}</style>
<a href="index.html">← Five frames</a><h1 id="title"></h1>
<p>Blue: observed faulty LiDAR. Each model color: its newly occupied voxels. Select one model or overlay several. Clean target can be toggled for reference.</p>
<div id="presets" class="controls"></div><div id="layers" class="layers"></div>
<canvas id="view"></canvas><p>Drag to rotate · Shift-drag to pan · Wheel to zoom. Every voxel center is shown; no point cap. The decoder's point-offset output is not used in these occupancy comparisons.</p>
<table id="metrics"><thead><tr><th>Model</th><th>Epoch</th><th>Threshold</th><th>Full exact IoU</th><th>Full IoU@0.2 m</th><th>Missing-cell exact IoU</th><th>New cells</th></tr></thead><tbody></tbody></table>
<p id="downloads"></p><script id="data" type="application/json">__DATA__</script>
<script>(()=>{const d=JSON.parse(document.getElementById('data').textContent);
document.getElementById('title').textContent=`Test frame ${d.frame} · ${d.fault}`;
const names=Object.keys(d.models),table=document.querySelector('#metrics tbody');
function pct(x){return (100*x).toFixed(2)+'%';}
const baseline=document.createElement('tr');baseline.innerHTML=`<td>Faulty baseline</td><td>—</td><td>—</td><td>${pct(d.baseline.eligible_iou)}</td><td>${pct(d.baseline.eligible_iou_0p2m)}</td><td>—</td><td>0</td>`;table.append(baseline);
for(const name of names){const m=d.models[name],tr=document.createElement('tr');tr.innerHTML=`<td>${name}</td><td>${m.epoch}</td><td>${m.threshold.toFixed(3)}</td><td>${pct(m.full.eligible_iou)}</td><td>${pct(m.full.eligible_iou_0p2m)}</td><td>${pct(m.missing.eligible_iou)}</td><td>${m.missing.predicted.toLocaleString()}</td>`;table.append(tr);}
const panel=document.getElementById('layers'),checks=[];
for(let i=0;i<d.layers.length;i++){const layer=d.layers[i],label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.checked=i===1||i===2;checks.push(check);label.append(check,document.createTextNode(` ${layer.name} (${layer.points.length.toLocaleString()})`));label.style.color=layer.color;panel.append(label);check.onchange=draw;}
function preset(indices){checks.forEach((check,i)=>check.checked=indices.includes(i));draw();}
const presets=document.getElementById('presets');for(let i=0;i<names.length;i++){const button=document.createElement('button');button.textContent=names[i];button.onclick=()=>preset([1,i+2]);presets.append(button);}
for(const [name,indices] of [['Clean',[0]],['Faulty',[1]],['Overlay all',[1,2,3,4,5,6]],['Reset view',null]]){const button=document.createElement('button');button.textContent=name;button.onclick=()=>{if(indices){preset(indices);}else{Object.assign(view,{yaw:-.65,pitch:.35,zoom:1,panX:0,panY:0});draw();}};presets.append(button);}
const canvas=document.getElementById('view'),view={yaw:-.65,pitch:.35,zoom:1,panX:0,panY:0};
function project(p,w,h,s){const x=p[0]-16,y=p[1],z=p[2],cy=Math.cos(view.yaw),sy=Math.sin(view.yaw),cp=Math.cos(view.pitch),sp=Math.sin(view.pitch),u=cy*x-sy*y,q=sy*x+cy*y;return [w/2+view.panX+u*s,h/2+view.panY-(cp*z-sp*q)*s];}
let pending=false;function draw(){if(pending)return;pending=true;requestAnimationFrame(()=>{pending=false;const ratio=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);const ctx=canvas.getContext('2d');ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);const scale=.90*Math.min(w,h)*view.zoom/46;for(let i=0;i<d.layers.length;i++){if(!checks[i].checked)continue;ctx.fillStyle=d.layers[i].color;for(const p of d.layers[i].points){const [x,y]=project(p,w,h,scale);if(x>=0&&x<w&&y>=0&&y<h)ctx.fillRect(x-1,y-1,2,2);}}});}
let last=null;canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);last=[e.clientX,e.clientY];};canvas.onpointermove=e=>{if(!last)return;const dx=e.clientX-last[0],dy=e.clientY-last[1];if(e.shiftKey){view.panX+=dx;view.panY+=dy;}else{view.yaw+=dx*.008;view.pitch=Math.max(-1.55,Math.min(1.55,view.pitch+dy*.008));}draw();};for(const event of ['pointerup','pointercancel'])canvas.addEventListener(event,()=>last=null);
canvas.addEventListener('wheel',e=>{e.preventDefault();view.zoom=Math.max(.1,Math.min(80,view.zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});window.onresize=draw;
document.getElementById('downloads').innerHTML=`<a href="${d.frame}.npz">Full voxel arrays (NPZ)</a> · <a href="${d.frame}_clean.ply">Clean PLY</a> · <a href="${d.frame}_faulty.ply">Faulty PLY</a> · <a href="${d.frame}_minkowski_unet_completed.ply">Minkowski completed PLY</a> (other model PLY files use the same naming pattern).`;
draw();})();</script></html>'''
    path.write_text(markup.replace("__DATA__", payload), encoding="utf-8")


def _save_frame(root: Path, record: dict) -> dict:
    frame_id = record["frame_id"]
    arrays = {"clean_bzyx": record["clean"].numpy(),
              "faulty_bzyx": record["faulty"].numpy()}
    for label in ("clean", "faulty"):
        _write_ply(root / f"{frame_id}_{label}.ply",
                   voxel_centers(record[label]).astype(np.float32))
    summary = {"frame_id": frame_id, "fault": record["fault"],
               "baseline": record["baseline"], "models": {}}
    for name in ARCHITECTURES:
        item = record["models"][name]
        arrays[name + "_added_bzyx"] = item["added"].numpy()
        arrays[name + "_completed_bzyx"] = item["completed"].numpy()
        _write_ply(root / f"{frame_id}_{name}_completed.ply",
                   voxel_centers(item["completed"]).astype(np.float32))
        summary["models"][name] = {key: item[key] for key in
                                    ("epoch", "threshold", "full", "missing")}
    np.savez_compressed(root / f"{frame_id}.npz", **arrays)
    _viewer(root / f"{frame_id}.html", record)
    return summary


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vod_root", "data_cache_root", "support_cache_root",
                 "faulty_root", "fault_region_root", "radar_feature_root",
                 "radar_checkpoint", "lidar_checkpoint", "run_root",
                 "output_root"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path,
                            required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3103)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA and MinkowskiEngine are required")
    args.radar_encoder = "pointnet2"
    args.radar_cache_root = None
    dataset = _dataset(args, args.split, limit=None)
    frame_ids = [frame.frame_id for frame in dataset.dataset.frames]
    selected = select_frames(frame_ids, dataset.fault_kinds,
                             args.count, args.seed)
    lookup = {frame_id: index for index, frame_id in enumerate(frame_ids)}
    rows = {frame_id: dataset[lookup[frame_id]] for frame_id in selected}
    device = torch.device("cuda")
    saved_ae = torch.load(args.lidar_checkpoint, map_location="cpu",
                          weights_only=False)
    if (saved_ae.get("grid") != asdict(GRID) or
            saved_ae.get("model") != {"width": 32, "levels": 1}):
        raise ValueError("Expected the frozen audited Stage-II LiDAR autoencoder")
    autoencoder = SparseVoxelAutoencoder(width=32, levels=1).to(device)
    autoencoder.load_state_dict(saved_ae["model_state"])
    autoencoder.eval().requires_grad_(False)
    alpha_bars = cosine_alpha_bars(device=device)
    records = {frame_id: {"frame_id": frame_id,
                          "fault": rows[frame_id]["fault_kind"],
                          "models": {}} for frame_id in selected}
    common_identity = None
    for architecture in ARCHITECTURES:
        root = args.run_root / architecture
        checkpoint_path = root / "best_iou.ckpt"
        report_path = root / "selected_val_test.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["checkpoint_sha256"] != sha256(checkpoint_path):
            raise ValueError(f"{architecture} report and checkpoint differ")
        saved = torch.load(checkpoint_path, map_location="cpu",
                           weights_only=False)
        identity = saved["identity"]
        if (identity["revision"] != REVISION or
                identity["architecture"] != architecture or
                identity["radar_encoder"] != "pointnet2" or
                identity["faulty_lidar_encoder"] != "minkowski" or
                identity["lidar_checkpoint_sha256"] != sha256(args.lidar_checkpoint) or
                identity["radar_checkpoint_sha256"] != sha256(args.radar_checkpoint) or
                saved["epoch"] != report["checkpoint_epoch"]):
            raise ValueError(f"{architecture} is not this frozen-conditioning trial")
        for label, path in (("fixed", args.data_cache_root),
                            ("support", args.support_cache_root),
                            ("faulty", args.faulty_root),
                            ("regions", args.fault_region_root),
                            ("radar_features", args.radar_feature_root)):
            if identity["manifests"][args.split][label] != sha256(
                    path / args.split / "manifest.json"):
                raise ValueError(f"{architecture} {label} cache differs")
        comparable = {key: identity[key] for key in
                      ("revision", "grid", "radar_encoder",
                       "faulty_lidar_encoder", "lidar_checkpoint_sha256",
                       "radar_checkpoint_sha256", "manifests", "training")}
        if common_identity is not None and comparable != common_identity:
            raise ValueError("The five checkpoints used different data or settings")
        common_identity = comparable
        threshold = float(report["threshold_sweep"]["threshold"])
        if not 0 <= threshold <= 1.001:
            raise ValueError(f"Invalid selected {architecture} threshold")
        model = build_backbone(architecture,
                               width=identity["backbone_width"]).to(device)
        model.load_state_dict(saved["model"])
        model.eval()
        training = identity["training"]
        for frame_id in selected:
            row = rows[frame_id]
            prepared = _prepare([row], autoencoder, device,
                                training_target=False)
            if prepared is None:
                fine = torch.empty((0, 4), dtype=torch.long, device=device)
                predicted = torch.empty((0, 4), dtype=torch.long)
            else:
                (fine, parents, _, _, faulty, present, radar,
                 _, observed) = prepared
                x0 = _sample(model, parents, faulty / training["latent_scale"],
                             present, radar, alpha_bars, [frame_id],
                             steps=training["validation_steps"],
                              seed=training["seed"], gradient_steps=0,
                              prediction_type=training.get("prediction_type", "epsilon"),
                              x0_clip=training.get("x0_clip", 2.0))
                decoded = decode_codes(autoencoder, parents,
                                       x0 * training["latent_scale"])
                probabilities = gather_logits(decoded.coordinates,
                                              decoded.logits, fine).sigmoid()
                allowed = ~observed
                predicted = _to_bzyx(
                    fine[allowed & (probabilities >= threshold)])
            # Clean target is first read after the model has fixed its scores.
            clean, faulty_scene, completed = full_frame_voxels(
                row["full_clean_xyz"], row["faulty_xyz"], predicted)
            if "clean" not in records[frame_id]:
                records[frame_id]["clean"] = clean
                records[frame_id]["faulty"] = faulty_scene
                records[frame_id]["baseline"] = _score(faulty_scene, clean)
            else:
                if not (torch.equal(clean, records[frame_id]["clean"]) and
                        torch.equal(faulty_scene, records[frame_id]["faulty"])):
                    raise ValueError("Models did not share the same target and input")
            fine_cpu = fine.cpu()
            allowed_cpu = (~observed).cpu() if prepared is not None else torch.empty(0, dtype=torch.bool)
            candidates = fine_cpu[allowed_cpu]
            true_missing = torch.isin(_keys(candidates),
                                     _keys(clean[:, [0, 3, 2, 1]]))
            missing_target = _to_bzyx(candidates[true_missing])
            records[frame_id]["models"][architecture] = {
                "epoch": int(saved["epoch"]), "threshold": threshold,
                "added": predicted, "completed": completed,
                "full": _score(completed, clean),
                "missing": _score(predicted, missing_target)}
            print(f"{frame_id} {row['fault_kind']} {architecture}: "
                  f"full IoU {records[frame_id]['baseline']['eligible_iou']:.2%}"
                  f" -> {records[frame_id]['models'][architecture]['full']['eligible_iou']:.2%}; "
                  f"new cells {len(predicted):,}", flush=True)
        del model
        torch.cuda.empty_cache()
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = [_save_frame(args.output_root, records[frame_id])
                 for frame_id in selected]
    links = "".join(
        f'<li><a href="{html.escape(row["frame_id"], quote=True)}.html">'
        f'{html.escape(row["frame_id"])} · {html.escape(row["fault"])}</a>'
        f' · baseline {row["baseline"]["eligible_iou"]:.2%}'
        + "".join(f' · {name}: {row["models"][name]["full"]["eligible_iou"]:.2%}'
                  for name in ARCHITECTURES) + '</li>' for row in summaries)
    index = ("<!doctype html><html lang='en'><meta charset='utf-8'>"
             "<title>Five matched Stage II test samples</title>"
             "<style>body{background:#101820;color:#edf4fa;font:16px system-ui;padding:24px}"
             "a{color:#9dcafb}li{margin:15px 0}</style>"
             "<h1>Five matched Stage II test samples</h1>"
             "<p>The same five seeded test frames are reconstructed by all five "
             "models. Thresholds were selected on validation, independently for "
             "each model. Open a frame to toggle every predicted occupancy voxel.</p>"
             f"<ol>{links}</ol></html>")
    (args.output_root / "index.html").write_text(index, encoding="utf-8")
    (args.output_root / "summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"Open: {args.output_root / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
