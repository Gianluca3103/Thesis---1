"""Compare selected Context EMA checkpoints on identical front/rear AURA test views."""

import argparse
import base64
import json
from pathlib import Path
import random

import numpy as np
import torch

from .audit_cache import LOW, SIZE, keys, occupancy, read, require, side
from .compare_thresholds import PREFIX, scene_map
from .context_e_losses import VARIANTS
from .fast_spconv import FastInputs
from .gradient_probe import checkpoint_settings
from .scene_context import RADAR_CONTEXTS
from .ssd_cache import IndexedRows
from .train import CONTEXT_CONTROLS, build_spconv, sha256


DEFAULTS = ("E", "C", "B", *RADAR_CONTEXTS, *("E_" + name for name in VARIANTS), *CONTEXT_CONTROLS)


def choose_pairs(records, scenes, pairs, seed):
    """Sample scenes without replacement, then a complete time pair per scene."""
    lookup = {}
    for i, (_, fid, *_) in enumerate(records):
        lookup[scenes[fid], int(fid)] = i
    candidates = {}
    for (scene, fid), i in lookup.items():
        if fid % 2 == 0 and (scene, fid + 1) in lookup:
            candidates.setdefault(scene, []).append((i, lookup[scene, fid + 1]))
    require(1 <= pairs <= len(candidates),
            f"Choose 1 to {len(candidates)} scenes with front and rear views")
    rng = random.Random(seed)
    return [idx for scene in rng.sample(sorted(candidates), pairs)
            for idx in rng.choice(candidates[scene])]


def packed(array):
    """Little-endian float32 for offline viewing, without rounding measured XYZ."""
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode("ascii")


def sites(row):
    xyz = row["fine_zyx"].numpy()[:, ::-1]
    return xyz[~occupancy(row["faulty_xyz"])[keys(xyz)]]


def view_data(row, scene):
    cells = sites(row)
    positive = occupancy(row["non_ground_xyz"])[keys(cells)]
    radar = row["filtered_radar"].numpy()
    return dict(fid=row["frame_id"], scene=scene, side=side(row["frame_id"]),
                loss=int(row["fault_kind"].split("_")[-1]),
                clean=packed(row["full_clean_xyz"].numpy()),
                measured=packed(row["faulty_xyz"].numpy()),
                radar=packed(radar[:, [0, 1, 2, 6]]),
                gate=packed(LOW + (cells + .5) * SIZE), sites=len(cells),
                target=np.flatnonzero(positive).tolist())


def check_report(name, saved, report):
    identity, selection = saved["identity"], saved["iou_selection"]
    training = identity["training"]
    scene, trial = ("E", name[2:]) if name.startswith("E_") else (name, None)
    threshold = report["validation"]["best_grid"]["threshold"]
    require(0 <= threshold <= 1 and
            saved["epoch"] == selection["epoch"] == report["checkpoint_epoch"]
            and training["ablation"] == "Context_" + scene and training["scene_context"] == scene
            and training.get("loss_trial") == trial and report["training"] == training
            and selection == report["selection"] and saved.get("weights") == selection.get("weights") == "ema"
            and selection["objective"] == "in_gate" and selection["threshold"] == .5,
            f"Checkpoint and validation report disagree for Context {name}")
    return threshold


def infer(work, name, rows, views, device):
    from scripts.train_stage2_minkowski_completion import _evaluate

    tag = "Context_" + name
    folder = work / (PREFIX + tag) / "models/spconv"
    path = folder / "best_in_gate_iou.ckpt"
    if not path.is_file():
        path = work.parent / "Gianluca" / (tag + ".ckpt")
    report = read(folder / "threshold_results.json")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    threshold = check_report(name, saved, report)
    args = checkpoint_settings(work, saved["identity"])
    decoder, cond, model, options, alpha, expected = build_spconv(args, device)
    require(expected == saved["identity"], f"Different cache or frozen encoders for {tag}")
    model.load_state_dict(saved["model"], strict=True)
    del saved
    print(f"{tag} | EMA epoch {report['checkpoint_epoch']} | validation cutoff {threshold:.3f}")
    results = []

    def collect(batch, ids, prob, truth):
        # The fast evaluator retains the original gate order and masks measured sites.
        view = views[len(results)]
        require(len(batch) == 1 and batch[0]["frame_id"] == view["fid"] and not ids.any()
                and prob.numel() == view["sites"]
                and truth.nonzero().flatten().tolist() == view["target"],
                f"Gate or target order mismatch at {view['fid']}")
        results.append((prob >= threshold).nonzero().flatten().tolist())

    counts = _evaluate([[row] for row in rows], decoder, model, alpha, device, options,
                       threshold=threshold, split="test", conditioner=FastInputs(cond, batched=True),
                       include_bce=False, collect_views=collect)["missing_cell_additions"]
    require(counts["frames"] == len(results) == len(rows)
            and sum(map(len, results)) == counts["predicted"]
            and sum(len(set(p).intersection(v["target"])) for p, v in zip(results, views)) == counts["exact_tp"],
            f"Rendered counts differ from the evaluator for {tag}")
    return dict(name=name, epoch=report["checkpoint_epoch"], threshold=threshold, predictions=results)


def render(out, payload):
    template = Path(__file__).with_name("context_viewer.html").read_text(encoding="utf-8")
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".html.part")
    tmp.write_text(template.replace("/*DATA*/", data), encoding="utf-8")
    tmp.replace(out)


def run(work, output, device, pairs=4, seed=3103, models=None):
    cache = work / "cache"
    index = work / "ssd_index" / sha256(cache / "manifest.json")
    dataset = IndexedRows(cache, index, "test", "stage2", 3103)
    scenes = scene_map(dataset.records)
    rows = [dataset[i] for i in choose_pairs(dataset.records, scenes, pairs, seed)]
    views = [view_data(r, scenes[r["frame_id"]]) for r in rows]
    print(f"Test views from {pairs} scenes | sample seed {seed}")
    runs = []
    for name in dict.fromkeys(models or DEFAULTS):
        try:
            runs.append(infer(work, name, rows, views, device))
        except (FileNotFoundError, ValueError) as error:
            if models:
                raise
            print(f"Skipping Context {name} | {error}")
    require(runs, "No matching best EMA checkpoint and threshold_results.json found")
    render(output, dict(views=views, models=runs, seed=seed))
    print(f"Viewer saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3103, help="Changes sample selection only")
    parser.add_argument("--models", nargs="+", choices=DEFAULTS, help="By default, discover completed Context runs")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Use the Stage II CUDA environment")
    out = args.output or args.work / "diagnostics" / f"context-samples-{args.seed}.html"
    if out.suffix.lower() != ".html":
        parser.error("Expected an .html output path")
    run(args.work, out, torch.device("cuda"), args.pairs, args.seed, args.models)
