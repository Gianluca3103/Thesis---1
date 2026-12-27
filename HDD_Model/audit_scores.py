"""Per-view occupancy errors on the trainer's unobserved, non-ground target protocol."""

from collections import Counter, defaultdict
import hashlib

import numpy as np
from scipy.spatial import cKDTree

from .audit_cache import LOW, SIZE, csv_rows, keys, occupancy, ratio, require, side
from .compare_thresholds import scene_map
from .occupancy_diagnostics import Scores, ranking, calibration, distributions
from .shards import make_loader, write_json


def metrics(c):
    tp, fp, fn = (int(c[k]) for k in ("tp", "fp", "fn"))
    return dict(c, iou=ratio(tp, tp+fp+fn), recall=ratio(tp, tp+fn), precision=ratio(tp, tp+fp),
                f1=ratio(2*tp, 2*tp+fp+fn), positives=tp+fn, predicted=tp+fp)


def counts(pred, y):
    tp = int((pred & y).sum())
    return Counter(sites=len(y), tp=tp, fp=int(pred.sum())-tp, fn=int(y.sum())-tp)


def nearest(query, reference):
    if not len(query) or not len(reference):
        return np.full(len(query), np.inf)
    return cKDTree(reference).query(query)[0]


def spatial_groups(pools, dims, pred, target, floor):
    # Accumulate micro counts, including groups with no positive prediction.
    for field, groups, names in dims:
        bins = [np.bincount(groups, minlength=len(names)) for groups in
                (groups, groups[pred & target], groups[pred & ~target], groups[target & ~pred], groups[pred & floor])]
        for name, row in zip(names, zip(*bins)):
            pools[(field, name)].update(dict(zip(("sites", "tp", "fp", "fn", "ground_fp"), map(int, row))))


class Breakdown:
    def __init__(self, split, threshold, scenes, out, save_sites=False, paired=None):
        self.split, self.threshold, self.scenes = split, threshold, scenes
        self.out, self.save_sites = out, save_sites
        self.views, self.seen = [], set()
        self.groups, self.scene_counts = defaultdict(Counter), defaultdict(lambda: np.zeros(6, np.int64))
        self.scores = Scores() if split != "train" else None
        self.paired = paired
        self.brier = 0.
        self.sites = 0
        if save_sites:
            (out / "sites").mkdir()

    def collect(self, rows, batch_ids, probability, target):
        if self.scores:
            self.scores(probability, target)
        b = batch_ids.long().cpu().numpy()
        p = probability.float().cpu().numpy()
        y = target.bool().cpu().numpy()
        require(np.isfinite(p).all() and len(p) == len(b) == len(y), "Invalid probabilities")
        self.brier += float(np.square(p-y).sum(dtype=np.float64))
        self.sites += len(p)
        offsets = np.r_[0, np.cumsum(np.bincount(b, minlength=len(rows)))]
        require((np.diff(b) >= 0).all(), "Unexpected batch order")
        for i, row in enumerate(rows):
            sl = slice(offsets[i], offsets[i+1])
            self.add(row, p[sl], y[sl])

    def add(self, row, p, y):
        fid = row["frame_id"]
        require(fid not in self.seen, f"Duplicate view {fid}")
        self.seen.add(fid)
        scene = self.scenes[fid]
        # FastInputs concatenates the gate rows in their original order.
        gate = row["fine_zyx"].numpy()[:, ::-1]
        obs = occupancy(row["faulty_xyz"])
        target = occupancy(row["non_ground_xyz"])
        g = keys(gate)
        valid = ~obs[g]
        g, xyz = g[valid], gate[valid]
        require(np.array_equal(target[g], y), f"CPU and evaluator targets differ in {fid}")
        floor = occupancy(row["full_clean_xyz"])[g] & ~y
        pred = p >= np.float32(self.threshold)
        if self.paired is not None:
            self.paired(fid, scene, g, y, pred)
        fixed = counts(p >= .5, y)
        c = counts(pred, y)
        c["ground_fp"] = int((pred & floor).sum())
        c["high_conf_fp"] = int(((p >= .9) & ~y).sum())
        c["low_conf_fn"] = int(((p < .1) & y).sum())
        c["missed_outside_gate"] = int((target & ~obs).sum()) - int(y.sum())
        if self.save_sites:
            np.savez_compressed(self.out / "sites" / f"{int(fid)}.npz", xyz=xyz.astype(np.int16),
                                probability=p, occupied=y, ground_only=floor)
        if self.split != "train":
            centers = LOW + (xyz + .5) * SIZE
            dist = nearest(centers, row["filtered_radar"].numpy()[:, :3])
            lidar_dist = nearest(centers, row["faulty_xyz"].numpy())
            dims = [
                ("nearest_measured_lidar_m", np.digitize(lidar_dist, [.5, 1, 2, 4, 8]),
                 ["0-0.5", "0.5-1", "1-2", "2-4", "4-8", "8+"]),
                ("range_xy_m", np.digitize(np.linalg.norm(centers[:, :2], axis=1), [5, 10, 15, 20, 25, 30]),
                 ["0-5", "5-10", "10-15", "15-20", "20-25", "25-30", "30+"]),
                ("height_m", np.digitize(centers[:, 2], [-1.5, -1., -.5, 0., 1.]),
                 ["below -1.5", "-1.5 to -1", "-1 to -0.5", "-0.5 to 0", "0 to 1", "1+"]),
                ("azimuth_deg", np.digitize(np.degrees(np.arctan2(centers[:, 1], centers[:, 0])), [-30,-10,10,30]),
                 ["below -30", "-30 to -10", "-10 to 10", "10 to 30", "30+"]),
                ("nearest_filtered_radar_m", np.digitize(dist, [.2, .5, 1, 1.6]),
                 ["0-0.2", "0.2-0.5", "0.5-1", "1-1.6", "1.6+"]),
                ("radar_in_same_cell", occupancy(row["filtered_radar"][:, :3])[g].astype(int), ["no", "yes"])]
            spatial_groups(self.groups, dims, pred, y, floor)
            # Directional distances to in-gate occupied voxel centers, not a tolerance IoU.
            fp_d = nearest(centers[pred & ~y], centers[y])
            fn_d = nearest(centers[y & ~pred], centers[pred])
            for name, distances in (("fp", fp_d), ("fn", fn_d)):
                for limit in (.2, .5, 1.):
                    c[f"{name}_within_{limit:g}m"] = int((distances <= limit+1e-8).sum())
        meta = dict(scene=scene, side=side(fid), fault=row["fault_kind"])
        for field, label in [("all", "all"), *meta.items(), ("side_fault", side(fid)+"_"+row["fault_kind"])]:
            self.groups[(field, label)].update(c)
        self.scene_counts[scene] += [len(p), int(y.sum()), fixed["tp"], fixed["fp"], c["tp"], c["fp"]]
        self.views.append(dict(view=fid, **meta, threshold=self.threshold, **metrics(c),
                               fixed_tp=fixed["tp"], fixed_fp=fixed["fp"],
                               iou_05=metrics(fixed)["iou"]))

    def finish(self, result):
        require(self.seen == self.scenes.keys(), "Missing evaluation views")
        values = np.sum(list(self.scene_counts.values()), axis=0).tolist()
        n, pos, tp, fp, _, _ = values
        ref = result["missing_cell_additions"]
        require((tp, tp+fp, pos, len(self.seen)) ==
                (ref["exact_tp"], ref["predicted"], ref["eligible_target"], ref["frames"]), "Trainer count mismatch")
        groups = [dict(group=k, label=v, **metrics(c)) for (k,v),c in self.groups.items()]
        csv_rows(self.out / "breakdown.csv", groups)
        csv_rows(self.out / "views.csv", self.views)
        stats = dict(views=len(self.views), threshold=self.threshold, pooled=metrics(self.groups["all", "all"]),
                     fixed=metrics(dict(sites=n, tp=tp, fp=fp, fn=pos-tp)), brier=ratio(self.brier, n),
                     scene_counts={k:v.tolist() for k,v in self.scene_counts.items()}, trainer=result)
        if self.split == "val":
            calibration_stats = self.scores.summarize(self.out, result)
            stats.update(calibration_stats)
        elif self.split == "test":
            # Never sweep test thresholds. Rank the scores and audit their calibration.
            positive, negative = np.concatenate(self.scores.positive), np.concatenate(self.scores.negative)
            positive.sort()
            negative.sort()
            stats["pr_auc"], stats["average_precision"] = ranking(positive, negative)
            stats["ece_20"], rows = calibration(positive, negative)
            csv_rows(self.out / "calibration.csv", rows)
            stats["probabilities"], hist = distributions(positive, negative)
            csv_rows(self.out / "probabilities.csv", hist)
        if self.split != "train":
            worst = [r for r in self.views if r["positives"] >= 50]
            csv_rows(self.out / "worst_50.csv", sorted(worst, key=lambda x:x["iou"])[:50])
        write_json(self.out / "summary.json", stats)
        return stats


class PairedSites:
    """Keep only bit-packed H test predictions until F scores the identical sites."""
    def __init__(self):
        self.first = {}
        self.rows = []

    @staticmethod
    def signature(g, y):
        h = hashlib.sha256(g.astype("<i4", copy=False).tobytes())
        h.update(np.packbits(y).tobytes())
        return h.digest()

    def h(self, fid, scene, g, y, pred):
        self.first[fid] = (scene, self.signature(g, y), np.packbits(pred))

    def f(self, fid, scene, g, y, pred):
        name, digest, packed = self.first.pop(fid)
        require(scene == name and self.signature(g, y) == digest, f"Unpaired sites for {fid}")
        h = np.unpackbits(packed, count=len(y)).astype(bool)
        row = dict(view=fid, scene=scene, side=side(fid))
        for label, chosen in (("both", h & pred), ("only_H", h & ~pred), ("only_F", ~h & pred),
                              ("neither", ~h & ~pred)):
            row[label+"_occupied"] = int((chosen & y).sum())
            row[label+"_empty"] = int((chosen & ~y).sum())
        self.rows.append(row)

    def finish(self, out):
        require(not self.first and self.rows, "Incomplete pairing")
        csv_rows(out / "paired_test_sites.csv", self.rows)
        return {k:sum(r[k] for r in self.rows) for k in self.rows[0] if k.endswith(("_occupied", "_empty"))}


def evaluate_split(model, split, threshold, out, workers, save_sites, paired=None):
    from scripts.train_stage2_minkowski_completion import _evaluate
    a = model.args
    out.mkdir()
    loader = make_loader(a.cache, split, a.batch_size, workers=workers, seed=a.seed, index=a.ssd_index)
    collector = Breakdown(split, threshold, scene_map(loader.dataset.records), out, save_sites, paired)
    result = _evaluate(loader, model.decoder, model.net, model.alpha, model.device, model.options,
                       threshold=.5, split=split, conditioner=model.conditioner, include_bce=True,
                       include_forward_mse=model.options.connected, collect_views=collector.collect)
    stats = collector.finish(result)
    print(f"{split} | {stats['views']:,} views | IoU @0.5 {stats['fixed']['iou']:.2%} "
          f"| @{threshold:.3f} {stats['pooled']['iou']:.2%}")
    return stats
