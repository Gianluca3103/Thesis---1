"""VoD AP and predeclared center-in-region diagnostics."""

import numpy as np

from common import CLASSES, in_fault


THRESHOLDS = (0.50, 0.25, 0.25)
DISTANCES = ((0, 15), (15, 30), (30, float("inf")))


def centers(info, annotations):
    xyz = np.asarray(annotations["location"], dtype=np.float64).reshape(-1, 3)
    c = info["calib"]
    lidar_to_rect = c["R0_rect"] @ c["Tr_velo_to_cam"]
    xyz_lidar = (np.c_[xyz, np.ones(len(xyz))] @ np.linalg.inv(lidar_to_rect).T)[:, :3]
    xyz_lidar[:, 2] += annotations["dimensions"][:, 1] / 2
    return xyz_lidar


def subset(annotation, keep):
    return {key: (value[keep] if isinstance(value, np.ndarray) and len(value) == len(keep) else value)
            for key, value in annotation.items()}


def measure(gt, pred, *, corridor=False, bev=False):
    from pcdet.datasets.vod_evaluation.kitti_official_evaluate import clean_data, eval_class, get_m_ap

    overlaps = np.tile(np.asarray(THRESHOLDS), (1, 3, 1))
    eligible = {name: sum(clean_data(g, d, i, 0, roi_clean=corridor)[0]
                          for g, d in zip(gt, pred)) for i, name in enumerate(CLASSES)}
    out = {"eligible_gt": eligible}
    for metric, label in ((2, "3d"), (1, "bev")) if bev else ((2, "3d"),):
        precision = eval_class(gt, pred, list(range(len(CLASSES))), [0], metric, overlaps,
                               num_parts=min(128, len(gt)), custom_method=3 if corridor else 0)["precision"]
        ap = get_m_ap(precision)[:, 0, 0]
        by_class = {name: float(ap[i]) if eligible[name] else None for i, name in enumerate(CLASSES)}
        supported_ap = [value for value in by_class.values() if value is not None]
        out[label + "_ap"] = by_class
        out[label + "_map"] = float(np.mean(supported_ap)) if supported_ap else None
    return out


def evaluation(infos, predictions, faults, detailed=False):
    gt = [row["annos"] for row in infos]
    ids = [row["point_cloud"]["lidar_idx"] for row in infos]
    if ids != [row["frame_id"] for row in predictions]:
        raise ValueError("Detector output does not match the official frame order")
    report = {"entire_area": measure(gt, predictions, bev=detailed)}
    if not detailed:
        return report
    report["driving_corridor"] = measure(gt, predictions, corridor=True, bev=True)
    gst, dst = zip(*[(centers(i, g), centers(i, p)) for i, g, p in zip(infos, gt, predictions)])
    frames = list(range(len(infos)))
    scopes = {"fault_region": frames}
    for fault in sorted({faults[fid]["kind"] for fid in ids}):
        scopes["fault/" + fault] = [i for i in frames if faults[ids[i]]["kind"] == fault]
        scopes["fault_region/" + fault] = scopes["fault/" + fault]
    for kind in sorted({faults[fid]["kind"].rsplit("_", 1)[0] for fid in ids}):
        scopes["fault_type/" + kind] = [
            i for i in frames if faults[ids[i]]["kind"].rsplit("_", 1)[0] == kind]
    for low, high in DISTANCES:
        scopes[f"distance/{low}-{high:g}m"] = frames
    for label, indices in scopes.items():
        if label.startswith("fault_region"):
            pairs = [(in_fault(gst[i], faults[ids[i]]["region"]),
                      in_fault(dst[i], faults[ids[i]]["region"])) for i in indices]
        elif label.startswith("distance/"):
            low, high = map(float, label.split("/")[1].rstrip("m").split("-"))
            def distance_mask(xyz):
                r = np.linalg.norm(xyz[:, :2], axis=1)
                return (r >= low) & (r < high)
            pairs = [(distance_mask(gst[i]), distance_mask(dst[i])) for i in indices]
        else:
            report[label] = measure([gt[i] for i in indices], [predictions[i] for i in indices])
            continue
        selected_gt = [subset(gt[i], g | (gt[i]["name"] == "DontCare")) for i, (g, _) in zip(indices, pairs)]
        selected_preds = [subset(predictions[i], p) for i, (_, p) in zip(indices, pairs)]
        report[label] = measure(selected_gt, selected_preds)
    return report
