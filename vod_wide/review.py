"""Read-only, on-demand review of the saved L4-only repairs. Run via scripts/review_vod_l4.sh."""
import base64
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import traceback
import webbrowser

import numpy as np

from vod_a.release import EVAL, Scans, read, read_cloud, sha
from .stage import DIMS, EXTENT

HERE = Path(__file__).parent
LOW = np.array(EXTENT[:3])
HIGH = np.array(EXTENT[3:])
STEP = np.array([.2, .2, .25])
TOTAL = int(np.prod(DIMS))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def packed(a, dtype="<f4"):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def xyz(points):
    return packed(points[:, :3])


def blob(k):
    return packed(k, "<u4")


def repaired_keys(points):
    check(points.ndim == 2 and points.shape[1] == 3 and np.isfinite(points).all(),
          "Invalid saved predictions")
    vox = np.floor((points - LOW) / STEP).astype(int)
    check(np.allclose(LOW + (vox + .5) * STEP, points, rtol=0, atol=1e-5),
          "Saved points are not wide-grid voxel centres")
    k = np.ravel_multi_index(tuple(vox.T), DIMS)
    check(len(np.unique(k)) == len(k), "Duplicate additions")
    return k


def saved_points(folder, ids, index, level):
    # The repair writer batches 48 validation frames, keyed by actual frame ID and level.
    with np.load(folder / f"{index // 48 * 48:05d}.npz", allow_pickle=False) as archive:
        return archive[f"{ids[index]}_{level}"]


def detection_summary(path):
    """Optional aggregate context. Per-frame detection boxes are not saved by score.py."""
    digest = sha(path/"repairs/policy.json")
    scores = {}
    for level, beta in enumerate(EVAL):
        files = [path/"scores"/f"L4DR-{level}-{arm}.json" for arm in ("raw", "repaired")]
        if all(p.is_file() for p in files):
            before, after = map(read, files)
            if (after.get("repairs") == digest and before["beta"] == after["beta"] == beta
                    and all(before[k] == after[k] for k in ("checkpoint", "ids", "frames", "config"))):
                scores[beta] = [row["AP_3d"]["R40_moderate"]["mAP"] for row in (before, after)]
    return scores


def partition(obs, target, ng, support, active, added):
    """Disjoint support, addition and missed-target classes. All counts use exact voxel keys."""
    def mask(k):
        check(((0 <= k) & (k < TOTAL)).all(), "Voxel outside wide grid")
        m = np.zeros(TOTAL, bool)
        m[k] = True
        return m

    seen, clean, radar, pred = map(mask, (obs, target, support, active))
    check(radar[active].all(), "XGBoost expanded the radar gate")
    check(not seen[added].any(), "Saved addition overlaps measured occupancy")
    check(pred[added].all(), "Saved addition outside replayed XGBoost and radar gate. Check the source and policy.")
    recovered = mask(added)
    missing = clean & ~seen
    exact = int(clean[added].sum())
    union = int((clean | seen).sum())
    common = int((clean & seen).sum())
    layers = dict(
        rejected=support[~pred[support]], locked=active[seen[active]], eligible=active[~seen[active]],
        fp=added[~clean[added]], hit=added[clean[added]],
        missRadar=np.flatnonzero(missing & ~radar),
        missXgb=np.flatnonzero(missing & radar & ~pred),
        missR2=np.flatnonzero(missing & pred & ~recovered),
        extra=np.flatnonzero(seen & ~clean),
    )
    stats = dict(measured=len(obs), clean=len(target), support=len(support), active=len(active),
                 eligible=len(layers["eligible"]), added=len(added), hits=exact, missing=int(missing.sum()),
                 rawIoU=common/union if union else None,
                 repairedIoU=(common+exact)/(union+len(added)-exact) if union or len(added) else None)
    if len(ng):
        check(clean[ng].all(), "Non-ground labels outside clean occupancy")
        lost = ng[~seen[ng]]
        stats["ng"] = [len(lost), int(radar[lost].sum()), int(pred[lost].sum()), int(recovered[lost].sum())]
        layers["ng"] = lost
    else:
        stats["ng"] = None
    check(stats["missing"] == exact + sum(len(layers[n]) for n in ("missRadar", "missXgb", "missR2")),
          "Clean occupancy accounting failed")
    return {k: blob(v) for k, v in layers.items()}, stats


def boxes(scans, fid):
    """VoD label_2 camera-bottom-centred boxes in LiDAR coordinates, for display only."""
    from vod_fog.cache import camera_from_sensor
    path = scans.lidar / "label_2" / (fid + ".txt")
    if not path.is_file():
        return []
    inv = np.linalg.inv(camera_from_sensor((scans.lidar / "calib" / (fid+".txt")).read_bytes()))
    result = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 15 or p[0].lower() == "dontcare":
            continue
        h, w, length, x, y, z, yaw = map(float, p[8:15])
        if min(h, w, length) <= 0:
            continue
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c,0,s], [0,1,0], [-s,0,c]])
        corners = np.array([[u*length/2, level, v*w/2] for level in (0,-h)
                            for u,v in [(1,1),(1,-1),(-1,-1),(-1,1)]])
        a = (corners @ rot.T + [x,y,z]) @ inv[:3,:3].T + inv[:3,3]
        if (a.max(0) >= LOW).all() and (a.min(0) < HIGH).all():
            result.append([p[0], a.round(4).tolist()])
    return result


def raw_radar(scans, fid, sweeps, transform):
    from vod_a import inputs
    a = read_cloud(inputs.radar_dir(scans, sweeps) / (fid+".bin"), 7)
    a[:, :3] = a[:, :3] @ transform[:3,:3].T + transform[:3,3]
    return a[((a[:,:3] >= LOW) & (a[:,:3] < HIGH)).all(1)]


class Arm:
    def __init__(self, path, sweeps, vod):
        from aura_fog.localization import Fusion
        from vod_a import inputs
        self.path, self.sweeps = path, sweeps
        run = read(path / "run.json")
        self.ids = read(path / "ids.json")["val"]
        check(run["sweeps"] == sweeps and run["geometry"] == list(EXTENT)
              and run["voxels"] == list(DIMS) and run["beta"] == ["0.200"]
              and run["eval_beta"] == list(EVAL), "Expected L4-only wide run")
        cache = path / "prepared"
        ready, policy = read(cache/"ready.json"), read(path/"repairs/policy.json")
        check(ready["plan"]["support"] == [6, 1.6] and ready["plan"]["radar_frames"] == sweeps
              and ready["plan"]["run"] == sha(path/"run.json")
              and run["release"] == sha(path/"release.json")
              and ready["plan"]["inputs"] == sha(inputs.__file__),
              "Saved grid or inference code differs from this viewer")
        for key, file in (("ready", cache/"ready.json"), ("frames", path/"ids.json"),
                          ("xgb", cache/"xgboost.json")):
            check(policy[key] == sha(file), "Repair policy mismatch for "+key)
        check(ready["files"]["models.npz"] == sha(cache/"models.npz"), "Changed XGBoost profiles")
        self.scans = Scans(vod, read(path/"release.json"))
        self.localizer = Fusion.load(cache)
        self.localizer[1].booster.set_param({"nthread": 1})
        r2 = read(path/"r2/results.json")
        self.cutoff = ready["cutoff"]
        check(policy["cutoff"] == self.cutoff and policy["threshold"] == r2["threshold"],
              "Repair thresholds differ from the run")
        self.info = dict(epoch=r2["epoch"], threshold=r2["threshold"], cutoff=self.cutoff/inputs.SCALE,
                         summary=read(path/"repairs/summary.json"), detection=detection_summary(path))

    @lru_cache(maxsize=6)
    def fixed(self, fid):
        from vod_a import inputs
        t = inputs.geometry(self.scans, fid)
        radar, sites = inputs.support(self.scans, fid, t, self.sweeps)
        inv = np.linalg.inv(t)
        ref = self.scans.scan(fid, "clear")
        target, ng = inputs.labels(ref, inv, fid)
        return inv, radar, sites, ref, target, ng, raw_radar(self.scans, fid, self.sweeps, t)

    def frame(self, i, level):
        from vod_a import inputs
        fid = self.ids[i]
        inv, radar, sites, ref, target, ng, raw = self.fixed(fid)
        scan = self.scans.scan(fid, EVAL[level]) if level else ref
        obs, features = inputs.measurement(scan, inv, radar, self.sweeps)
        scores = inputs.predict(*self.localizer, [features])[0]
        check(np.isfinite(scores).all() and scores.shape == (676,), "Invalid XGBoost tile scores")
        selected = inputs.select_sites(obs, sites, scores, self.cutoff)
        support = inputs.gate_keys(sites)
        active = inputs.gate_keys(selected["fine_zyx"].numpy())
        added = repaired_keys(saved_points(self.path/"repairs", self.ids, i, level))
        layers, stats = partition(obs, target, ng, support, active, added)
        return dict(id=fid, level=level, sweeps=self.sweeps, points=dict(
            clean=xyz(inputs.region(ref, inv)), measured=xyz(inputs.region(scan, inv)),
            raw=xyz(raw), radar=xyz(radar)), cells=layers, stats=stats, boxes=boxes(self.scans, fid),
            scores=scores.tolist(), ages=packed(-radar[:, 6], "u1"))


def encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


def serve(arms, port):
    ids = next(iter(arms.values())).ids
    check(all(arm.ids == ids for arm in arms.values()), "Validation IDs differ between runs")
    files = {"/": ("text/html", (HERE/"review.html").read_bytes()),
             "/review.js": ("text/javascript", (HERE/"review.js").read_bytes()),
             "/index.json": ("application/json", encode(dict(ids=ids, levels=EVAL,
                                       arms={k: v.info for k, v in arms.items()})))}
    lock = threading.Lock()

    @lru_cache(maxsize=8)
    def frame(sweeps, i, level):
        return encode(arms[sweeps].frame(i, level))

    class Viewer(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self.send_error(403)
            route = self.path.split("?", 1)[0]
            m = re.fullmatch(r"/frame/(5|20)/(\d{1,4})/([0-4])", route)
            if route in files:
                mime, data = files[route]
            elif m and int(m[1]) in arms and int(m[2]) < len(ids):
                try:
                    with lock:
                        mime, data = "application/json", frame(*map(int, m.groups()))
                except Exception as exc:
                    traceback.print_exc()
                    return self.send_error(500, "Review failed", str(exc))
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", mime+"; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", port), Viewer) as server:
        url = f"http://127.0.0.1:{port}/"
        print(f"Open {url} on Ubuntu | {len(ids)} validation scans | Ctrl+C stops the viewer")
        if os.getenv("OPEN", "1") != "0":
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    import torch
    from .run import grid_check
    torch.set_num_threads(1)
    grid_check()
    work = Path(os.environ["WIDE"])
    runs = {}
    for n in (20, 5):
        d = work/f"radar{n}"
        if (d/"repairs/summary.json").is_file():
            runs[n] = Arm(d, n, Path(os.environ["VOD"]))
            print(f"Ready | radar{n} | EMA epoch {runs[n].info['epoch']}")
        else:
            print(f"No completed repairs in {d}")
    check(runs, f"No completed 5- or 20-sweep L4 repairs under {work}")
    serve(runs, int(os.getenv("PORT", "8765")))
