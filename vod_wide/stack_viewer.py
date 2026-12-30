"""Local read-only inspection of aligned clean training scans and their R2 targets."""
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import threading
import traceback
import webbrowser

import numpy as np

from aura_fog.r2_metrics import require
from vod_a import inputs
from vod_a.release import SEED, Scans, read, splits
from vod_fog.cache import camera_from_sensor
from . import future
from .review import blob, encode, xyz
from .run import grid_check, paired


def layers(current, aligned, inv, fid, cached=None):
    """Keep actual point locations separate from per-voxel supervision."""
    anchor = inputs.region(current, inv)
    target = np.unique(inputs.keys(anchor))
    plane, _ = future.plane_support(anchor, seed=SEED+int(fid))
    def nonground(points):
        if plane is None:
            return np.zeros(len(points),bool)
        return abs(points[:,2]-points[:,:2] @ plane[:2]-plane[2]) > .15

    ng = np.unique(inputs.keys(anchor[nonground(anchor)]))
    rows = [dict(points=xyz(anchor), full=blob(target), ng=blob(ng))]
    more = [inputs.region(cloud,inv) for cloud in aligned]
    rejected = 0
    if more:
        visible = future.visible(current, np.concatenate(more))
        rejected = int((~visible).sum())
        masks = np.split(visible,np.cumsum(list(map(len,more)))[:-1])
        more = [a[m] for a,m in zip(more,masks,strict=True)]
    seen = np.zeros(inputs.TOTAL,bool)
    seen[target] = True
    # Ground voxels in the anchor cannot be relabelled. Newly seen voxels can
    # gain non-ground evidence on a later scan, as in future.additions().
    seen_ng = seen.copy()
    checks = []
    for age in range(1,11):
        points = more[age-1] if age<=len(more) else anchor[:0]
        k = inputs.keys(points)
        full = np.unique(k[~seen[k]]) if plane is not None else k[:0]
        extra = np.unique(k[~seen_ng[k] & nonground(points)])
        seen[full] = True
        seen_ng[extra] = True
        if age<=len(more):
            rows.append(dict(points=xyz(points),full=blob(full),ng=blob(extra)))
        if cached is not None and age in future.HORIZONS:
            for tag, occupied in (("full",seen),("ng",seen_ng)):
                combined = np.union1d(target,cached[f"{tag}{age}"])
                checks.append(np.array_equal(np.flatnonzero(occupied),combined))
    require(all(checks),"Target mismatch for "+fid+". Check the VoD source, poses and track labels.")
    return rows, rejected, plane is not None


class Stacks:
    def __init__(self,vod,folder):
        self.vod,self.folder = vod,folder
        self.scans = Scans(vod,{})
        self.ids = sorted(f for f,_ in paired(splits(vod)["train"])["train"])
        self.train = set(self.ids)
        plan = folder/"sources.json"
        if plan.is_file():
            spec = read(plan)
            require(self.ids==spec["train"],"VoD split differs from the training cache")
            self.tracks = None if spec["tracks"]=="None" else Path(spec["tracks"])
            if self.tracks is not None:
                require(self.tracks.is_dir(),"Missing track labels used by cached stacks")
        else:
            self.tracks = future.find_tracks(vod,self.ids)

    @lru_cache(maxsize=32)
    def pose(self,fid):
        d = self.scans.lidar
        calib = camera_from_sensor((d/"calib"/(fid+".txt")).read_bytes())
        return future.pose(d/"pose"/(fid+".json"),calib)

    def view(self,fid):
        require(fid in self.train,"Unknown training frame")
        ids = [f"{int(fid)+k:05d}" for k in range(11)]
        poses = {f:self.pose(f) for f in ids if f in self.train}
        window,reason = future.window(fid,self.train,poses)
        anchor = future.frame(self.vod,self.tracks,fid)
        aligned, used = [],[]
        for age,other in enumerate(window,1):
            nxt = future.frame(self.vod,self.tracks,other)
            if anchor.objects is None or nxt.objects is None:
                reason = "missing_boxes"
                break
            matrix = np.linalg.solve(poses[fid],poses[other])
            aligned.append(future.align(nxt,anchor,matrix,age)[0])
            used.append(other)
        inv = np.linalg.inv(inputs.geometry(self.scans,fid))
        path = self.folder/(fid+".npz")
        cached = None
        if path.is_file():
            with np.load(path,allow_pickle=False) as rec:
                require(rec["ids"].tolist()==used,"Frame IDs differ from cache for "+fid)
                cached = {tag+str(n):rec[tag+str(n)] for tag in ("full","ng") for n in (5,10)}
        arrays, rejected, supported = layers(anchor.xyz,aligned,inv,fid,cached)
        return dict(id=fid,frames=[fid]+used,reason=reason,checked=cached is not None,
                    tracked=self.tracks is not None,ground=supported,rejected=rejected,arrays=arrays)


def handler(stacks):
    page = Path(__file__).with_name("stacks.html").read_bytes()
    index = encode(stacks.ids)
    lock = threading.Lock()

    @lru_cache(maxsize=3)
    def load(fid):
        print("Aligning training frame",fid,flush=True)
        return encode(stacks.view(fid))

    class Viewer(BaseHTTPRequestHandler):
        def do_GET(self):
            port = self.server.server_port
            if self.headers.get("Host") not in (f"127.0.0.1:{port}",f"localhost:{port}"):
                return self.send_error(403)
            route = self.path.partition("?")[0]
            m = re.fullmatch(r"/frame/([0-9]{5})",route)
            mime = "application/json"
            if route=="/":
                mime,data = "text/html",page
            elif route=="/index.json":
                data = index
            elif m and m[1] in stacks.train:
                try:
                    with lock:
                        data = load(m[1])
                except Exception as exc:
                    traceback.print_exc()
                    return self.send_error(500,"Could not load scan",str(exc))
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type",mime+"; charset=utf-8")
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("Cross-Origin-Resource-Policy","same-origin")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):
                pass
    return Viewer


def main():
    import torch
    torch.set_num_threads(1)
    grid_check()
    stacks = Stacks(Path(os.environ["VOD"]),Path(os.environ["DENSE"])/"targets")
    with ThreadingHTTPServer(("127.0.0.1",int(os.getenv("PORT","8776"))),handler(stacks)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Open {url} on Ubuntu | {len(stacks.ids):,} training frames | Ctrl+C stops the viewer")
        if os.getenv("OPEN","1")!="0":
            threading.Thread(target=webbrowser.open,args=(url,),daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__=="__main__":
    main()
