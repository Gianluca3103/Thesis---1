"""Fixed geometry and scoring masks shared by every method."""
import numpy as np
from scipy.spatial import cKDTree
from aura_fog.localization import Grid, keys, centers
from models.radar_lidar_stage2.ground_range_geometry import plane_support
from models.radar_lidar_crossmodal_v1.radar_pruner import unique_radar_voxel_centers
from vod_fog.cache import MINIMUM, MAXIMUM
from baselines.common.data import CFG, transform

GRID = Grid(2.)


def crop(points, inv):
    if GRID.size != 676 or not np.allclose(np.r_[MINIMUM,MAXIMUM], [0,-25.6,-3,51.2,25.6,2]):
        raise ValueError('Run with the wide r2-source first on PYTHONPATH')
    p = points[:,:3]
    p = p[((p >= MINIMUM)&(p < MAXIMUM)).all(axis=1)]
    # Same common field of view as vod_a.inputs.region.
    r = p @ inv[:2,:3].T + inv[:2,3]
    return p[(r[:,0]>0)&(abs(r[:,1]) <= np.tan(np.deg2rad(70))*r[:,0])]


def repair(observed, generated, expected):
    # A frozen train-only tile density reference. No clean data or labels.
    k = np.unique(keys(observed))
    deficient = GRID.count(k) < expected * (1-CFG['repair_deficit'])
    g = keys(generated)
    keep = deficient[GRID.tile(g)] & ~np.isin(g,k)
    return np.concatenate([observed,generated[keep]])


def boxes(path):
    ans = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].lower() == 'dontcare':
            continue
        h,w,l,x,y,z,yaw = map(float, fields[8:15])
        if min(h,w,l) <= 0:
            continue
        c,s = np.cos(yaw),np.sin(yaw)
        rot = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        ans.append((np.array([x,y-h/2,z]), rot, np.array([l,h,w])/2))
    return ans


class Masks:
    def __init__(self, clean, seen, radar, camera, labels, fid):
        self.camera, self.boxes = camera, labels
        self.plane, _ = plane_support(clean,seed=CFG['seed']+int(fid))
        self.missing = np.setdiff1d(keys(clean),keys(seen))
        self.fault = GRID.count(self.missing)>0
        # Six distinct occupied radar voxels within 1.6 m of a fine voxel center.
        inside = ((radar >= MINIMUM)&(radar < MAXIMUM)).all(1)
        self.tree = cKDTree(unique_radar_voxel_centers(radar[inside]))
        self.supported = self.gate(self.missing)
        self.clean = self.groups(clean)

    def gate(self, k):
        return self.tree.query(centers(k), k=[6])[0][:,0] <= 1.6+1e-9

    def groups(self, p):
        k = keys(p)
        fault = self.fault[GRID.tile(k)]
        obj = np.zeros(len(p),bool)
        cam = transform(p,self.camera)
        for center,rot,half in self.boxes:
            obj |= (abs((cam-center) @ rot) <= half).all(1)
        answer = dict(full=p, fault=p[fault], missing=p[np.isin(k,self.missing)],
                      radar_fault=p[fault & self.gate(k)], objects=p[obj])
        if self.plane is not None:
            ground = abs(p[:,2]-p[:,:2] @ self.plane[:2]-self.plane[2]) <= .15
            answer.update(ground=p[ground], nonground=p[~ground])
        return answer
