"""Only corrupted measurements cross the inference boundary."""
import hashlib
import os
from pathlib import Path
import numpy as np
from vod_a.release import Scans, FILES, fixed, read, read_cloud, sha, splits
from vod_fog.cache import camera_from_sensor

BASE = Path(__file__).resolve().parents[1]
CFG = read(BASE/'configs/vod.json')
FOG = CFG['fog']
EXTRA = ('total_loss', 'fov_filter', 'partial_loss_30', 'partial_loss_40', 'partial_loss_50')


def partition(ids):
    for group in ('train', 'val'):
        digest = hashlib.sha256(' '.join(sorted(ids[group])).encode()).hexdigest()
        if digest != CFG[group+'_sha256']:
            raise ValueError('Different official VoD IDs for '+group)
    final = ids['val']
    dev = sorted(f for f in ids['train'] if int(f) >= CFG['development_from'])
    protected = {int(f)+d for f in dev+final for d in range(-CFG['buffer'], CFG['buffer']+1)}
    train = sorted(f for f in ids['train'] if int(f) not in protected)
    return dict(train=train, dev=dev, final=final,
                buffer=sorted(set(ids['train'])-set(train+dev)))


def transform(x, matrix):
    return (x[:, :3] @ matrix[:3, :3].T + matrix[:3, 3]).astype('f4')


def xyz(x):
    a = np.asarray(x, dtype='<f4')
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError('Expected finite LiDAR XYZ, metres')
    return np.ascontiguousarray(a)


def save(path, points):
    a = xyz(points)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), a):
            raise FileExistsError('Use a new run name: '+str(path))
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.save(stream, a, allow_pickle=False)
    tmp.replace(path)


class Data:
    def __init__(self, verify=False):
        self.out = Path(os.environ['OUT'])
        vod = Path(os.environ['VOD'])
        source = Path(os.environ['SOURCE5'])
        files = read(source/'release.json')
        ids = splits(vod)
        if read(source/'ids.json') != ids:
            raise ValueError('Existing release ID order changed')
        self.ids = partition(ids)
        self.scans = Scans(vod, files)
        self.sweeps = int(os.getenv('SWEEPS', '5'))
        if self.sweeps not in (5, 20):
            raise ValueError('Use 5 or verified 20 sweeps')
        self.home = self.out/('radar%d' % self.sweeps)
        first = self.scans.radar5(self.ids['dev'][0])
        if not len(first) or not np.all(first[:, 6] == 0):
            raise ValueError('Expected a new five-sweep sequence at dev boundary')
        # DDP workers verify the same metadata. Only rank zero writes it.
        writer = int(os.getenv('RANK','0')) == 0
        if writer:
            fixed(self.out/'split.json', self.ids)
        names = {f'_CVL_beta_{v}.zip' for v in FOG.values() if v != 'clear'}
        for name in sorted(names):
            p = Path(files[name])
            size, digest = FILES[name]
            if p.name != name or p.stat().st_size != size or (verify and sha(p) != digest):
                raise ValueError('Release mismatch '+name)
        if writer:
            fixed(self.out/'inputs.json', dict(config=CFG, vod=str(vod),
                  split=sha(self.out/'split.json'), archives={n:[files[n], FILES[n][1]] for n in names}))
        print('VoD', {k:len(v) for k,v in self.ids.items()}, 'sweeps', self.sweeps)

    def calib(self, fid):
        def read_calib(folder):
            return camera_from_sensor((folder/(fid+'.txt')).read_bytes())
        return read_calib(self.scans.lidar/'calib'), read_calib(self.scans.rc)

    def radar(self, fid):
        l, r = self.calib(fid)
        cloud = self.scans.radar5(fid) if self.sweeps == 5 else read_cloud(
            self.scans.vod/'radar_20frames_verified_doppler_radial/training/velodyne'/(fid+'.bin'), 7)
        if not np.isin(cloud[:,6], np.arange(1-self.sweeps, 1)).all():
            raise ValueError('Invalid sweep history '+fid)
        return cloud[:, :3], np.linalg.solve(l, r)

    def observed(self, fid, level):
        if level in FOG:
            return self.scans.scan(fid, FOG[level])
        if level == 'total_loss':
            return np.empty((0,4), 'f4')
        if level == 'fov_filter':
            from models.radar_lidar_stage2.fault_data import severe_fov_filter
            return severe_fov_filter(self.scans.scan(fid, 'clear'))
        if level in EXTRA:
            from models.radar_lidar_stage2.mild_fault_data import partial_azimuth_loss, frame_seed
            scan = self.scans.scan(fid, 'clear')
            split = 'val' if fid in self.ids['final'] else 'train'
            keep = partial_azimuth_loss(scan[:,:3], int(level[-2:])/100,
                                        frame_seed(CFG['seed'], split, fid))
            # Match retained rows without replacing their reflectances.
            def rows(a):
                return np.ascontiguousarray(a).view('V12').ravel()
            values = np.unique(rows(keep))
            indices = np.flatnonzero(np.isin(rows(scan[:,:3]), values))
            if len(indices) != len(keep):
                i, indices = 0, []
                for j, p in enumerate(scan):
                    if i < len(keep) and np.array_equal(p[:3], keep[i]):
                        indices.append(j)
                        i += 1
            if len(indices) != len(keep):
                raise ValueError('Fault alignment error')
            return scan[indices]
        raise ValueError(level)

    def pose(self, fid):
        import json
        with (self.scans.lidar/'pose'/(fid+'.json')).open() as f:
            odom = json.loads(f.readline())['odomToCamera']
        lidar, _ = self.calib(fid)
        return np.asarray(odom,dtype=float).reshape(4,4) @ lidar

    def local_map(self, fid, clean, radius):
        # Optional VoD adaptation. Never cross split, gap or radar sequence reset.
        allowed = set(self.ids['train'] if fid in self.ids['train'] else self.ids['dev'])
        if fid not in allowed:
            raise ValueError('No maps on held-out frames')
        origin = self.pose(fid)
        parts = [clean]
        for direction in (-1,1):
            previous = fid
            for offset in range(1,radius+1):
                other = '%05d' % (int(fid)+direction*offset)
                if other not in allowed:
                    break
                newer = max(previous,other)
                if not (self.scans.radar5(newer)[:,6] == -1).any():
                    break
                matrix = np.linalg.solve(origin,self.pose(other))
                points = self.scans.scan(other,'clear').copy()
                points[:,:3] = transform(points,matrix)
                parts.append(points)
                previous = other
        joined = np.concatenate(parts)
        _, which = np.unique(np.floor(joined[:,:3]/.1),axis=0,return_index=True)
        return joined[which]

    def pair(self, fid, level, radar=False):
        if fid not in self.ids['train'] and fid not in self.ids['dev']:
            raise ValueError('Held-out or buffered frame in training')
        clean = self.scans.scan(fid, 'clear')
        if getattr(self,'map_radius',0):
            clean = self.local_map(fid,clean,self.map_radius)
        return (self.radar(fid) if radar else self.observed(fid, level)), clean
