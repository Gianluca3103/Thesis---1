"""Geometry in metres. No model-specific masks or correspondences."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import rel_entr

ORIGIN = np.array([0., -25.6, -3.])


def cells(x, size, dims=3):
    q = (x[:, :dims].astype(np.float64)-ORIGIN[:dims])/size
    # Snap float32 conversion error only at cell boundaries.
    q = np.where(abs(q-np.rint(q)) < 2e-5, np.rint(q), q)
    return np.floor(q).astype(np.int32)


def distribution(a, b, size, dims=3):
    rows = cells(np.concatenate([a,b]), size, dims)
    _, inv = np.unique(rows, axis=0, return_inverse=True)
    inv = inv.ravel()
    p = np.bincount(inv[:len(a)], minlength=len(rows))
    q = np.bincount(inv[len(a):], minlength=len(rows))
    iou = float(((p>0)&(q>0)).sum()/((p+q)>0).sum()) if len(rows) else None
    if not len(a) or not len(b):
        return iou, None
    p, q = p/len(a), q/len(b)
    m = (p+q)/2
    return iou, float((rel_entr(p,m)+rel_entr(q,m)).sum()/(2*np.log(2)))


def rays(x):
    dist = np.linalg.norm(x, axis=1)
    valid = dist > 0
    z = np.degrees(np.arcsin(np.clip(x[:,2]/np.maximum(dist,1e-8), -1, 1)))
    valid &= (z >= -25) & (z <= 3)
    v = np.minimum(63, np.floor((3-z)*64/28)).astype(int)
    u = np.floor((.5-np.arctan2(x[:,1],x[:,0])/(2*np.pi)) % 1 * 1024).astype(int) % 1024
    image = np.full(64*1024, np.inf)
    np.minimum.at(image, (1024*v+u)[valid], dist[valid])
    return image


def metrics(pred, ref):
    a = cKDTree(ref).query(pred)[0]
    b = cKDTree(pred).query(ref)[0]
    both = len(a)>0 and len(b)>0
    f, r = (float(a.mean()), float(b.mean())) if both else (None,None)
    out = dict(predicted=len(a), reference=len(b), p2gt_m=f, gt2p_m=r, ucd_m=r,
               median_p2gt_m=float(np.median(a)) if both else None,
               umhd_m=float(np.median(b)) if both else None,
               mhd_median_m=float((np.median(a)+np.median(b))/2) if both else None,
               chamfer_m=(f+r)/2 if both else None, mhd_m=max(f,r) if both else None)
    for t in (.1,.2,.4):
        p = float((a<=t+1e-7).mean()) if len(a) else 0.
        q = float((b<=t+1e-7).mean()) if len(b) else 0.
        for k,v in [('precision',p),('recall',q),('f',2*p*q/(p+q) if p+q else 0.)]:
            out[f'{k}_{t}'] = v if len(a)+len(b) else None
    for s in (.1,.2,.5):
        out[f'iou_{s}'], divergence = distribution(pred, ref, s)
        if s == .2:
            out['jsd_3d_bits'] = divergence
            out['jsd_bev_bits'] = distribution(pred,ref,s,2)[1]
    x,y = rays(pred),rays(ref)
    hit = np.isfinite(x)&np.isfinite(y)
    e = x[hit]-y[hit]
    out.update(ray_coverage=float(hit.sum()/np.isfinite(y).sum()) if np.isfinite(y).any() else None,
               depth_mae_m=float(abs(e).mean()) if len(e) else None,
               depth_rmse_m=float(np.sqrt((e**2).mean())) if len(e) else None)
    return out


def preservation(pred, observed, clean):
    # Scoring only. A healthy return matches original XYZ within one millimetre.
    healthy = observed[cKDTree(clean).query(observed)[0] <= .001]
    if not len(healthy):
        return None
    return float((cKDTree(pred).query(healthy)[0] <= .001).mean())
