"""EMA evaluation on fixed FOV regions. A threshold sweep runs only after selection."""
from collections import Counter, defaultdict
import gc
import numpy as np
import torch
from tqdm import tqdm

from .fov_metrics import area_mask
from .localization import keys
from .r2_compare import core, gate_keys, raw
from .r2_metrics import TOTAL, require, write_csv
from .radius_model import paired_noise


def describe(row, split, seed):
    """Prepare evaluation labels separately from model inputs, in the loader worker."""
    fid = row["frame_id"]
    fault = row["fault_kind"]
    require(fault in raw.PARTIAL_ONLY_TYPES, "Expected FOV faults")
    region = raw.partial_azimuth_region(row["full_clean_xyz"].numpy(),
        int(fault.rsplit("_",1)[1])/100, raw.frame_seed(seed,split,fid))
    area = area_mask(region)
    def occupancy(k):
        a = np.zeros(TOTAL, bool)
        a[k] = True
        return a
    clean = occupancy(keys(row["full_clean_xyz"].numpy()))
    observed = occupancy(keys(row["faulty_xyz"].numpy()))
    require(not (observed & ~clean).any(), "FOV cannot add measured points")
    lost = clean & ~observed
    ng = occupancy(keys(row["non_ground_xyz"].numpy())) & lost
    ref = occupancy(gate_keys(row["reference_gate"].numpy())) & ~observed
    selected = gate_keys(row["fine_zyx"].numpy())
    valid = ~observed[selected]
    targets = selected[valid]
    hit = lost[targets]
    inside = area[targets//16] | hit
    common = ref[targets]
    fixed = dict(views=1, clean=int(clean.sum()), observed=int(observed.sum()),
                 missing=int(lost.sum()), missing_ng=int(ng.sum()), eligible=len(targets),
                 covered=int(hit.sum()), covered_ng=int(ng[targets].sum()),
                 measured_inside=int(area[np.flatnonzero(observed)//16].sum()),
                 common_gt=int(ng[ref].sum()), empty_gate=int(not len(targets)))
    # Disjoint types give simple, exact threshold histograms.
    flags = np.stack((hit, inside & ~hit, ~inside, common & ng[targets], common & ~ng[targets]))
    return fixed, torch.from_numpy(valid), torch.from_numpy(flags)


def ratios(stats):
    c = stats
    def pct(a,b):
        return a/b if b else None
    tp, fp, outside = c["hit"], c["inside_fp"], c["outside_fp"]
    measured, lost = c["measured_inside"], c["missing"]
    return dict(scene_iou=pct(c["observed"]+tp,c["clean"]+fp+outside),
                fault_area_iou=pct(measured+tp,measured+lost+fp),
                additions_iou=pct(tp,lost+fp+outside),
                known_gate_iou=pct(c["common_hit"],c["common_gt"]+c["common_fp"]),
                coverage=pct(c["covered"],lost),non_ground_coverage=pct(c["covered_ng"],c["missing_ng"]),
                precision=pct(tp,tp+fp+outside),recall=pct(tp,lost),counts=dict(c))


NAMES = ("hit","inside_fp","outside_fp","common_hit","common_fp")


def count(fixed, flags, chosen):
    return {**fixed, **{k:int(a[chosen].sum()) for k,a in zip(NAMES,flags)}}


def calibrate(hist, totals):
    cumulative = np.cumsum(hist[:,::-1],axis=1)[:,::-1]
    obs = totals["measured_inside"]
    iou = (cumulative[0]+obs)/(obs+totals["missing"]+cumulative[1])
    # Thresholds 0.001 to 1.000 inclusive. Keep ties closest to 0.5.
    best = np.flatnonzero(iou[1:] == iou[1:].max()) + 1
    return int(best[np.argmin(abs(best-500))])


@torch.no_grad()
def inference(rows, net, decoder, fast, alpha, opt, device, losses):
    if not any(len(r["fine_zyx"]) for r in rows):
        return [(np.empty(0,np.float32),np.empty(0,bool)) for _ in rows], (0.,0.,0,0)
    # This call computes optional clean targets for validation loss only.
    inputs = [{k:r[k] for k in ("frame_id","faulty_xyz","filtered_radar","fine_zyx","fault_p")}
              for r in rows]
    if losses:
        for i,r in enumerate(rows):
            inputs[i]["radar_target_xyz"] = r["radar_target_xyz"]
    sizes = [len(r["fine_zyx"]) for r in rows]
    fine, parents, target, _, faulty, present, radar, labels, observed = fast.prepare_fine_batch(
        inputs,decoder,device,losses)
    intermediate = [] if losses else None
    with paired_noise(rows):
        x0 = core._sample(net, parents, faulty, present, radar, alpha,
            [r["frame_id"] for r in rows], steps=4, seed=opt.seed, gradient_steps=0,
            prediction_type="x0", x0_clip=opt.x0_clip, site_counts=sizes,
            scene_maps=fast.scene_maps(inputs,device), intermediate_x0=intermediate)
    latent = net.latent_expander(x0)
    decoded = core.decode_codes(decoder,parents,latent)
    logits = decoded.logits if decoded.coordinates is fine else core.gather_logits(
        decoded.coordinates,decoded.logits,fine)
    require(torch.isfinite(logits).all().item(),"Nonfinite R2 prediction")
    detail = (0.,0.,0,0)
    if losses:
        mse = core._per_step_mse(net,intermediate,latent,target).mean()
        valid = ~observed
        wbce = core._occupancy_bce(logits[valid],labels[valid],opt.occupied_weight,"sum")
        detail = float(mse)*len(fine),float(wbce),len(fine),int(valid.sum())
    probs = logits.sigmoid().cpu().numpy()
    allowed = (~observed).cpu().numpy()
    bounds = np.cumsum(sizes)[:-1]
    if isinstance(getattr(net, "intensity_head", None), torch.nn.Module):
        from vod_wide.intensity import infer
        infer(rows, net, x0, fine, sizes, losses, observed, labels, device)
    if hasattr(net, "point_offset_head"):
        offsets = net.point_offset_head(x0)
        require(torch.isfinite(offsets).all().item(), "Nonfinite point offsets")
        if losses:
            from vod_wide.loss_trials import targets
            positive = ~observed & labels.bool()
            expected = targets(rows, fine[positive], device)
            error = torch.nn.functional.smooth_l1_loss(
                offsets[positive], expected, beta=.2, reduction="none")
            for r, values in zip(rows, error.split([len(r["offset_hits"]) for r in rows])):
                r["offset_stats"] = (float(values.sum()), values.numel())
        for r, values in zip(rows, np.split(offsets.cpu().numpy(), bounds)):
            r["predicted_offsets"] = values
    return list(zip(np.split(probs,bounds), np.split(allowed,bounds))), detail


def safe_inference(rows,*args):
    try:
        return inference(rows,*args)
    except torch.cuda.OutOfMemoryError:
        if len(rows) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(rows)//2
    a,x = safe_inference(rows[:mid],*args)
    b,y = safe_inference(rows[mid:],*args)
    return a+b, np.add(x,y)


def evaluate(loader, net, decoder, fast, alpha, opt, device, *, sweep=False, selected=None, out=None):
    split = loader.dataset.split
    require(not sweep or split=="val", "Calibration is validation only")
    cuts = {"fixed":500}
    if selected is not None:
        cuts.update(original=535, validation_selected=selected)
    net.eval()
    totals = defaultdict(Counter)
    details = []
    loss = np.zeros(4)
    if sweep:
        hist = np.zeros((5,1001),np.int64)
    for rows in tqdm(loader,desc="EMA "+split, unit="batch"):
        predictions, batch_loss = safe_inference(rows,net,decoder,fast,alpha,opt,device,split=="val")
        loss += batch_loss
        for row,(p,allowed) in zip(rows,predictions):
            fixed, valid, flags = row["labels"]
            require(np.array_equal(allowed,valid.numpy()), "Measured-site mask differs from cache")
            flags = flags.numpy()
            bins = np.searchsorted(CUT_GRID,p[allowed],side="right")-1
            if sweep:
                for i,a in enumerate(flags):
                    hist[i] += np.bincount(bins[a],minlength=1001)
            for name,cut in cuts.items():
                counts = count(fixed,flags,bins>=cut)
                totals[name].update(counts)
                if out is not None:
                    details.append(dict(frame=row["frame_id"], side=("front","rear")[int(row["frame_id"])%2],
                                        fault=row["fault_kind"],policy=name,cutoff=cut/1000,**counts))
    summary = {}
    for name,cut in cuts.items():
        require(totals[name]["views"] == len(loader.dataset),"Incomplete validation/test split")
        summary[name] = dict(threshold=cut/1000,**ratios(totals[name]))
    if loss[2]:
        summary.update(x0_mse=float(loss[0]/loss[2]),wbce=float(loss[1]/max(loss[3],1)))
    if sweep:
        idx = calibrate(hist,totals["fixed"])
        stats = dict(totals["fixed"])
        stats.update({k:int(a[idx:].sum()) for k,a in zip(NAMES,hist)})
        summary["best_grid"] = dict(threshold=idx/1000,**ratios(stats))
    if out is not None:
        write_csv(out/"test_views.csv",details)
    return summary


CUT_GRID = (np.arange(1001)/1000).astype(np.float32)
