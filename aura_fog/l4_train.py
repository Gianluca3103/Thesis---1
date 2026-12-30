"""Fit matched R2 models on the same AEVA L4 cohort, one radar history at a time."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from .experiment_b_data import SCALE
from .experiment_b_eval import describe
from .l4_encoders import settings
from .l4_pairs import HISTORIES, RADIUS, SHAPE
from .r2_compare import gate_keys, read
from .r2_metrics import GRID, require
from .train_experiment_b import main as train, xyz


def sites_from(flat):
    return np.stack(np.unravel_index(flat, SHAPE), axis=1).astype("i4")


def localized(sites, scores, cutoff):
    probs = scores[GRID.tile(gate_keys(sites))]
    return np.floor(probs.astype(float)*SCALE) >= cutoff, probs


def additional_counts(observed, clean, ng, wide, common):
    # All predictions are inside the common raw 20-sweep 0.8 m support.
    # This denominator cannot improve by merely closing a gate.
    wide_keys = gate_keys(wide)
    target = np.setdiff1d(clean, observed, assume_unique=True)
    target_ng = np.setdiff1d(ng, observed, assume_unique=True)
    return dict(wide_eligible=int((~np.isin(wide_keys,observed)).sum()),
                wide_covered=int(np.isin(wide_keys,target).sum()),
                wide_covered_ng=int(np.isin(wide_keys,target_ng).sum()),
                common_ng=int(np.isin(gate_keys(common),target_ng).sum()))


class L4Rows(torch.utils.data.Dataset):
    def __init__(self, fog, cache, split):
        self.split = split
        self.fog = fog
        self.rows = read(cache/"views.json")[split]
        info = read(cache/"ready.json")
        spec = info["plan"]
        self.n = spec["radar_sweeps"]
        self.label = f"L4 radar{self.n}"
        require(self.n in HISTORIES and spec["level"]==4 and spec["radius_m"]==RADIUS,
                "Expected L4 narrow support")
        self.folder = cache.parent.parent/"frames"/split
        self.cutoff = info["cutoff"]
        self.p = np.load(cache/(split+".npy"), mmap_mode="r", allow_pickle=False)
        require(self.p.shape==(len(self.rows), GRID.size), "Invalid probability matrix")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        split, fid, _, level = self.rows[i]
        require(split==self.split and level==4, "Wrong AEVA split or severity")
        with np.load(self.folder/(fid+".npz"), allow_pickle=False) as data:
            occupied = np.unpackbits(data["observed"])
            observed = np.flatnonzero(occupied)
            flat = np.flatnonzero(np.unpackbits(data[f"narrow{self.n}"]))
            if self.n == 5:
                radar = data["radar5"]
            else:
                with np.load(self.fog/"inputs"/split/(fid+".npz"), allow_pickle=False) as original:
                    radar = original["radar"]
            if split != "train":
                wide = sites_from(np.flatnonzero(np.unpackbits(data[f"wide{self.n}"])))
                common = flat if self.n==20 else np.flatnonzero(np.unpackbits(data["narrow20"]))
        scores = self.p[i]
        sites = sites_from(flat)
        keep, probs = localized(sites, scores, self.cutoff)
        if not len(observed) or not len(radar) or not np.any(~occupied[gate_keys(sites[keep])].astype(bool)):
            keep[:] = False
        sites = sites[keep]
        row = dict(frame_id=fid, faulty_xyz=xyz(observed), filtered_radar=torch.from_numpy(radar),
                   fine_zyx=torch.from_numpy(sites), fault_p=torch.from_numpy(probs[keep]))
        # Labels below never determine the R2 inputs or the XGBoost decisions.
        with np.load(self.fog/"ground_truth"/split/(fid+".npz"), allow_pickle=False) as truth:
            clean, ng = truth["clean"], truth["non_ground"]
        if split != "test":
            row["radar_target_xyz"] = xyz(ng)
        if split == "train":
            row["full_clean_xyz"] = xyz(clean)
        else:
            order = np.searchsorted(common, flat[keep])
            require(np.array_equal(common[order],flat[keep]), "Gate outside common reference")
            row.update(level=4, wide_size=len(common), noise_index=torch.from_numpy(order))
            labels = describe(observed, clean, ng, sites)
            wide = wide[localized(wide,scores,self.cutoff)[0]]
            if not len(observed) or not len(radar):
                wide = wide[:0]
            labels[0].update(additional_counts(observed,clean,ng,wide,sites_from(common)))
            labels[0].update(empty_radar=int(not len(radar)), empty_lidar=int(not len(observed)))
            row["labels"] = labels
        return row


if __name__ == "__main__":
    root, fog, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    require(n in HISTORIES, "Unsupported history")
    arm = root/f"radar{n}"
    spec = read(arm/"prepared/ready.json")["plan"]
    require(spec["radar_sweeps"]==n, "Wrong radar history for this arm")
    train(SimpleNamespace(cache=arm/"prepared", out=arm/"models/spconv", work=root, fog=fog,
                          workers=int(sys.argv[4]), sites=int(sys.argv[5]), settings=settings(root,n),
                          label=f"L4 radar{n}", storage=f"aeva_L4_radar{n}_0p8", dataset=L4Rows))
