"""Frozen independent REL on measured or repaired VoD, with unchanged radar."""
import os
from pathlib import Path

from vod_a.release import SEED, append, read, sha

NAMES = ("REL_clean", "REL_L4")


def checkpoints(root):
    clean = Path(os.getenv("REL_CLEAN_WORK", root/"clean_lidar_baselines_v1"))/"REL_independent"
    fog = Path(os.getenv("B_WORK", root/"experiment_B_REL_L4_radar5_v1"))
    seed = int(os.getenv("REL_SEED", SEED))
    return {"REL_clean": clean/"best_map.pth", "REL_L4": fog/"rel"/f"seed{seed}"/"best.pth"}


def validate(name, path, state, src, config, model_hash):
    meta = state["identity"]
    if not 0 < state["epoch"] <= meta["epochs"] or meta["config"] != sha(config):
        raise ValueError(f"Unexpected REL epoch or configuration in {path}")
    if name == "REL_clean":
        if (meta["detector"] != "REL_independent" or meta["training"] != "clean"
                or meta["split"] != sha(src/"ids.json") or meta["rel"][1] != model_hash):
            raise ValueError("Expected independent clean REL on the same VoD split")
    elif name == "REL_L4":
        split = path.parents[2]/"split.json"
        groups, ids = read(split), read(src/"ids.json")
        fitting = set(groups["train"])
        tuning = set(groups["tune"])
        if (meta["arm"] != "rel" or meta["training_beta"] != "0.200" or meta["sweeps"] != 5
                or meta["split"] != sha(split) or meta["release"] != sha(src/"release.json")
                or meta["code"]["model.py"] != model_hash or groups["official"] != ids["val"]
                or not fitting or not tuning or fitting & tuning or not (fitting | tuning) <= set(ids["train"])):
            raise ValueError("Expected independent five-sweep L4 REL on the same VoD split")
    else:
        raise ValueError(name)


def paired_dataset(base, measurements):
    class RepairedREL(base):
        def __init__(self, cfg, scans, name, infos):
            super().__init__(cfg, scans, infos, "rel", train=False, beta="clear")

        def get_pc(self, idx):
            if self.training or (self.added is not None and self.beta != "0.200"):
                raise ValueError("REL repairs are restricted to official L4 inference")
            lidar, radar = measurements(self.scans, idx, self.beta, False)
            if self.added is not None:
                lidar = append(lidar, self.added[idx])
            return lidar, radar
    return RepairedREL


def frozen_loader(name, path, src, shared):
    import torch
    from vod_rel import model, train
    from vod_rel.protocol import measurements

    def load(det, cfg, empty):
        state = torch.load(path, map_location="cpu", weights_only=True)
        validate(name, path, state, src, shared/"L4DR.yaml", sha(model.__file__))
        cls = paired_dataset(train.FogDataset, measurements)
        network = train.REL(cfg, cls(cfg, empty.scans, name, [])).cuda()
        network.load_state_dict(state["model"], strict=True)
        print(f"Frozen independent {name} | detector epoch {state['epoch']} | {path}")
        return network, path, cls
    return load
