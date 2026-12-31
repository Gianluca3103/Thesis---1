"""One forward/backward pass on clean training data. No checkpoints or updates."""
from pathlib import Path
import logging
import sys
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, model_fn_decorator
from pcdet.utils import common_utils

common_utils.set_random_seed(666)
cfg_from_yaml_file(sys.argv[1], cfg)
dataset, loader, _ = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
    root_path=Path(cfg.DATA_CONFIG.DATA_PATH), batch_size=int(sys.argv[2]),
    dist=False, workers=0, logger=logging.getLogger("smoke"), training=True)
assert len(dataset) == 5139
assert [x["point_cloud"]["lidar_idx"] for x in dataset.kitti_infos] == dataset.sample_id_list
model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset).cuda().train()
batch = next(iter(loader))
loss = model_fn_decorator()(model, batch).loss
if not torch.isfinite(loss):
    raise FloatingPointError(f"Bad first loss {loss}")
loss.backward()
norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
if not norm.item() > 0:
    raise RuntimeError("No learning signal")
print(f"{sys.argv[1]} smoke passed, loss {loss.item():.4f}, gradient norm {norm.item():.4f}")
