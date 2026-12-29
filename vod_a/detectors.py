"""Run in the existing SVEFusion Python environment (separate from Stage II)."""
import contextlib
from copy import deepcopy
import os
from pathlib import Path
import pickle
import sys

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
import yaml
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.datasets.vod.vod_dataset import VodDataset
from detector import empty_annotations
import experiment as trainer
from common import atomic

from .release import (CLASSES, EVAL, FILES, SEED, Scans, append, read, read_repairs,
                      sha, write)
from .scores import NAMES, ap, report


def config(upstream, out, scans, name):
    cfgs = upstream/"tools/cfgs"
    spec = yaml.safe_load((cfgs/"VoD_models"/(name+".yaml")).read_text())
    if spec["CLASS_NAMES"] != list(CLASSES):
        raise ValueError(f"Unexpected class order {name}")
    data = spec["DATA_CONFIG"]
    data["_BASE_CONFIG_"] = str(cfgs/"dataset_configs"/("LiDAR_VoD.yaml" if name=="PP_lidar" else "Vod_fusion.yaml"))
    data.update(DATA_PATH=str(scans.vod/"lidar"), DATA_SPLIT={"train":"train","test":"val"},
                VOD_EVA=False, LIDAR_CALIB_ROOT=str(scans.lidar/"calib"), RADAR_CALIB_ROOT=str(scans.rc))
    data["DATA_AUGMENTOR"]["DISABLE_AUG_LIST"] = ["placeholder","gt_sampling"]
    path = out/(name+".yaml")
    path.write_text(yaml.safe_dump(spec,sort_keys=False))
    return cfg_from_yaml_file(str(path), EasyDict())


def guard_empty_radar(data_dict):
    # The upstream 2048-point sampler would otherwise loop forever on zero points.
    if "radar_points" in data_dict and len(data_dict["radar_points"])==0:
        data_dict["radar_points"] = np.array([[.1,0.,-2.9,0.,0.,0.,0.]],dtype=np.float32)
        print("Empty radar after detector crop, sentinel",data_dict["frame_id"],flush=True)
    return data_dict


class VoD(VodDataset):
    def include_vod_data(self, mode):
        pass  # No external info pickle. Build annotations from the original split.

    def __init__(self, cfg, scans, name, infos, train=False):
        self.name, self.scans = name, scans
        self.added = None
        self.beta = "clear"
        super().__init__(deepcopy(cfg.DATA_CONFIG),list(CLASSES),training=train)
        self.vod_infos = infos if train else [{k:v for k,v in x.items() if k!="annos"} for x in infos]
        if name!="PP_lidar":
            queue = self.data_processor.data_processor_queue
            if cfg.DATA_CONFIG.DATA_PROCESSOR[0].NAME!="mask_points_and_boxes_outside_range":
                raise ValueError("Unexpected fusion preprocessing order")
            queue.insert(1,guard_empty_radar)

    def get_image_shape(self, idx):
        for suffix in (".jpg",".png"):
            p = self.scans.lidar/"image_2"/(idx+suffix)
            if p.exists():
                with Image.open(p) as im:
                    return np.array([im.height,im.width],dtype=np.int32)
        raise FileNotFoundError(f"Missing image shape {idx} in {self.scans.lidar}/image_2")

    def get_pc(self, idx):
        if self.training and (self.beta!="clear" or self.added is not None):
            raise RuntimeError("Clean training cannot read fog or repairs")
        lidar = self.scans.scan(idx,self.beta)
        if self.added is not None:
            lidar = append(lidar,self.added[idx])
        if self.name=="PP_lidar":
            return lidar
        radar = self.scans.radar5(idx)
        radar = (radar-[0,0,0,-13.,-3.,-.1,0])/[1,1,1,14.,8.,6.,1]
        return lidar,radar

    def __getitem__(self, i):
        if not self.training:
            np.random.seed(SEED+int(self.vod_infos[i]["point_cloud"]["lidar_idx"]))
        sample = super().__getitem__(i)
        if not self.training:
            # L4DR computes point diagnostics even at inference. Never supply real boxes.
            sample["gt_boxes"] = np.zeros((1,8),dtype=np.float32)
        return sample


def annotations(dataset, frames, split, out, workers):
    path = out/(split+"_infos.pkl")
    if not path.exists():
        a,b = [],[]
        for fid in frames:
            label = dataset.scans.lidar/"label_2"/(fid+".txt")
            (a if label.read_text().strip() else b).append(fid)
        print(f"Reading {len(frames)} original VoD {split} annotations")
        with (out/"infos.log").open("a") as log, contextlib.redirect_stdout(log):
            infos = dataset.get_infos(max(workers,1), True, False, a)
            if b:
                missing = dataset.get_infos(max(workers,1), False, False, b)
                for x in missing:
                    x["annos"] = empty_annotations()
                infos.extend(missing)
        by_id = {x["point_cloud"]["lidar_idx"]:x for x in infos}
        atomic(path,lambda f:pickle.dump([by_id[fid] for fid in frames],f))
    with path.open("rb") as f:
        infos = pickle.load(f)
    if [x["point_cloud"]["lidar_idx"] for x in infos]!=frames:
        raise ValueError("Info order differs from VoD split")
    return infos


def epoch_step(model, optimizer, cfg, batch, step, scheduler, epoch):
    optimizer.zero_grad()
    scheduler.step(step,epoch-1)
    optimizer.lr,optimizer.mom = float(optimizer.lr),float(optimizer.mom)
    loss,_,_ = trainer.model_fn_decorator()(model,batch)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss {batch['frame_id']}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.OPTIMIZATION.GRAD_NORM_CLIP,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def train_clean(cfg, dataset, out, workers, batch_size, smoke=False):
    name = dataset.name
    if name not in NAMES[:2] or not dataset.training:
        raise ValueError("Training requires a clean detector")
    trainer.set_random_seed(SEED)
    model = trainer.training_model(cfg,dataset,"fp32")
    opt = trainer.build_optimizer(model,cfg.OPTIMIZATION)
    batches = trainer.loader(dataset,batch_size,workers,shuffle=True,seed=SEED)
    epochs = int(cfg.OPTIMIZATION.NUM_EPOCHS)
    sched,_ = trainer.build_scheduler(opt,len(batches),epochs,-1,cfg.OPTIMIZATION)
    path = out/(name+"-clean.pth")
    info = dict(training="clean",detector=name,split=sha(out/"ids.json"),config=sha(out/(name+".yaml")),
                epochs=epochs,batch=batch_size,seed=SEED,version=sha(Path(__file__)))
    completed = 0
    if path.exists() and not smoke:
        last = torch.load(path,map_location="cpu",weights_only=True)
        if last["identity"]!=info:
            raise ValueError(f"Resume identity mismatch at {path}")
        completed = last["epoch"]
        model.load_state_dict(last["model"],strict=True)
        opt.load_state_dict(last["optimizer"])
        del last
    print(name,"clean FP32",completed,"/",epochs,"epochs",len(dataset),"train frames")
    model.train()
    for epoch in range(completed+1,epochs+1):
        trainer.set_random_seed(SEED+epoch)
        batches.generator.manual_seed(SEED+epoch)
        total = 0.
        for i,b in enumerate(tqdm(batches,desc=f"{name} clean {epoch:02d}",disable=smoke)):
            total += epoch_step(model,opt,cfg,b,(epoch-1)*len(batches)+i,sched,epoch)
            if smoke:
                print(name,"smoke training loss",total)
                return model
        saved = dict(epoch=epoch,identity=info,model=model.state_dict(),optimizer=opt.state_dict())
        atomic(path,lambda f:torch.save(saved,f))
        print(f"{name} | clean epoch {epoch} loss {total/len(batches):.5f}")
    return model


def official(cfg, dataset, scans):
    name = "VoD_KITTI.pth"
    path = Path(scans.files[name])
    if sha(path)!=FILES[name][1]:
        raise ValueError("Refusing to load an unverified L4DR release")
    model = trainer.training_model(cfg,dataset,"fp32")
    # Legacy upstream checkpoint includes Python/NumPy objects. Pin its complete digest first.
    weights = torch.load(path,map_location="cpu",weights_only=False)["model_state"]
    model.load_state_dict(weights,strict=True)
    return model


def run(name, action, out, upstream, scans, workers, batch):
    cfg = config(upstream,out,scans,name)
    ids = read(out/"ids.json")
    smoke = action=="smoke"
    empty = VoD(cfg,scans,name,[])
    if name!="L4DR" or smoke:
        training = annotations(empty,ids["train"],"train",out,workers)
    if name!="L4DR":
        train = VoD(cfg,scans,name,training,True)
        model = train_clean(cfg,train,out,workers,batch,smoke)
        ckpt = out/(name+"-clean.pth")
    else:
        model = official(cfg,empty,scans)
        ckpt = Path(scans.files["VoD_KITTI.pth"])
    model.eval().requires_grad_(False)
    if smoke:
        probe = VoD(cfg,scans,name,training[:2])
        probe.beta = "0.030"
        pred,_ = trainer.predict(model,probe,0,1)
        ap([v["annos"] for v in training[:2]],pred)
        print(name,"training-frame smoke inference and evaluator passed")
        return
    signature = sha(ckpt)
    frames = ids["val"]
    infos = annotations(empty,frames,"val",out,workers)
    gt = [v["annos"] for v in infos]
    dataset = VoD(cfg,scans,name,infos)
    for i,beta in enumerate(EVAL):
        dataset.beta = beta
        for arm in ("raw","repaired"):
            result = out/"scores"/f"{name}-{i}-{arm}.json"
            identity = dict(detector=name,beta=beta,arm=arm,checkpoint=signature,frames=len(frames),
                            code=sha(Path(__file__)), scoring=sha(Path(__file__).with_name("scores.py")),
                            ids=sha(out/"ids.json"), repairs=sha(out/"repairs/policy.json"))
            if result.exists() and all(read(result).get(k)==v for k,v in identity.items()):
                print("Reusing", result)
                continue
            dataset.added = read_repairs(out,frames,i) if arm=="repaired" else None
            trainer.set_random_seed(SEED)
            print(f"{name} {beta} {arm} | {len(frames)} frames")
            pred,stats = trainer.predict(model,dataset,workers,1)
            scores = ap(gt,pred)
            print("KITTI 3D AP_R40 Moderate",scores["R40_moderate"])
            write(result,dict(**identity,AP_3d=scores,resources=stats))


if __name__=="__main__":
    action = sys.argv[1]
    root = Path(os.environ["OUT"])
    if action=="report":
        report(root)
    else:
        if action not in ("smoke","score") or sys.argv[2] not in NAMES:
            raise SystemExit("Expected smoke/score and a detector")
        files = read(root/"release.json")
        run(sys.argv[2],action,root,Path(os.environ["DETECTOR"])/"upstream",
            Scans(os.environ["VOD"],files),int(os.getenv("DETECTOR_WORKERS","4")),
            int(os.getenv("DETECTOR_BATCH","8")))
