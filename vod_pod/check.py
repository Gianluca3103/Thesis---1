"""Exercise both CUDA sparse libraries on the actual R2 grid without any VoD data."""
import time
import torch
import MinkowskiEngine
import spconv.pytorch
import xgboost

from HDD_Model.train import new_denoiser
from models.radar_lidar_stage2.fine_grid_latent import FineVoxelEncoder
from vod_wide.run import grid_check


def main():
    grid_check()
    if (torch.__version__.split("+")[0]!="2.9.1" or torch.version.cuda!="12.8"
            or torch.cuda.get_device_capability()!=(12,0) or xgboost.__version__!="3.1.3"):
        raise RuntimeError("Expected an sm_120 GPU and the pinned CUDA 12.8 environment")
    print(torch.cuda.get_device_name(0), torch.__version__, "XGBoost", xgboost.__version__)
    torch.manual_seed(3103)
    coords = torch.cartesian_prod(torch.arange(1),torch.arange(32),torch.arange(24),
                                  torch.arange(8)).int().cuda()
    coder = FineVoxelEncoder(1).cuda().eval()
    with torch.no_grad():
        encoded = coder(coords,torch.ones((len(coords),1),device="cuda"))
        if encoded.F.shape!=(len(coords),256) or not torch.isfinite(encoded.F).all():
            raise RuntimeError("MinkowskiEngine check failed")
    net = new_denoiser(torch.device("cuda"))
    features = torch.randn((len(coords),64),device="cuda",requires_grad=True)
    opt = torch.optim.AdamW(net.parameters(),lr=1.e-4)
    for step in range(13):
        if step==3:
            torch.cuda.synchronize()
            started = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        features.grad = None
        pred = net.forward_sites(coords,features,1)
        loss = pred.square().mean()
        loss.backward()
        if (pred.shape != (len(coords),128) or not torch.isfinite(loss) or
                not torch.isfinite(features.grad).all() or not features.grad.abs().max().item()):
            raise RuntimeError("Invalid SpConv forward/backward pass")
        opt.step()
    torch.cuda.synchronize()
    ms = (time.perf_counter()-started)*100
    print(f"Synthetic CUDA checks passed | native LiDAR encoder | {len(coords)} active sites | "
          f"SpConv backbone only {ms:.2f} ms/update (10 timed). Full model timed separately.")


if __name__ == "__main__":
    main()
