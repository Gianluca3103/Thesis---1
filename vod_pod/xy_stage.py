"""Private R1 overlay: add a horizontal-only fourth level after the coarse encoder."""
from pathlib import Path
import shutil
import sys

BACKBONE = "models/radar_lidar_stage2/benchmark_backbones.py"


def stage(model, dest):
    from vod_pod.context import stage as r1
    from vod_wide.stage import rewrite
    r1(dest)
    shutil.copytree(model/"models", dest/"models", ignore=shutil.ignore_patterns(
        "__pycache__", "*.pth", "*.ckpt", "*.pyc"))
    rewrite(dest, "HDD_Model/train.py", [
        ("            model.fusion.use_context_only()", """            model.fusion.use_context_only()
            from vod_pod.xy_block import HorizontalLevel
            model.xy_level = HorizontalLevel().to(device)""")])
    rewrite(dest, BACKBONE, [
        ("            skips.append(sparse)", """            if level == 2 and hasattr(self, "xy_level"):
                sparse = self.xy_level(sparse)
            skips.append(sparse)""")])
    rewrite(dest,"vod_a/train.py",[
        ('    net = ProbabilityR2(base)', '''    require(hasattr(base, "xy_level"), "Missing horizontal R1 level")
    identity["training"].update(xy_stride_zyx=[1,2,2], xy_width=512)
    net = ProbabilityR2(base)''')])
    rewrite(dest,"vod_wide/unified.py",[
        ('    fixed(out/"experiment.json",', '''    from vod_pod import xy_block
    extra.update(scene_context="R1", direct_radar=False, input_channels=148,
                 xy_stride_zyx=[1,2,2], xy_width=512, xy_code=sha(xy_block.__file__),
                 backbone=sha(Path(__file__).parents[1]/"models/radar_lidar_stage2/benchmark_backbones.py"))
    fixed(out/"experiment.json",'''),
        ("Official L4 WBCE R1","Official L4 WBCE R1 XY")])
    for name in (BACKBONE,"HDD_Model/train.py","vod_a/train.py","vod_wide/unified.py"):
        compile((dest/name).read_text(encoding="utf-8"),name,"exec")


if __name__=="__main__":
    stage(*map(Path,sys.argv[1:]))
