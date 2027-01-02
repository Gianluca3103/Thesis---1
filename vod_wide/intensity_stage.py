"""Stage a private pinned VoD trainer. Never alter earlier training or cache files."""
from pathlib import Path
import shutil
import sys

from vod_pod import context
from .stage import rewrite


def scalar_auxiliary(model, dest):
    # Reuse the pinned optimizer's auxiliary accumulation, microbatch positive
    # count and OOM fallback. This private version has no coordinate regression.
    shutil.copytree(model/"scripts",dest/"scripts",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    (dest/"scripts/__init__.py").touch()
    path = dest/"scripts/train_stage2_minkowski_completion.py"
    src = path.read_text(encoding="utf-8")
    begin = src.index("    if point_offset_weight:\n        offset_loss = mse.new_zeros")
    end = src.index("    if intermediate is not None:",begin)
    src = src[:begin]+'''    if point_offset_weight:
        from vod_wide.intensity import loss as intensity_loss
        aux = intensity_loss(model, x0, rows, fine, allowed & clean_at_gate, device, batch_counts)
        detail = dict(detail or {}, point_offset_loss=aux)
'''+src[end:]
    start = src.index("def _losses(")
    stop = src.index("    return result\n",src.index('result["point_offset_loss"] = offset_total / frames'))
    train = src[start:stop]
    guard = "if (occupancy_only or not generated_bce or diagnostics or point_offset_weight\n"
    if train.count(guard)!=1:
        raise ValueError("Unexpected connected loss guard")
    train = train.replace(guard, "if (occupancy_only or not generated_bce or diagnostics\n"
        "                or (point_offset_weight and not hasattr(model, 'intensity_head'))\n")
    train = train.replace("point_offset_weight","intensity_weight").replace("point_offset_loss","intensity_loss")
    code = src[:start]+train+src[stop:]
    compile(code,str(path),"exec")
    path.write_text(code,encoding="utf-8")


def stage(model,dest,arm):
    if arm not in ("r1_wbce","r1_intensity","r2_intensity"):
        raise ValueError(arm)
    r1 = arm.startswith("r1")
    if r1:
        context.stage(dest)
    else:
        for package in ("vod_a","vod_wide"):
            folder = dest/package
            folder.mkdir()
            for f in (Path(__file__).resolve().parents[1]/package).glob("*.py"):
                shutil.copyfile(f,folder/f.name)
        rewrite(dest,"vod_wide/unified.py",[
            ('and r["policy"]=="epoch26"', 'and r["policy"]=="measured"')])
    if arm=="r1_wbce":
        return
    scalar_auxiliary(model,dest)
    rewrite(dest,"vod_a/train.py",[
        ("    net.k_recompute = getattr(args,", '''    from vod_wide.intensity import configure
    configure(net, args, opt, identity, device)
    net.k_recompute = getattr(args,'''),
        ('        print(f"EMA @0.5 |', '''        print(f"Intensity | train {stats['intensity_loss']:.6f} | val {scores['intensity_loss']:.6f}"
              f" | val MAE {scores['intensity_mae']:.5f} in sensor units")
        print(f"EMA @0.5 |'''),
        ('    require(math.isfinite(total),', '''    total += opt.intensity_weight * scores["intensity_loss"]
    require(math.isfinite(total),''')])
    rewrite(dest,"vod_wide/dense.py",[
        ('    if return_active:\n        return (*result,', '''    from .intensity import export_pair
    result = export_pair(row, predictions[0], result, threshold)
    if return_active:
        return (*result,''')])
    rewrite(dest,"vod_wide/unified.py",[
        ('    fixed(out/"experiment.json",', f'''    from . import intensity
    extra.update(arm="{arm}", intensity_weight=intensity.WEIGHT, intensity_code=sha(intensity.__file__),
                 normalization=read(intensity.folder()/"scale.json"))
    fixed(out/"experiment.json",'''),
        ('                data[fid+"_fixed"],data[fid+"_4"] = fixed_xyz,tuned',
         '''                data[fid+"_fixed"],data[fid+"_4"] = fixed_xyz[:,:3],tuned[:,:3]
                data[fid+"_fixed_xyzi"],data[fid+"_4_xyzi"] = fixed_xyz,tuned''')])
    for name in ("vod_a/train.py","vod_wide/dense.py","vod_wide/unified.py"):
        compile((dest/name).read_text(encoding="utf-8"),name,"exec")


if __name__=="__main__":
    stage(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
