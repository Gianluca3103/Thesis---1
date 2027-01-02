"""Private R1 overlay for the RunPod WBCE experiment.

Keep the hashed VoD trainer and experiment files for existing R2 runs intact.
The pinned backbone implements R1 including zero-width direct radar tensors.
"""
from pathlib import Path
import shutil
import sys

from vod_wide.stage import rewrite


def settings(source):
    from vod_wide.narrow import settings as original
    args = original(source)
    if args.scene_context != "R2":
        raise ValueError("Expected the five-sweep R2 source")
    args.scene_context = "R1"
    return args


def reference(baseline):
    """Only these five architecture fields may differ in compare_baseline."""
    spec = baseline["training"]
    expected = dict(ablation="Context_R2", scene_context="R2", presence="radar_nonzero",
                    radar_adapter_widths=[64, 64], input_channels=277)
    if any(spec[k] != v for k, v in expected.items()):
        raise ValueError("Expected the original R2 direct radar adapters and presence flag")
    return dict(baseline, training=dict(spec, ablation="Context_R1", scene_context="R1",
                presence="none", radar_adapter_widths=[], input_channels=148))


def stage(dest):
    # The same private imports are used by benchmark subprocesses, training,
    # EMA validation, and official export. Never rewrite a shared source file.
    src = Path(__file__).resolve().parents[1]
    for package in ("vod_a", "vod_wide"):
        folder = dest/package
        folder.mkdir()
        for file in (src/package).glob("*.py"):
            shutil.copyfile(file, folder/file.name)
    rewrite(dest, "vod_wide/unified.py", [
        ("from .narrow import settings", "from vod_pod.context import settings"),
        ('    extra = {}', '''    require(variant == "wbce", "RunPod R1 requires WBCE")
    from vod_pod import context
    from aura_fog import radius_model
    extra = dict(scene_context="R1", direct_radar=False, input_channels=148,
                 context_code=sha(context.__file__), fusion_code=sha(radius_model.__file__))'''),
        ("Official L4 unified R2", "Official L4 WBCE R1"),
        ("Scoring fog, epoch 26 and unified R2.", "Scoring fog, original non-ground epoch 26 and WBCE R1."),
        # The private transfer includes the older ground-suppressed epoch 26,
        # not Ubuntu's WBCE A epoch 19. Report gains against measured L4.
        ('and r["policy"]=="epoch26"', 'and r["policy"]=="measured"'),
        ('    print("Results",out/"comparison.csv")',
         '    print("IoU deltas vs measured L4. unified_* = WBCE R1. epoch26 = old non-ground R2.")\n'
         '    print("Results",out/"comparison.csv")'),
    ])
    rewrite(dest, "vod_a/train.py", [
        ("input_channels=277", "input_channels=148"),
        ("        compare_baseline(identity,args.baseline)", '''        from vod_pod.context import reference
        compare_baseline(identity, reference(args.baseline))'''),
        ("    net = ProbabilityR2(base)", '''    require(trial == "wbce" and conditioner.radar_context == "R1"
            and args.include_ground and (sweeps, radius) == (5, 1.6), "Unexpected R1 setup")
    net = ProbabilityR2(base)
    require(net.net.fusion.input.in_features == 148, "Unexpected R1 + XGB input width")'''),
        ("VoD R2 | R2 from scratch", "VoD R1 | multiscale radar only + LiDAR context"),
        ("VoD R2 train", "VoD R1 train"),
        ("VoD R2 epoch", "VoD R1 epoch"),
        ("Selected R2 occupancy", "Selected R1 occupancy"),
    ])


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
