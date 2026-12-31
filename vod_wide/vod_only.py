"""Private import overlay for the pinned R2 source. No AURA SDK needed for VoD."""
from pathlib import Path
import shutil
import sys


def stage(model, dest):
    src = model/"HDD_Model"
    out = dest/"HDD_Model"
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.ckpt", "*.pth"))
    file = out/"build_cache.py"
    lines = file.read_text(encoding="utf-8").splitlines(True)
    # These imports are only used by the raw AURA reader. Keep every VoD geometry
    # function unchanged. The overlay is private and is never used to read AURA.
    imports = [s for s in lines if s.startswith(("from fzi_aura ", "from fzi_aura."))]
    if len(imports) != 3:
        raise ValueError("Unexpected pinned HDD_Model/build_cache.py")
    file.write_text("".join(s for s in lines if s not in imports),encoding="utf-8")


if __name__ == "__main__":
    stage(*map(Path,sys.argv[1:]))
