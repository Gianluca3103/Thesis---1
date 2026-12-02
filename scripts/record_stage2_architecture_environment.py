"""Lock the professor benchmark's runtime and source revisions."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys

import torch


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--source-revision", help="Pinned downloaded source revision")
    parser.add_argument("--pointops", type=Path, required=True)
    args = parser.parse_args()
    record = {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "minkowski_engine": _version("MinkowskiEngine"),
        "spconv_cu120": _version("spconv-cu120"),
        "mamba_ssm": _version("mamba-ssm"),
        "causal_conv1d": _version("causal-conv1d"),
        "benchmark_git_revision": (args.source_revision or _revision(args.repository)),
        "pointops_git_revision": _revision(args.pointops),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and json.loads(args.output.read_text()) != record:
        raise ValueError(f"Benchmark environment changed: {args.output}")
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Locked benchmark environment: {args.output}")


if __name__ == "__main__":
    main()
