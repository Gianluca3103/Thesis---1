"""Download two VoD releases without importing torch or executing checkpoint code."""
import argparse
import hashlib
import json
import os
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile

FILES = {
    # https://github.com/MalazTamim/vod-3d-detection (MMDetection3D)
    "ppl_epoch_40.pth": ("1AOiK1jD1cvKn36wFl7ZmdE7RhtsXt3Al", 58138109,
                         "2a58ad0a192108dee33fa83507c64d0c52c31d04843386e30fb6a68112baa8fa"),
    # https://github.com/icdm-adteam/SVEFusion
    "svefusion_vod.pth": ("1xDiKM1mK2GlADhmk82ljXzgKOpXhFGfr", 282609944,
                           "7c3af07db0ec5db3848ade089131f481e57358f813d204f37706296003b25732"),
}


class Confirmation(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == "input" and d.get("type") == "hidden" and "name" in d:
            if d["name"] in ("id", "export", "confirm", "uuid", "at"):
                self.fields[d["name"]] = d.get("value", "")


def verify(path, size, expected):
    if path.stat().st_size != size:
        raise ValueError(f"{path} has unexpected size")
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            sha.update(block)
    if sha.hexdigest() != expected:
        raise ValueError(f"{path} failed SHA-256 verification")
    with ZipFile(path) as z:
        if z.testzip() or not any(k.endswith("/data.pkl") for k in z.namelist()):
            raise ValueError(f"{path} failed archive checks")


def fetch(file_id, tmp, size):
    params = {"id": file_id, "export": "download", "confirm": "t"}
    for _ in range(2):
        url = "https://drive.usercontent.google.com/download?" + urlencode(params)
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
            if "text/html" in r.headers.get("Content-Type", ""):
                form = Confirmation()
                form.feed(r.read(1048576).decode("utf-8", "replace"))
                if form.fields.get("id") != file_id:
                    raise RuntimeError("Drive did not offer the requested file. Check download quota.")
                params.update(form.fields)
                continue
            with tmp.open("wb") as stream:
                for block in iter(lambda: r.read(1048576), b""):
                    stream.write(block)
                    if stream.tell() > size:
                        raise ValueError("File exceeds the expected size")
            return
    raise RuntimeError("Google Drive confirmation failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, (file_id, size, digest) in FILES.items():
        dest = args.folder / name
        if dest.exists() or args.verify_only:
            verify(dest, size, digest)
        else:
            tmp = dest.with_suffix(f".{os.getpid()}.part")
            try:
                for attempt in range(3):
                    try:
                        print("Downloading", name, flush=True)
                        fetch(file_id, tmp, size)
                        verify(tmp, size, digest)
                        break
                    except (OSError, RuntimeError, ValueError):
                        if attempt == 2:
                            raise
                        time.sleep(3 * (attempt + 1))
                tmp.replace(dest)
            finally:
                if tmp.exists():
                    tmp.unlink()
        manifest[name] = dict(bytes=size, sha256=digest, url=f"https://drive.google.com/file/d/{file_id}/view")
        print("Verified", dest, flush=True)
    if not args.verify_only:
        (args.folder / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
