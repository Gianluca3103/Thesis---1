"""An SSD index view with disjoint original recording IDs for AURA.

Keep the sensor data, injected faults and 20-sweep gates byte-for-byte identical.
Only membership and the unique view IDs change. No model scores enter the split.
"""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .audit_cache import SPLITS, csv_rows, read, require
from .shards import write_json
from .train import sha256


def assign(counts):
    """Choose two recordings per holdout, targeting 10% of views per holdout."""
    keys = sorted(counts)
    require(len(keys) >= 5 and min(counts.values()) > 0, "Need at least five nonempty recordings")
    total = sum(counts.values())
    pairs = sorted((abs(10 * (counts[a] + counts[b]) - total), (a, b)) for a, b in combinations(keys, 2))
    best = None
    for gap, val in pairs:
        if best and gap**2 > best[0]:
            break
        for diff, test in pairs:
            if set(val).isdisjoint(test):
                candidate = (gap**2 + diff**2, val, test)
                if best is None or candidate < best:
                    best = candidate
                break
    _, val, test = best
    return {k: "val" if k in val else "test" if k in test else "train" for k in keys}


def prepare(work):
    source = work / "cache"
    original = read(source / "manifest.json")
    digest = sha256(source / "manifest.json")
    index = work / "ssd_index" / digest
    totals, inventory = Counter(), []
    scenes = {}
    original_groups = defaultdict(set)
    for split in SPLITS:
        seen = set()
        for shard in original["splits"][split]:
            name = shard["file"]
            require(Path(name).name == name and name not in seen, f"Bad shard {name}")
            seen.add(name)
            path = source / split / name
            meta = read(path.with_name(path.stem.rsplit("-", 1)[0] + ".json"))
            scene = meta["scene"]
            prefix, sep, suffix = scene.partition("|")
            require(prefix and sep and suffix, f"Unknown recording key {scene}")
            require(shard in meta["shards"] and scenes.setdefault(scene, split) == split,
                    f"Ambiguous source scene {scene}")
            base = index / split / name
            table = read(base.with_suffix(".json"))
            require(path.stat().st_size == shard["bytes"] and len(table["rows"]) == shard["count"]
                    and base.with_suffix(".bin").stat().st_size == table["bytes"],
                    f"Source cache or index changed at {path}")
            front = sum(int(r["id"]) % 2 == 0 for r in table["rows"])
            inventory.append(dict(**shard, source_split=split, scene=scene, front=front))
            totals[prefix] += shard["count"]
            original_groups[split].add(prefix)
    for split in ("val", "test"):
        original_scenes = [s for s, old in scenes.items() if old == split]
        overlap = sum(s.split("|")[0] in original_groups["train"] for s in original_scenes)
        print(f"Original {split} | {overlap}/{len(original_scenes)} scenes share a recording with training")
    ownership = assign(totals)
    split_shards, counts = {s:[] for s in SPLITS}, {s:Counter() for s in SPLITS}
    for item in inventory:
        new = ownership[item["scene"].split("|")[0]]
        split_shards[new].append(item)
        counts[new]["front"] += item["front"]
        counts[new]["rear"] += item["count"] - item["front"]
    rows = []
    for split in SPLITS:
        group = split_shards[split]
        recordings = sorted(k for k, s in ownership.items() if s == split)
        n = len({r["scene"] for r in group})
        require(min(counts[split]["front"], counts[split]["rear"]) > 0, f"Missing orientation in {split}")
        print(f"Grouped {split} | {len(recordings)} recordings | {n} scenes | "
              f"{sum(counts[split].values()):,} views | {dict(counts[split])}")
        for key in recordings:
            rows.append(dict(split=split, recording=key, views=totals[key],
                             scenes=len({r["scene"] for r in group if r["scene"].split("|")[0] == key})))
    require(sum(sum(c.values()) for c in counts.values()) == sum(totals.values()), "Lost views")
    manifest = dict(config=original["config"], recording_split_v1=digest,
                    splits=split_shards, counts=counts)
    dest = work / "unseen_recordings_v1"
    folder = dest / "cache"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "manifest.json"
    if file.exists():
        require(read(file) == manifest, f"Refusing to replace another split at {file}")
    else:
        write_json(file, manifest)
    new_index = dest / "ssd_index" / sha256(file)
    new_index.mkdir(parents=True, exist_ok=True)
    write_json(new_index / "source.json", dict(original_manifest_sha256=digest))
    csv_rows(dest / "recordings.csv", rows)
    csv_rows(dest / "scenes.csv", [dict(scene=k, original_split=v, split=ownership[k.split("|")[0]])
                                   for k,v in sorted(scenes.items())])
    from .ssd_cache import IndexedRows
    ids, groups = set(), set()
    for split in SPLITS:
        data = IndexedRows(folder, new_index, split, "stage2", 3103)
        seen = {fid for _,fid,*_ in data.records}
        require(len(data) == len(seen) == sum(counts[split].values()) and ids.isdisjoint(seen),
                "Duplicate view ID or missing view")
        ids.update(seen)
        keys = {r["scene"].split("|")[0] for r in split_shards[split]}
        require(groups.isdisjoint(keys), "Recordings overlap")
        groups.update(keys)
    print(f"Verified disjoint recordings for {len(ids):,} views. Split files in {dest}")
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    prepare(p.parse_args().work)
