import json
import csv
from pathlib import Path
import numpy as np
import uproot

sample = "ttHH"
originals = [
    s.strip()
    for s in Path(f"config/filelists/{sample}.txt").read_text().splitlines()
    if s.strip()
]

with open("results/dnn_baseline/file_splits.json") as f:
    splits = json.load(f)[sample]

# The cache builder reads INDEX and INPUT from manifest chunk files.
manifest = Path("config/cache_chunks/manifest.tsv")
mapping = {}

with manifest.open() as f:
    for row in csv.reader(f, delimiter="\t"):
        if len(row) < 3 or row[0] != sample:
            continue
        filelist = Path(row[2])
        if not filelist.exists():
            raise FileNotFoundError(filelist)
        with filelist.open() as source:
            for item in csv.reader(source, delimiter="\t"):
                if len(item) < 2:
                    continue
                index, path = item[0], item[1]
                key = str(int(index))
                if key in mapping and mapping[key] != path:
                    raise RuntimeError(f"Conflicting index {key}")
                mapping[key] = path

used = set()
resolved = {}

for split in ["train", "val", "test"]:
    resolved[split] = []
    for cache in splits[split]:
        idx = str(int(Path(cache).stem))
        if idx not in mapping:
            raise RuntimeError(f"Missing mapping for {cache}")
        original = mapping[idx]
        if original not in originals:
            raise RuntimeError(f"Unknown original: {original}")
        if original in used:
            raise RuntimeError(f"Duplicate original: {original}")
        used.add(original)
        resolved[split].append(original)
    print(f"{split}: {len(resolved[split])} mapped files")

print("Unique originals:", len(used))
assert len(used) == 220

# Verify a few cache/source event identities.
branches = ["run", "luminosityBlock", "event"]

for split in ["train", "val", "test"]:
    cache = splits[split][0]
    idx = str(int(Path(cache).stem))
    original = mapping[idx]

    object_cache = str(cache).replace(
        "cache/features/", "cache/objects/", 1
    )

    with uproot.open(object_cache + ":Events") as t:
        cached = t.arrays(branches, library="np")
    with uproot.open(original + ":Events") as t:
        source = t.arrays(branches, library="np")

    def ids(arr):
        return set(zip(
            arr["run"].tolist(),
            arr["luminosityBlock"].tolist(),
            arr["event"].tolist()
        ))

    cache_ids = ids(cached)
    source_ids = ids(source)
    shared = len(cache_ids & source_ids)

    print(
        f"{split}: cache={len(cache_ids):,}, "
        f"original={len(source_ids):,}, "
        f"matching IDs={shared:,}"
    )

    if shared != len(cache_ids):
        raise RuntimeError(
            f"Cache/source event mismatch in {split}"
        )

Path("results/jabdt").mkdir(parents=True, exist_ok=True)
Path("results/jabdt/original_file_splits.json").write_text(
    json.dumps(resolved, indent=2)
)

print("SUCCESS: Mapping verified")
