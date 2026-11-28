import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path("results/jabdt")
BASE = ROOT / "official_splits"
SPLITS = json.loads(
    (ROOT / "original_file_splits.json").read_text()
)
MANIFEST = BASE / "dataset_manifest.json"

parser = argparse.ArgumentParser()
parser.add_argument("--prepare", action="store_true")
parser.add_argument("--task-id", type=int)
args = parser.parse_args()

CHUNK = 10
MAX_EVENTS = 10000

tasks = []
manifest = {}
all_sources = []

for split in ("train", "val", "test"):
    manifest[split] = []
    for index, source in enumerate(SPLITS[split]):
        output = BASE / split / f"{index:04d}.npz"
        item = {"source": source, "pairs": str(output)}
        manifest[split].append(item)
        tasks.append((split, index, source, output))
        all_sources.append(source)

assert len(tasks) == 220, len(tasks)
assert len(set(all_sources)) == 220

def validate(path):
    try:
        with np.load(path) as d:
            x, y, g = d["X"], d["y"], d["event_id"]
            return (
                x.ndim == 2
                and x.shape[1] == 7
                and len(x) > 0
                and len(x) == len(y) == len(g)
                and np.isfinite(x).all()
                and np.sum(y == 1) > 0
            )
    except Exception:
        return False

if args.prepare:
    if MANIFEST.exists():
        previous = json.loads(MANIFEST.read_text())
        for split in ("train", "val", "test"):
            for i, item in enumerate(previous.get(split, [])):
                if i >= len(manifest[split]):
                    raise RuntimeError("Unexpected prior manifest")
                if item != manifest[split][i]:
                    raise RuntimeError(
                        f"Existing file mapping differs: {split}/{i}"
                    )

    BASE.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print("Prepared:", len(tasks), "files")
    print("Array tasks:", (len(tasks) + CHUNK - 1) // CHUNK)
    sys.exit(0)

if args.task_id is None:
    parser.error("Specify --prepare or --task-id")

start = args.task_id * CHUNK
assigned = tasks[start:start + CHUNK]
if not assigned:
    raise RuntimeError("Invalid task ID")

for split, index, source, output in assigned:
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists() and validate(output):
        print(f"SKIP validated: {split}/{index:04d}", flush=True)
        continue

    temp = output.with_suffix(".partial.npz")
    temp.unlink(missing_ok=True)

    print(f"PROCESS: {split}/{index:04d}", flush=True)

    subprocess.run([
        sys.executable,
        "scripts/build_jabdt_file.py",
        "--input", source,
        "--output", str(temp),
        "--max-events", str(MAX_EVENTS),
    ], check=True)

    if not validate(temp):
        raise RuntimeError(f"Invalid output: {temp}")

    temp.replace(output)
    print(f"SAVED: {output}", flush=True)

print(f"SUCCESS: ARRAY TASK {args.task_id}", flush=True)
