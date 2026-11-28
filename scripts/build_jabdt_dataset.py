import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--train-files", type=int, default=8)
parser.add_argument("--val-files", type=int, default=3)
parser.add_argument("--test-files", type=int, default=3)
parser.add_argument("--max-events", type=int, default=10000)
args = parser.parse_args()

splits = json.loads(
    Path("results/jabdt/original_file_splits.json").read_text()
)

limits = {
    "train": args.train_files,
    "val": args.val_files,
    "test": args.test_files,
}

base = Path("results/jabdt/official_splits")
base.mkdir(parents=True, exist_ok=True)

manifest = {}

for split in ["train", "val", "test"]:
    files = splits[split]
    limit = limits[split]

    if limit > 0:
        files = files[:limit]

    manifest[split] = []

    for index, original in enumerate(files):
        output = base / split / f"{index:04d}.npz"
        output.parent.mkdir(parents=True, exist_ok=True)

        print(
            f"[{split}] {index + 1}/{len(files)}: {original}",
            flush=True
        )

        if not output.exists():
            subprocess.run(
                [
                    sys.executable,
                    "scripts/build_jabdt_file.py",
                    "--input", original,
                    "--output", str(output),
                    "--max-events", str(args.max_events),
                ],
                check=True,
            )

        with np.load(output) as data:
            x = data["X"]
            y = data["y"]
            groups = data["event_id"]

            if len(x) != len(y) or len(y) != len(groups):
                raise RuntimeError(f"Invalid dataset: {output}")

            if len(y) == 0:
                raise RuntimeError(f"Empty dataset: {output}")

            if x.shape[1] != 7:
                raise RuntimeError(f"Feature mismatch: {output}")

            print(
                f"  pairs={len(y):,}, "
                f"positive={int(y.sum()):,}",
                flush=True
            )

        manifest[split].append({
            "source": original,
            "pairs": str(output),
        })

    print(f"{split} complete", flush=True)

(base / "dataset_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print(
    "SUCCESS: JABDT dataset generation completed",
    flush=True
)
