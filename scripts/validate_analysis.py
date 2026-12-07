"""Verify input and output hashes and reconcile CSV/JSON observation counts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(folder, source):
    """Validate the output ledger without running inference or regenerating charts."""
    receipt = json.loads((folder / "receipt.json").read_text())
    if sha256(source) != receipt["source_sha256"]:
        raise ValueError("Source JSON differs from the extraction receipt")
    for name, expected in receipt["outputs"].items():
        path = folder / name
        if path.resolve().parent != folder.resolve() or sha256(path) != expected:
            raise ValueError(f"Output hash mismatch: {name}")
        if path.suffix == ".csv":
            with path.open(newline="") as stream:
                count = sum(1 for _ in csv.DictReader(stream))
            if count != len(json.loads(path.with_suffix(".json").read_text())):
                raise ValueError(f"CSV and JSON row counts differ: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    validate(args.output, args.records)
    print("Saved statistical outputs verified.")
