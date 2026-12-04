"""Rebuild the frozen merged matrices from retained source rows and the approved extension cache."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from index import DIMS, SET, SoundBank, checked, rows


def rebuild(bank, destination):
    source = bank.root / "retrieval-volumes"
    if destination.resolve().is_relative_to(bank.root.resolve()):
        raise ValueError("Choose a rebuild directory outside the release")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / SET
        staging.mkdir()
        for kind, dim in DIMS.items():
            target = np.lib.format.open_memmap(staging / (kind + ".npy"), mode="w+",
                                               dtype=np.float32, shape=(len(bank.items), dim))
            provenance = rows(bank.set / (kind + "-rows.jsonl"))
            additions = 0
            for i, (item, origin) in enumerate(zip(bank.items, provenance, strict=True)):
                if origin["origin"] == "verified-3752-existing":
                    # Earlier masters have no per-item extension cache. Preserve their approved row bytes.
                    target[i] = bank.raw_matrices[kind][i]
                elif origin["origin"] == "verified-volume-encoder":
                    key = hashlib.sha256((item["asset_id"] + "\0" + item["master_sha256"]).encode()).hexdigest()
                    base = source / "vectors" / kind
                    receipt = json.loads((base / (key + ".json")).read_bytes())
                    if (receipt["asset_id"], receipt["master_sha256"]) != (item["asset_id"], item["master_sha256"]):
                        raise ValueError(f"Incorrect source for row {i}")
                    vector = np.load(checked(base / (key + ".npy"), receipt["vector_sha256"]), allow_pickle=False)
                    if vector.shape != (dim,) or vector.dtype != np.float32:
                        raise ValueError(f"Invalid vector at row {i}")
                    target[i] = vector
                    additions += 1
                else:
                    raise ValueError(f"Unknown origin: {origin['origin']}")
            target.flush()
            del target
            if additions != 9187:
                raise ValueError("Wrong extension row count")
            expected = json.loads((bank.set / "release-lock.json").read_bytes())["artifact_sha256"][kind + ".npy"]
            checked(staging / (kind + ".npy"), expected)
        staging.rename(destination)
    print("Both rebuilt matrices match the frozen bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("assets/02_sfx_bank_12939"))
    parser.add_argument("--rebuild-to", type=Path, help="Optional empty, new output path, outside the bank")
    args = parser.parse_args()
    bank = SoundBank(args.root)
    if args.rebuild_to:
        rebuild(bank, args.rebuild_to)
    else:
        print(f"{len(bank.items)} rows; {bank.check_vector_cache()} verified per-master additions")


if __name__ == "__main__":
    main()
