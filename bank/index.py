"""Validate and open the immutable 12,939-row BGE/CLAP library on any storage root."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

LOCK_SHA = "74892f3a16a1f972f3ca1072e06036408e3395acb9363c454215a94eabd1f10f"
SET = "set-28fe6c06b295"
DIMS = {"bge": 384, "clap": 512}
LEGACY = {"audio_master_48k", "expanded-listen", "gain-masters", "listen"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, checksum):
    if sha(path) != checksum:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def normalized(array):
    work = np.asarray(array, dtype=np.float64)
    norm = np.linalg.norm(work, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Invalid embedding")
    return work / norm


class SoundBank:
    def __init__(self, root):
        self.root = Path(root)
        self.set = self.root / "retrieval-volumes" / SET
        lock = json.loads(checked(self.set / "release-lock.json", LOCK_SHA).read_bytes())
        hashes = lock["artifact_sha256"]
        self.items = rows(checked(self.set / "corpus.jsonl", hashes["corpus.jsonl"]))
        ids = [r["asset_id"] for r in self.items]
        if len(ids) != 12939 or len(ids) != lock["total"] or ids != sorted(set(ids)):
            raise ValueError("Frozen corpus identity or row order changed")
        self.matrices = {}
        self.raw_matrices = {}
        for kind, dim in DIMS.items():
            rowfile = f"{kind}-rows.jsonl"
            positions = rows(checked(self.set / rowfile, hashes[rowfile]))
            for i, (entry, record) in enumerate(zip(positions, self.items, strict=True)):
                # "row" indexes the source volume. The JSONL order indexes the merged matrix.
                if (record["asset_id"], record["master_sha256"]) != (entry["asset_id"], entry["master_sha256"]):
                    raise ValueError(f"Misaligned {kind} row {i}")
            matrixfile = kind + ".npy"
            matrix = np.load(checked(self.set / matrixfile, hashes[matrixfile]), mmap_mode="r", allow_pickle=False)
            if (matrix.shape != (len(ids), dim) or matrix.dtype != np.float32
                    or np.max(np.abs(np.linalg.norm(matrix, axis=1) - 1)) >= 1e-5):
                raise ValueError(f"Invalid {kind} matrix")
            self.raw_matrices[kind] = matrix
            self.matrices[kind] = normalized(matrix)
        fusion = {"weight_bge": 0.75, "weight_clap": 0.25, "rrf_k": 60, "tie_breaker": "ascending frozen asset_id"}
        if lock["fusion"] != fusion:
            raise ValueError("Unexpected fusion recipe")
        self.examples = json.loads(checked(self.set / "top8.json", hashes["top8.json"]).read_bytes())

    def master(self, record):
        # Old ledgers contain paths on their author's machine. Use only their category and filename.
        original = Path(record["audio"])
        label = original.parent.name
        if label == "masters":
            folder = self.root / "verified-volumes-v2" / label
        elif label in LEGACY:
            folder = self.root / "legacy-masters" / label
        else:
            raise ValueError(f"Unknown master location for {record['asset_id']}")
        return folder / original.name

    def check_vector_cache(self):
        """Compare the 9,187 added row pairs with the original per-master vectors."""
        total = 0
        for i, item in enumerate(self.items):
            if Path(item["audio"]).parent.name != "masters":
                continue
            asset, master = item["asset_id"], item["master_sha256"]
            key = hashlib.sha256((asset + "\0" + master).encode()).hexdigest()
            for kind in DIMS:
                cache = self.root / "retrieval-volumes" / "vectors" / kind
                audit = json.loads((cache / (key + ".json")).read_bytes())
                if (audit["asset_id"], audit["master_sha256"]) != (asset, master):
                    raise ValueError(f"Wrong vector binding: {key}")
                vec = np.load(checked(cache / (key + ".npy"), audit["vector_sha256"]), allow_pickle=False)
                if not np.array_equal(vec, self.raw_matrices[kind][i]):
                    raise ValueError(f"Cache and frozen row differ: {key}")
            total += 1
        if total != 9187:
            raise ValueError("Incomplete incremental vector set")
        return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("assets/02_sfx_bank_12939"))
    ap.add_argument("--check-masters", action="store_true")
    ap.add_argument("--check-vectors", action="store_true")
    args = ap.parse_args()
    bank = SoundBank(args.root)
    print(f"Index matches the frozen release: {len(bank.items):,} assets")
    if args.check_masters:
        for item in bank.items:
            checked(bank.master(item), item["master_sha256"])
        print("All 12,939 masters verified")
    if args.check_vectors:
        print(f"Both cached vectors verified for {bank.check_vector_cache():,} additions")
