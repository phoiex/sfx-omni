#!/usr/bin/env python3
"""Verify every authorized file and its relative path against an anchored private manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

MANIFESTS={
    "main":("b0e425af85ddc73f6e711c3824d789c3de94ad16953b9eb108e86329b1194aa0",69749,13769435333),
    "confirmation":("a15479b674a2e535eeeed784c0b1e2f9bc1b46bb2d34a2eef09a9316f4ce552d",42,117003590),
}

def verify(root,kind):
    root=root.resolve(strict=True)
    source=root/"MANIFEST_SHA256.json"
    if source.is_symlink():raise ValueError("Manifest must be a regular file")
    raw=source.read_bytes()
    pin,count,total=MANIFESTS[kind]
    if hashlib.sha256(raw).hexdigest()!=pin:raise ValueError(f"Unexpected {kind} manifest")
    doc=json.loads(raw)
    files=doc["files"]
    if (doc["format"],doc["release"],doc["file_count"],len(files),doc["total_bytes"])!=(1,kind,count,count,total):
        raise ValueError("Manifest header is inconsistent")
    expected_dirs = {parent.as_posix() for name in files for parent in PurePosixPath(name).parents}
    for directory, dirs, names in os.walk(root, followlinks=False):
        base = Path(directory)
        for name in dirs:
            child = base / name
            if child.is_symlink() or child.relative_to(root).as_posix() not in expected_dirs:
                raise ValueError(f"Unexpected subdirectory: {child.relative_to(root)}")
        for name in names:
            child = base / name
            rel = child.relative_to(root).as_posix()
            if rel != "MANIFEST_SHA256.json" and rel not in files and (name != ".DS_Store" or child.is_symlink()):
                raise ValueError(f"Unexpected file: {rel}")
    checked=0
    for rel,record in files.items():
        path=PurePosixPath(rel)
        if path.is_absolute() or ".." in path.parts or not path.parts:raise ValueError("Unsafe relative path")
        local=root/path
        if local.resolve()!=local or not local.is_file():raise ValueError(f"Missing or aliased asset: {rel}")
        if local.stat().st_size!=record["bytes"]:raise ValueError(f"Wrong size: {rel}")
        with local.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=record["sha256"]:raise ValueError(f"SHA256 differs: {rel}")
        checked+=record["bytes"]
    if checked!=total:raise ValueError("Payload byte count differs")
    return {"release":kind,"verified_files":count,"verified_bytes":total,"manifest_sha256":pin}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("assets"))
    p.add_argument("--confirmation-root",type=Path,help="Optional separate restricted download; never passed to training.")
    a=p.parse_args()
    if a.confirmation_root and (a.root.resolve()==a.confirmation_root.resolve() or a.root.resolve() in a.confirmation_root.resolve().parents or a.confirmation_root.resolve() in a.root.resolve().parents):
        p.error("Keep main and confirmation downloads in separate, non-nested directories")
    print(json.dumps(verify(a.root,"main")))
    if a.confirmation_root:print(json.dumps(verify(a.confirmation_root,"confirmation")))
