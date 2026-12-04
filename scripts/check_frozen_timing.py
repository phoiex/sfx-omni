"""Check the eight timing tensors against the registered source without loading the language model."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    root = cli.parse_args().assets
    receipt = (root / "03_video_datasets/scale/注册原生模型身份.json").read_bytes()
    if hashlib.sha256(receipt).hexdigest() != "6d1846359f7d08f8a0018c6c270cf72103b1a96c6697d1d9b374626e5524e231":
        raise ValueError("Unknown weight identity")
    wanted = json.loads(receipt)["warm_tensor_sha256"]
    path = root / "01_frozen_weights/joint-1000-inference.safetensors"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != "5fc475746d5ae99c5482356a333c6f0dc6da34566db4f38e10b02fcd9e154851":
            raise ValueError("Wrong foundation export")
        f.seek(0)
        header_size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_size))
        size = 0
        for name, checksum in wanted.items():
            start, end = header[name]["data_offsets"]
            f.seek(8 + header_size + start)
            if hashlib.sha256(f.read(end - start)).hexdigest() != checksum:
                raise ValueError(f"Incorrect source tensor: {name}")
            size += end - start
    if (len(wanted), size) != (8, 18034696):
        raise ValueError("Wrong frozen parameter inventory")
    print(f"Verified {len(wanted)} timing tensors ({size:,} bytes)")


if __name__ == "__main__":
    main()
