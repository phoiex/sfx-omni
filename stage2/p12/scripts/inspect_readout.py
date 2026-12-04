"""Verify the selected readout and show its tensor shapes without loading a GPU."""
import argparse
import hashlib
from pathlib import Path
from safetensors import safe_open


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weight", type=Path)
    a = p.parse_args()
    with a.weight.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "a510dcde1be64d2ff95a0a9474adaba5d37c72d14185bed368b07661ed67a832":
        raise ValueError("Unexpected readout SHA256")
    with safe_open(str(a.weight), framework="numpy") as handle:
        keys = list(handle.keys())
        if len(keys) != 20:
            raise ValueError("Expected 20 learned tensors")
        for key in keys:
            print(key, handle.get_slice(key).get_shape())


if __name__ == "__main__":
    main()
