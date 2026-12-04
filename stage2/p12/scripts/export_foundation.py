"""Export only the exact inference tensors from the archived 1000-step joint checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import warnings

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    config=json.loads((ROOT/"configs/experiment-v1.json").read_text())
    origin=sha(args.checkpoint)
    if origin!=config["foundation_checkpoint_sha256"]:
        raise ValueError("Not the accepted P1.1-v2 joint checkpoint")
    if args.destination.suffix!=".safetensors" or args.destination.exists():
        raise ValueError("Use a new .safetensors export path")
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(args.destination.parent).free < 30*2**30+2**30:
        raise OSError("Mac free-disk reserve would be exceeded")
    state=torch.load(args.checkpoint,map_location="cpu",mmap=True,weights_only=False)
    if state["step"]!=1000 or state["binding"]["arm"]!="joint":
        raise ValueError("Unexpected checkpoint step or arm")
    terms=state["trainable"]
    inner=args.destination.with_suffix(".partial")
    save_file({key:value.contiguous() for key,value in terms.items()},str(inner),
              metadata={"source_checkpoint_sha256":origin,"arm":"joint","step":"1000"})
    with safe_open(str(inner),framework="pt",device="cpu") as sealed:
        for key in sealed.keys():
            actual=sealed.get_tensor(key)
            expected=terms[key]
            if actual.dtype!=expected.dtype or not torch.equal(actual,expected):
                raise ValueError(f"Inference export changed a tensor: {key}")
        if set(sealed.keys()) != set(terms):
            raise ValueError("Inference export omitted or introduced tensor names")
    inner.replace(args.destination)
    result={"status":"pass","source_checkpoint_sha256":origin,"inference_export_sha256":sha(args.destination),
            "exact_tensor_count":len(terms),"dtype_and_values_all_equal":True,
            "bytes":args.destination.stat().st_size,"arm":"joint","step":1000}
    args.destination.with_suffix(".json").write_text(json.dumps(result,sort_keys=True)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        main()
