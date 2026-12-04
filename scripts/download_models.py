"""Download the pinned model assets, then verify the exact weights consumed by the runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from huggingface_hub import snapshot_download
HERE=Path(__file__).resolve().parents[1]

def fetch(source,version,folder,patterns):
    snapshot_download(repo_id=source,revision=version,local_dir=folder,allow_patterns=patterns)

def check(path,wanted):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=wanted:raise ValueError(f"Weight checksum mismatch: {path}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,default=Path(os.environ.get("SFX_MODELS","models")))
    p.add_argument("--only",choices=["all","retrieval","stage1"],default="all")
    p.add_argument("--captioner",action="store_true")
    args=p.parse_args();root=args.models.resolve();root.mkdir(parents=True,exist_ok=True)
    pins=json.loads((HERE/"config/models.json").read_text())
    if args.only in ("all","stage1"):
        z=pins["lfm3"];out=root/"lfm3"/z["revision"]
        fetch(z["id"],z["revision"],out,["*.py","*.json","*.txt","*.model","model.safetensors"])
        check(out/"model.safetensors",z["weight_sha256"]);check(out/"tokenizer.json",z["tokenizer_sha256"])
        z=pins["synchformer"];out=root/"synchformer"
        fetch(z["id"],z["revision"],out,[z["file"]]);check(out/z["file"],z["weight_sha256"])
        target=root/"mmaudio";commit=z["code_commit"]
        upstream="https://github.com/hkchengrex/MMAudio.git"
        if not target.exists():
            subprocess.run(["git","clone","--filter=blob:none","--no-checkout",upstream,str(target)],check=True)
        else:
            git=["git","-C",str(target)]
            if subprocess.check_output(git+["remote","get-url","origin"],text=True).strip().removesuffix(".git")!=upstream.removesuffix(".git"):
                raise RuntimeError("The MMAudio directory belongs to another repository")
            if subprocess.check_output(git+["status","--porcelain"],text=True).strip():
                raise RuntimeError("Existing MMAudio checkout contains edits")
        if subprocess.run(["git","-C",str(target),"cat-file","-e",commit+"^{commit}"],capture_output=True).returncode!=0:
            subprocess.run(["git","-C",str(target),"fetch","--depth=1","origin",commit],check=True)
        subprocess.run(["git","-C",str(target),"checkout","--detach",commit],check=True)
        if subprocess.check_output(["git","-C",str(target),"rev-parse","HEAD"],text=True).strip()!=commit:raise RuntimeError("Wrong MMAudio commit")
    if args.only in ("all","retrieval"):
        for name,z in ((k,pins[k]) for k in ("bge","clap")):
            folder=root/name
            fetch(z["id"],z["revision"],folder,list(z["files"]))
            for rel,h in z["files"].items():check(folder/rel,h)
    if args.captioner:
        z=pins["captioner"];fetch(z["id"],z["revision"],root/"captioner",None)
    print("Pinned model download verified:",root)

if __name__=="__main__":main()
