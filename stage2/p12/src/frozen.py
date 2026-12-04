"""Read-only bridge to the exact P1.1-v2 production code and feature indices."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from router import BlindExample

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT.parents[1] / "stage1/legacy_core"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bind_source(prior):
    frozen = json.loads((PRIOR / "SOURCE_SHA256.json").read_text())
    for name, digest in frozen.items():
        if sha(prior / name) != digest:
            raise ValueError(f"Unexpected runtime component: {name}")
    sys.path.insert(0, str(prior / "src"))


def load_foundation(prior, snapshot, checkpoint, config):
    bind_source(prior)
    from fix_model import ResidualSlowFast, copy_trainable
    from model import position_encoding
    from official import build_head
    from transformers import AutoTokenizer

    frozen_export = checkpoint.suffix == ".safetensors"
    expected_file = config["foundation_inference_export_sha256" if frozen_export else "foundation_checkpoint_sha256"]
    if sha(checkpoint) != expected_file:
        raise ValueError("Wrong P1.1-v2 terminal joint checkpoint bytes")
    legacy, identity, _ = build_head("joint", snapshot)
    model = ResidualSlowFast(legacy).cuda()
    if identity["model_sha256"] != config["foundation_model_sha256"]:
        raise ValueError("Wrong official model payload")
    if frozen_export:
        with safe_open(str(checkpoint),framework="pt",device="cpu") as f:
            metadata=f.metadata()
            if (metadata["source_checkpoint_sha256"],metadata["step"],metadata["arm"])!=(
                    config["foundation_checkpoint_sha256"],"1000","joint"):
                raise ValueError("Inference export source identity differs")
            payload={name:f.get_tensor(name) for name in f.keys()}
    else:
        state = torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=False)
        if state["step"] != 1000 or state["binding"]["arm"] != "joint":
            raise ValueError("Expected the completed joint arm")
        payload=state["trainable"]
    expected = {name for name,value in model.named_parameters() if value.requires_grad}
    if payload.keys()!=expected:
        raise ValueError("Frozen joint parameters do not fully cover the source model")
    copy_trainable(dict(model.named_parameters()),payload,expected)
    identity["p11_actual_inference_payload_sha256"]=expected_file
    return model.requires_grad_(False).eval(), AutoTokenizer.from_pretrained(
        snapshot,trust_remote_code=True,local_files_only=True), position_encoding, identity


class VisualCache:
    def __init__(self, index_path, digest):
        if sha(index_path) != digest:
            raise ValueError("Wrong frozen feature index")
        self.entries = {}
        for shard in json.loads(index_path.read_bytes())["shards"]:
            for row in shard["records"]:
                self.entries[row["feature_id"]] = (index_path.parent / shard["path"],shard["sha256"],row["identity"])
        self.verified = set()

    def crop(self, feature_id, start, end, for_timing=False, video_sha256=None):
        if not 0 <= start < end or abs(end-start-5) > 1e-6:
            raise ValueError("Expected a frozen five-second source window")
        path,digest,_ = self.entries[feature_id]
        if path not in self.verified:
            if sha(path) != digest:
                raise ValueError("Feature shard bytes differ")
            self.verified.add(path)
        with safe_open(path,framework="pt",device="cpu") as f:
            read = lambda name:f.get_tensor(f"f/{feature_id}/{name}")
            slow_pts, counts = read("slow_pts"), read("slow_counts")
            fast_pts = read("fast_pts")
            slow_mask = (slow_pts>=start) & (slow_pts<end)
            fast_mask = (fast_pts>=start) & (fast_pts<end)
            if not slow_mask.any() or not fast_mask.any():
                raise ValueError("Source feature clocks do not cover this window")
            tokens = read("slow")
            if int(counts.sum())*4 != len(tokens):
                raise ValueError("Frozen slow patch grouping differs")
            slow = tokens[torch.repeat_interleave(slow_mask,counts*4)]
            values = (slow, read("fast")[fast_mask], fast_pts[fast_mask]-start)
            if not for_timing:
                return values
            target = torch.arange(125,dtype=torch.float32)/25
            return (*values,counts[slow_mask],slow_pts[slow_mask]-start,target,torch.ones_like(target,dtype=torch.bool))

    def example(self, feature_id, window, audio):
        return BlindExample(*self.crop(feature_id,*window),tuple(audio))


class ExactVisualCache:
    def __init__(self, path, scope="encoded_exact_silent_5s"):
        self.index = json.loads(path.read_bytes())
        if self.index["context_scope"] != scope:
            raise ValueError("Not an exact five-second visual cache")
        self.entries = self.index["entries"]
        self.root = path.parent
        self.verified = set()

    def crop(self, feature_id, start, end, for_timing=False, video_sha256=None):
        if (start,end) != (0,5):
            raise ValueError("Use the original complete five-second window")
        row = self.entries[feature_id]
        if row["video_sha256"] != video_sha256:
            raise ValueError("Exact visual feature belongs to a different set of frames")
        path = self.root / row["path"]
        if feature_id not in self.verified:
            if sha(path) != row["sha256"]:
                raise ValueError("Exact visual tensor SHA differs")
            self.verified.add(feature_id)
        with safe_open(str(path),framework="pt",device="cpu") as f:
            get = lambda name:f.get_tensor(f"f/{feature_id}/{name}")
            values = (get("slow"),get("fast"),get("fast_pts"))
            if not for_timing:
                return values
            target = torch.arange(125,dtype=torch.float32)/25
            return (*values,get("slow_counts"),get("slow_pts"),target,torch.ones_like(target,dtype=torch.bool))
