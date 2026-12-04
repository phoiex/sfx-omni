"""Project a natural video answer into the frozen sound library. Emit one JSON object per input."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "stage1"))
from projection import from_prediction, project
from index import LOCK_SHA, SoundBank, checked, normalized
from stage2.p13.人类档案索引 import encode
from stage2.p13.Phase2.双路检索 import orders, rrf

PREFIX = "Represent this sentence for searching relevant passages: "


class QueryEncoders:
    def __init__(self, models):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        import torch
        from transformers import ClapModel, ClapProcessor

        pins = json.loads((ROOT / "config/models.json").read_bytes())
        for key in ("bge", "clap"):
            for filename, digest in pins[key]["files"].items():
                checked(models / key / filename, digest)
        torch.set_num_threads(1)
        folder = models / "bge"
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        config = ort.SessionOptions()
        config.intra_op_num_threads = config.inter_op_num_threads = 1
        config.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(folder / "onnx/model.onnx"), config, providers=["CPUExecutionProvider"])
        self.processor = ClapProcessor.from_pretrained(models / "clap", local_files_only=True)
        self.clap = ClapModel.from_pretrained(models / "clap", local_files_only=True).cpu().eval()

    def vectors(self, query):
        import torch
        bge = encode([PREFIX + query], self.tokenizer, self.session)[0][0]
        with torch.inference_mode():
            tokens = self.processor(text=[query], padding=True, truncation=True, return_tensors="pt")
            embedding = self.clap.get_text_features(**tokens)
            if not isinstance(embedding, torch.Tensor):
                embedding = embedding.pooler_output
            clap = torch.nn.functional.normalize(embedding.float(), dim=-1)[0].cpu().numpy()
        return {"bge": normalized(bge), "clap": normalized(clap)}


def search(bank, encoders, query):
    import numpy as np
    import soundfile as sf
    vectors = encoders.vectors(query)
    order = orders(vectors, bank.matrices)
    positions = {k: np.argsort(v) + 1 for k, v in order.items()}
    results = []
    for rank, i in enumerate(rrf(order["bge"], order["clap"], 0.75)[:8], 1):
        row = bank.items[i]
        path = checked(bank.master(row), row["master_sha256"])
        info = sf.info(str(path))
        if info.samplerate != 48000 or not info.frames:
            raise ValueError(f"Unexpected master format: {path}")
        b, c = (int(positions[k][i]) for k in ("bge", "clap"))
        results.append({"rank": rank, "asset_id": row["asset_id"], "anonymous_id": row["anonymous_id"],
                        "master": path.relative_to(bank.root).as_posix(), "master_sha256": row["master_sha256"],
                        "bge_rank": b, "clap_rank": c, "rrf": .75 / (60 + b) + .25 / (60 + c)})
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--native-jsonl", type=Path)
    source.add_argument("--verify-anchors", action="store_true")
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--id", help="Select a single window from a native JSONL batch.")
    cli.add_argument("--route-only", action="store_true")
    args = cli.parse_args()
    if args.verify_anchors and (args.id or args.route_only):
        cli.error("--verify-anchors always checks all seven queries")
    if args.id and args.native_jsonl is None:
        cli.error("--id requires --native-jsonl")
    if args.native_jsonl is not None:
        data = args.native_jsonl.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        native = [r for r in map(json.loads, data.splitlines()) if args.id is None or r["id"] == args.id]
        if not native or len({r["id"] for r in native}) != len(native):
            raise ValueError("Missing or duplicate window ID")
        items = [dict(from_prediction(r), source_sha256=digest, id=r["id"]) for r in native]
    elif args.verify_anchors:
        items = []
    else:
        items = [project(args.text)]
    terms = {r["query_en"] for r in items if r["query_en"] is not None}
    found = {}
    if args.verify_anchors or (terms and not args.route_only):
        bank = SoundBank(args.assets / "02_sfx_bank_12939")
        encoders = QueryEncoders(args.models)
        for example in bank.examples:
            query = example["query"]
            hits = search(bank, encoders, query)
            if [(x["asset_id"], x["master_sha256"]) for x in hits] != [(x["asset_id"], x["master_sha256"]) for x in example["top8"]]:
                raise ValueError(f"Frozen Top 8 differs for anchor: {query}")
            found[query] = hits
        if len(bank.examples) != 7:
            raise ValueError("Incomplete anchor suite")
        for query in sorted(terms - found.keys()):
            found[query] = search(bank, encoders, query)
        if args.verify_anchors:
            print(json.dumps({"anchors": 7, "matches": 56, "library_size": len(bank.items), "release_sha256": LOCK_SHA}))
    for row in items:
        if not args.route_only:
            row.update(bank_sha256=LOCK_SHA, top8=found.get(row["query_en"], []))
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
