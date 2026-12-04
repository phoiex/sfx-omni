"""CPU BGE CLS encoding for attributed English descriptions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile


def cpu_encoder(folder):
    from tokenizers import Tokenizer
    import onnxruntime as ort

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    config = ort.SessionOptions()
    config.intra_op_num_threads = config.inter_op_num_threads = 1
    config.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(folder / "onnx/model.onnx"), config, providers=["CPUExecutionProvider"])
    return tokenizer, session


def encode(texts, tokenizer, session):
    import numpy as np

    tokens = tokenizer.encode_batch(texts)
    ids = np.array([item.ids for item in tokens], dtype=np.int64)
    mask = np.array([item.attention_mask for item in tokens], dtype=np.int64)
    if ids.shape[1] > 512 or not np.all(ids[:, 0] == tokenizer.token_to_id("[CLS]")):
        raise ValueError("A passage exceeds the model limit or has no leading CLS token")
    feed = {"input_ids": ids, "attention_mask": mask,
            "token_type_ids": np.array([item.type_ids for item in tokens], dtype=np.int64)}
    hidden = session.run(["last_hidden_state"], feed)[0]
    cls = hidden[:, 0, :]
    return cls / np.linalg.norm(cls, axis=1, keepdims=True), mask.sum(axis=1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--passages", required=True, type=Path, help="JSONL with asset_id and index_text_en per source")
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--output", required=True, type=Path, help="New output directory")
    args = cli.parse_args()
    import numpy as np

    target = args.output.resolve()
    if target.exists():
        raise FileExistsError(target)
    source = args.passages.read_bytes()
    rows = [json.loads(line) for line in source.splitlines()]
    ids = [r["asset_id"] for r in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Each source must have a unique asset ID")
    for row in rows:
        text = row["index_text_en"]
        if not text or text != text.strip() or re.search(r"<[^>]+>|https?://|www\.|\S+@\S+|[\r\n]", text, re.I):
            raise ValueError("Expected a clean English source passage")
    pin = Path(__file__).resolve().parents[2] / "config/models.json"
    folder = args.models / "bge"
    for name, want in json.loads(pin.read_bytes())["bge"]["files"].items():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want:
                raise ValueError(f"Wrong BGE source file: {name}")
    tokenizer, session = cpu_encoder(folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "index"
        staging.mkdir()
        vectors = np.lib.format.open_memmap(staging / "bge.npy", mode="w+", dtype=np.float32, shape=(len(rows), 384))
        with (staging / "rows.jsonl").open("w", encoding="utf-8") as stream:
            for i in range(0, len(rows), 8):
                batch = rows[i:i+8]
                vec, lengths = encode([r["index_text_en"] for r in batch], tokenizer, session)
                vectors[i:i+len(batch)] = vec
                for j, (row, length) in enumerate(zip(batch, lengths, strict=True)):
                    record = dict(row, matrix_row=i+j, passage_tokens=int(length))
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        vectors.flush()
        del vectors
        receipt = {"input_sha256": hashlib.sha256(source).hexdigest(), "rows": len(rows)}
        (staging / "receipt.json").write_text(json.dumps(receipt) + "\n")
        staging.rename(target)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
