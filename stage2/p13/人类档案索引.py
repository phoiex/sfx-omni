"""CPU BGE CLS encoding for attributed English descriptions."""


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
