"""Official 16 kHz frozen audio encoder; cache only valid preprojector states."""
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from frozen import bind_source, sha


class CandidateEncoder:
    def __init__(self, prior, snapshot, cache):
        bind_source(prior)
        from official import load_components
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        self.model, identity = load_components(snapshot,("audio_encoder",))
        self.model = self.model["audio_encoder"].requires_grad_(False).eval()
        cls = get_class_from_dynamic_module(
            "feature_extraction_lfm3_omni.Lfm3OmniFeatureExtractor",str(snapshot),local_files_only=True)
        settings = json.loads((Path(snapshot)/"processor_config.json").read_bytes())["feature_extractor"]
        self.processor = cls(**settings)
        self.cache = Path(cache)
        self.cache.mkdir(parents=True,exist_ok=True)
        self.binding = identity["model_sha256"] + ":" + hashlib.sha256(
            self.processor.to_json_string().encode()).hexdigest()

    @torch.inference_mode()
    def encode_file(self, path, file_digest, gain_db=0, zero=False):
        if gain_db not in (-3,0,3) or sha(path) != file_digest:
            raise ValueError("Unexpected perturbation or candidate audio SHA")
        key = hashlib.sha256(f"p12audio-v1:{self.binding}:{file_digest}:{gain_db}:{zero}".encode()).hexdigest()
        out = self.cache / f"{key}.safetensors"
        if not out.exists():
            with wave.open(str(path), "rb") as stream:
                rate, count = stream.getframerate(), stream.getnframes()
                if (rate, count, stream.getnchannels(), stream.getsampwidth()) != (16000, 44000, 1, 2):
                    raise ValueError("Require the frozen 2.75 second signed PCM16 candidate window")
                samples = np.frombuffer(stream.readframes(count), dtype="<i2").astype(np.float32) / 32768
            samples = np.zeros_like(samples) if zero else samples * (10**(gain_db/20))
            batch = self.processor(samples,sampling_rate=rate,return_tensors="pt")
            mask = batch["feature_attention_mask"]
            feats = batch["input_features"].to("cuda",dtype=torch.bfloat16)
            encoded,lens = self.model(feats,mask.sum(-1).to("cuda"))
            n = int(lens[0])
            if not 0<n<=encoded.shape[1]:
                raise ValueError("Official candidate audio encoder produced an invalid length")
            value = encoded[0,:n].cpu().contiguous()
            tmp = out.with_suffix(".partial")
            save_file({"audio":value},str(tmp),metadata={
                "cache_key":key,"samples_16k":str(len(samples)),
                "mel_valid_frames":str(int(mask.sum())),"valid_audio_tokens":str(n)})
            tmp.replace(out)
        with safe_open(str(out),framework="pt",device="cpu") as f:
            meta = f.metadata()
            value = f.get_tensor("audio")
            if meta["cache_key"] != key or int(meta["valid_audio_tokens"]) != len(value):
                raise ValueError("Cached candidate has incompatible provenance")
        return value, {**meta,"cache_sha256":sha(out)}
