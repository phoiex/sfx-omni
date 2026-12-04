"""Load only the required parts of the exact LFM3 revision."""
import json
from pathlib import Path

import torch
from torch import nn

from hashlib import file_digest


def sha(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()

from model import SlowFast
from kernels import install_wide_training_route
from profiler_gate import checkpoint_contexts


def source(path):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    return get_class_from_dynamic_module("modeling_lfm3_omni.Lfm3OmniForConditionalGeneration",
                                         str(path), local_files_only=True).__module__


def load_components(path, selection, attention="flash_attention_2"):
    import importlib
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig

    model_dir = Path(path)
    lock = json.loads((Path(__file__).resolve().parents[1] / "configs/contract.json").read_text())
    if model_dir.name != lock["revision"]:
        raise ValueError("Point to the pinned immutable HF snapshot path")
    module = importlib.import_module(source(model_dir))
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    for cfg in (config, config.text_config, config.vision_config, config.audio_encoder_config.text_config):
        cfg._attn_implementation = attention
    if config.text_config.sliding_window != 256 or config.text_config.conv_L_cache != 7:
        raise ValueError("Unexpected official language window/convolution clock")
    specs = {
        "language_model": (module.Lfm3Model, config.text_config),
        "vision_tower": (module.Lfm3VlVisionModel, config.vision_config),
        "audio_encoder": (module.Lfm3OmniEncoder, config.audio_encoder_config),
        "multi_modal_projector": (module.Lfm3OmniMultiModalProjector, config),
        "audio_projector": (module.Lfm3OmniProjector, config),
    }
    result = {}
    weights = model_dir / "model.safetensors"
    expected = lock.get("model_sha256")
    if expected is not None and sha(weights) != expected:
        raise ValueError("Pinned model SHA mismatch")
    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        for name in selection:
            cls, cfg = specs[name]
            with init_empty_weights():
                obj = cls(cfg)
            prefix = "model." + name + "."
            values = {k[len(prefix):]: handle.get_tensor(k) for k in keys if k.startswith(prefix)}
            if not values:
                raise ValueError(f"Checkpoint has no tensors for {name}")
            obj.load_state_dict(values, assign=True, strict=True)
            result[name] = obj.to(device="cuda", dtype=torch.bfloat16)
    actual_dir = Path(importlib.import_module(source(model_dir)).__file__).parent
    evidence = {"revision":lock["revision"], "model_file":str(weights), "model_sha256":sha(weights),
                "loaded_components":sorted(result), "attention":attention,
                "official_dynamic_modules":{str(p.name):sha(p) for p in actual_dir.glob("*.py")},
                "sliding_window":256, "lm_short_conv_width":7}
    return result, evidence


def build_head(arm, path):
    torch.manual_seed(20261119)
    if arm == "fast":
        return SlowFast("fast").cuda(), {}, set()
    from peft import LoraConfig, get_peft_model

    modules, evidence = load_components(path, ("language_model", "multi_modal_projector", "audio_projector"))
    lm = modules["language_model"].requires_grad_(False)
    routes = set()
    evidence["width7_training_route"] = install_wide_training_route(lm,routes)
    targets = sorted(name for name, obj in lm.named_modules() if isinstance(obj,nn.Linear)
                     and name.rsplit(".",1)[-1] in ("q_proj","k_proj","v_proj","o_proj","in_proj","out_proj","w1","w2","w3"))
    if len(targets)<24:
        raise ValueError("Could not resolve LFM3 LoRA layer targets")
    evidence["lora_targets"] = targets
    lora = get_peft_model(lm, LoraConfig(r=32, lora_alpha=64, target_modules=targets, lora_dropout=0))
    lora.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False,"context_fn":checkpoint_contexts})
    embedding = lora.get_input_embeddings()
    output = nn.Linear(embedding.embedding_dim,embedding.num_embeddings,bias=False,device="meta")
    output.weight = embedding.weight
    output.requires_grad_(False)
    # FP32 master projector parameters, BF16 compute under the explicit CUDA autocast.
    vp = modules["multi_modal_projector"].float().requires_grad_(True)
    ap = modules["audio_projector"].float().requires_grad_(True)
    model = SlowFast(arm,lora,output,vp,ap).cuda()
    return model, evidence, routes
