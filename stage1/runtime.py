"""Build the clean native model from an independent dataset and public model snapshots."""
import json
import random
from pathlib import Path
from types import SimpleNamespace

from data_contract import START, read, verify

HERE=Path(__file__).resolve().parent
REVISION="21d75123f86c1f7ffb4bef1ea202710c4e7ebe67"

def runtime(args, dataset):
    import torch
    from native_model import init_model,tensor_sha
    from features import FrozenVisual
    from features_profile import FrozenFeatures
    from selector import peak_cells
    from activity import morphology
    from native_window_loader import load_window
    import entrypoints as live
    from language import attach,freeze_temporal,timing_reference
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native CUDA BF16 is required for this model. Use inspect for the CPU data check.")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_autocast_cache_enabled(False)
    random.seed(START);torch.manual_seed(START);torch.cuda.manual_seed_all(START)
    files=args.models
    snapshot=files/"lfm3"/REVISION
    synch_repo=files/"mmaudio"
    synch_weight=files/"synchformer/ext_weights/synchformer_state_dict.pth"
    export=args.assets/"01_frozen_weights/joint-1000-inference.safetensors"
    cfg=read(HERE/"config/visual.json")
    identity_meta=dataset["files"]["native_weight_identity"]
    identity=read(verify(args.release.parent/identity_meta["path"],identity_meta["sha256"]))
    model,_=init_model(snapshot,export,HERE/"legacy_core")
    if {k:v["sha256"] for k,v in model.transfer.items()}!=identity["warm_tensor_sha256"]:
        raise ValueError("Eight frozen timing tensors disagree with the data release")
    freeze_temporal(model);model.eval();model.audit_fast_clock=True
    attach(model);live.policy.install(model);live.policy.select(model,"pure_lora","new")
    builder=FrozenFeatures(FrozenVisual(model,snapshot,synch_repo,synch_weight,cfg))
    ref=SimpleNamespace(model=model,builder=builder,loader=load_window,peak=peak_cells,morphology=morphology,
                        binding={"native_weight_identity":identity})
    opt,groups=live.policy.optimizer_preflight(model,"pure_lora")
    params={n:v for n,v in model.named_parameters() if v.requires_grad}
    if opt.state or sum(v.numel() for v in params.values())!=12754944 or not all(live.policy.language_name(n) for n in params):
        raise ValueError("Unexpected trainable tensors or nonempty optimizer")
    random.seed(START);torch.manual_seed(START);torch.cuda.manual_seed_all(START)
    return torch,live,ref,opt,groups,params,tensor_sha,timing_reference
