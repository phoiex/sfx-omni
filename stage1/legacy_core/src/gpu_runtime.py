"""Identify the actual CUDA device and compiled binary ABI used by all gates."""
import hashlib
import importlib.util
import platform
import subprocess
import sys

import torch

from hashlib import file_digest


def sha(path):
    with open(path,'rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()



def runtime_signature():
    import flash_attn
    import causal_conv1d

    libraries = {}
    for name in ("flash_attn_2_cuda", "causal_conv1d_cuda"):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin:
            raise ValueError(f"Missing imported binary: {name}")
        libraries[name] = {"path": spec.origin, "sha256": sha(spec.origin)}
    prop = torch.cuda.get_device_properties(0)
    command = ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"]
    identity = subprocess.check_output(command, text=True).splitlines()[0]
    return {
        "device": prop.name, "capability": [prop.major, prop.minor], "vram_bytes": prop.total_memory,
        "device_driver_binding": hashlib.sha256(identity.encode()).hexdigest(),
        "cpu_arch": platform.machine(), "python_abi": sys.implementation.cache_tag,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "torch_cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
        "flash_python": getattr(flash_attn, "__version__", None),
        "conv_python": getattr(causal_conv1d, "__version__", None), "binary_locks": libraries,
    }


def forbid_processes(*args, **kwargs):
    raise RuntimeError("A per-step subprocess attempted to start during cached feature training")
