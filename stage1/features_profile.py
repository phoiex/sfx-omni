"""Native-weight CUDA precision for the frozen visual and motion towers."""

PROFILE = {
    "name": "frozen-native-dtypes-v1",
    "slow_and_synchformer_cuda_autocast": "disabled",
    "timing_and_language_cuda_autocast": "bfloat16",
    "autocast_cache": False,
}


class FrozenFeatures:
    """Keep CUDA autocast at the boundary even when the caller runs in BF16."""

    def __init__(self, original, *, probe_motion_bf16=False):
        self.original = original
        self.cfg = original.cfg
        self.probe_motion_bf16 = probe_motion_bf16

    def slow(self, *args):
        import torch

        with torch.autocast("cuda", enabled=False, cache_enabled=False):
            return self.original.slow(*args)

    def motion(self, *args):
        import torch

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.probe_motion_bf16, cache_enabled=False):
            return self.original.motion(*args)

    def __call__(self, row, decoded):
        from features import FrozenVisual

        return FrozenVisual.__call__(self, row, decoded)
