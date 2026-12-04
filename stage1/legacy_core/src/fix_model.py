"""Approved legacy temporal components used by the readout and timing warm start."""
import torch
from torch import nn
from torch.nn import functional as F
from model import SlowFast, TimingHead, interp_pts, position_encoding

class DilatedTimingHead(TimingHead):
    """A bidirectional kernel-5/3/3 head, with a zero-initialized dilation-2 residual."""

    def __init__(self, channels):
        super().__init__(channels)
        self.dilated = nn.Conv1d(128, 128, kernel_size=3, dilation=2, padding=2)
        nn.init.zeros_(self.dilated.weight)
        nn.init.zeros_(self.dilated.bias)

    def forward(self, seq, context_mask):
        mask = context_mask[:, None]
        hidden = F.silu(self.shared(seq.transpose(1, 2) * mask)) * mask
        hidden = hidden + self.dilated(hidden) * mask
        return self.output(hidden).transpose(1, 2)


class ResidualSlowFast(SlowFast):
    def __init__(self, legacy, hidden=2048, fast_channels=1536):
        super().__init__(legacy.arm, legacy.lm, legacy.text_head, legacy.visual_projector,
                         legacy.audio_projector, hidden=hidden, fast_channels=fast_channels)
        self.timing_head = DilatedTimingHead(hidden)
        self.last_context_energy = {}
        if self.arm == "joint":
            # The inherited joint projection serves the inherited language function.
            # A separate inherited fast projection is the independent timing baseline.
            self.timing_sync = nn.Linear(fast_channels, hidden)
            self.context_norm = nn.LayerNorm(hidden)
            self.context_projector = nn.Linear(hidden, hidden, bias=False)
            nn.init.zeros_(self.context_projector.weight)

    @property
    def timing_projection(self):
        return self.timing_sync if self.arm == "joint" else self.sync_projector

    def visual_timing(self, samples, contextual=None):
        selected = []
        contexts = {} if contextual is None else {sample.identity: values for sample, values, _ in contextual}
        for sample in samples:
            if not sample.fast.numel():
                continue
            base = self.timing_projection(sample.fast)
            base = base + position_encoding(sample.fast_pts, base.shape[-1], base.dtype)
            if self.arm == "joint":
                delta = self.context_projector(self.context_norm(contexts[sample.identity]))
                if delta.shape != base.shape:
                    raise ValueError("LM context and fast features must share the native fast clock")
                with torch.no_grad():
                    # A fast token counts when its center lies in an observed
                    # 25 Hz frame cell, before batch padding and interpolation.
                    cell = torch.searchsorted(sample.target_pts, sample.fast_pts, right=True)-1
                    ix = cell.clamp(min=0, max=len(sample.target_pts)-1)
                    valid = (cell>=0) & sample.video_mask[ix] & (sample.fast_pts < sample.target_pts[ix]+.04)
                    self.last_context_energy[sample.identity] = torch.stack((
                        (delta.float().square() * valid[:, None]).sum(),
                        (base.float().square() * valid[:, None]).sum(),
                        valid.sum().to(torch.float32) * base.shape[-1],
                    ))
                base = base + delta
            selected.append((sample, interp_pts(base, sample.fast_pts, sample.target_pts)))
        if not selected:
            return []
        seq = nn.utils.rnn.pad_sequence([x for _, x in selected], batch_first=True)
        mask = nn.utils.rnn.pad_sequence([r.video_mask for r, _ in selected], batch_first=True)
        out = self.timing_head(seq, mask)
        return [(sample, out[i, :sample.target_pts.numel()]) for i, (sample, _) in enumerate(selected)]

    def forward(self, samples):
        self.last_layout = []
        self.last_context_energy = {}
        if self.arm == "joint":
            timeline, states, labels = self._language(samples)
            timing = self.visual_timing(samples, timeline)
        else:
            states = labels = None
            timing = self.visual_timing(samples)
            self.last_layout = [
                {"id": sample.identity, "fast_native": len(sample.fast), "lm_tokens": None}
                for sample in samples if sample.fast.numel()
            ]
        groups = [(sample.task, sample.answer_ids.numel()) for sample in samples
                  if self.arm == "joint" and sample.answer_ids.numel()]
        return {"timing": timing, "text_states": states, "text_labels": labels,
                "text_head": self.text_head, "text_groups": groups}


def copy_trainable(target, source, names):
    with torch.no_grad():
        for name in sorted(names):
            p = target[name]
            value = source[name]
            if value.shape != p.shape or value.dtype != p.dtype:
                raise ValueError(f"Incompatible inherited tensor: {name}")
            p.copy_(value)
