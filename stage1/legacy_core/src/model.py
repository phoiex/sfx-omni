"""Preprojector inputs, slow→fast prefix packing and the three ablation arms."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("slow", "fast", "joint")


def position_encoding(seconds, channels, dtype):
    frequency = torch.exp(torch.arange(0, channels, 2, device=seconds.device).float()
                          * (-9.21034037197618 / channels))
    phase = seconds.float().unsqueeze(-1) * 25 * frequency
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2).to(dtype)


def interp_pts(values, source, target):
    if values.ndim != 2 or source.ndim != 1 or target.ndim != 1 or values.shape[0] != source.numel():
        raise ValueError("Mismatched feature/PTS shapes")
    if source.numel() == 1:
        return values.expand(target.numel(), -1)
    if source.numel() < 1 or torch.any(source.diff() <= 0):
        raise ValueError("Expected strictly increasing, non-empty feature PTS")
    right = torch.searchsorted(source, target).clip(1, source.numel()-1)
    left = right - 1
    weight = ((target - source[left]) / (source[right] - source[left])).clamp(0, 1)[:, None].to(values.dtype)
    return values[left] + weight * (values[right] - values[left])


class TimingHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.shared = nn.Conv1d(channels, 128, kernel_size=5, padding=2)
        self.output = nn.Conv1d(128, 2, kernel_size=3, padding=1)

    def forward(self, seq, context_mask):
        seq = seq.transpose(1,2) * context_mask[:, None]
        intermediate = F.silu(self.shared(seq)) * context_mask[:, None]
        return self.output(intermediate).transpose(1,2)


@dataclass
class Sample:
    """One already-cropped, locked sample. Media tensors are raw frozen features."""
    identity: str
    parent: str
    task: str
    prefix_ids: torch.Tensor
    suffix_ids: torch.Tensor
    answer_ids: torch.Tensor
    fast: torch.Tensor
    fast_pts: torch.Tensor
    slow: torch.Tensor
    slow_counts: torch.Tensor
    slow_pts: torch.Tensor
    audio: torch.Tensor
    zero_audio: torch.Tensor
    target_pts: torch.Tensor
    video_mask: torch.Tensor
    onset_targets: torch.Tensor
    onset_mask: torch.Tensor
    activity_targets: torch.Tensor
    activity_mask: torch.Tensor
    onset_event_count: int = 0
    auxiliary_background: bool = False

    def to(self, device):
        return Sample(*(getattr(self, f).to(device, non_blocking=True) if isinstance(getattr(self, f),torch.Tensor)
                        else getattr(self,f) for f in self.__dataclass_fields__))


class SlowFast(nn.Module):
    def __init__(self, arm, lm=None, text_head=None, visual_projector=None, audio_projector=None, hidden=2048,
                 fast_channels=1536):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.lm = lm
        self.text_head = text_head
        self.visual_projector = visual_projector
        self.audio_projector = audio_projector
        if arm == "fast" and any(x is not None for x in (lm, text_head, visual_projector, audio_projector)):
            raise ValueError("Fast-only must completely bypass LFM3")
        if arm != "fast" and any(x is None for x in (lm, text_head, visual_projector, audio_projector)):
            raise ValueError("Language arms need frozen LM plus fully trainable projectors")
        self.sync_projector = nn.Linear(fast_channels, hidden) if arm in ("fast","joint") else None
        self.timing_head = TimingHead(hidden)

    def forward(self, samples):
        self.last_layout = []
        if self.arm == "fast":
            selected = []
            for sample in samples:
                if sample.fast.numel():
                    x = self.sync_projector(sample.fast)
                    x = x + position_encoding(sample.fast_pts, x.shape[-1], x.dtype)
                    selected.append((sample, x, sample.fast_pts))
                    self.last_layout.append({"id":sample.identity,"fast_native":len(x),"lm_tokens":None})
            logits, labels = None, None
        else:
            selected, logits, labels = self._language(samples)
        timing = []
        if selected:
            all_aligned = [
                interp_pts(states, pts, sample.target_pts)
                for sample,states,pts in selected
            ]
            seq = nn.utils.rnn.pad_sequence(all_aligned, batch_first=True)
            mask = nn.utils.rnn.pad_sequence([sample.video_mask for sample,_,_ in selected], batch_first=True)
            out = self.timing_head(seq, mask)
            timing = [(sample, out[i,:sample.target_pts.numel()]) for i,(sample,_,_) in enumerate(selected)]
        return {"timing":timing,"text_states":logits,"text_labels":labels,"text_head":self.text_head}

    def _language(self, samples, last_only=False):
        embedding = self.lm.get_input_embeddings()
        rows, positions = [], []
        for sample in samples:
            # Context order: task instruction prefix, frozen visual/audio carriers,
            # instruction suffix/assistant boundary, and lastly any answer.
            parts = [embedding(sample.prefix_ids)]
            start = len(parts[0])
            slow_n = 0
            if sample.slow.numel():
                visual = self.visual_projector(sample.slow)
                slow_n = visual.shape[0]
                if int(sample.slow_counts.sum()) != slow_n:
                    raise ValueError("Official slow projector merge and group lengths disagree")
                parts.append(visual)
            fast_n = 0
            if self.arm == "joint" and sample.fast.numel():
                fast = self.sync_projector(sample.fast)
                fast = fast + position_encoding(sample.fast_pts, fast.shape[-1], fast.dtype)
                parts.append(fast)
                fast_n = fast.shape[0]
            if sample.audio.numel():
                parts.append(self.audio_projector(sample.audio))
            parts.append(embedding(sample.suffix_ids))
            label_at = sum(len(x) for x in parts)
            if sample.answer_ids.numel():
                parts.append(embedding(sample.answer_ids))
            row = torch.cat([x.to(parts[0].dtype) for x in parts])
            rows.append(row)
            positions.append((start, slow_n, fast_n, label_at))
        lengths = torch.as_tensor([len(s) for s in rows], device=rows[0].device)
        # Single document per row, right-padded only. Passing the explicit padding
        # mask keeps invalid positions outside the official attention/conv path.
        x = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        mask = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        self.last_layout = [
            {"id":sample.identity,"slow_after_merge":positions[i][1],"fast_native":positions[i][2],
             "audio_tokens":len(sample.audio),"language_tokens":len(sample.prefix_ids)+len(sample.suffix_ids)+len(sample.answer_ids),
             "answer_tokens":len(sample.answer_ids),
             "lm_tokens":len(rows[i]),"lm_padded_tokens":x.shape[1],"padding_tokens":x.shape[1]-len(rows[i])}
            for i,sample in enumerate(samples)]
        out = self.lm(inputs_embeds=x, attention_mask=mask.long(), use_cache=False, return_dict=True)
        h = out.last_hidden_state
        if last_only:
            return self.text_head(h[torch.arange(len(rows),device=h.device),lengths-1])
        timeline, states_for_text, labels = [], [], []
        for i,(sample, (start, slow_n, fast_n, label_at)) in enumerate(zip(samples,positions)):
            if fast_n:
                timeline.append((sample,h[i,start+slow_n:start+slow_n+fast_n],sample.fast_pts))
            elif slow_n:
                groups = h[i,start:start+slow_n].split(sample.slow_counts.tolist())
                timeline.append((sample,torch.stack([v.mean(dim=0) for v in groups]),sample.slow_pts))
            if sample.answer_ids.numel():
                states_for_text.append(h[i,label_at-1:label_at-1+sample.answer_ids.numel()])
                labels.append(sample.answer_ids)
        return timeline, torch.cat(states_for_text) if labels else None, torch.cat(labels) if labels else None
