"""Blind comparison using four real, separately encoded audio slots."""
from dataclasses import dataclass
from importlib import import_module
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

K = 4
ACTIONS = ("select_1", "select_2", "select_3", "select_4", "generate")


@dataclass(frozen=True)
class BlindExample:
    slow: torch.Tensor
    fast: torch.Tensor
    fast_pts: torch.Tensor
    audio: tuple[torch.Tensor, ...]


def marginal_loss(logits, acceptable):
    if logits.ndim != 2 or logits.shape[1] != len(ACTIONS):
        raise ValueError("Expected five action logits")
    if acceptable.dtype != torch.bool or acceptable.shape != logits.shape:
        raise ValueError("Expected a Boolean acceptable-action mask")
    if not torch.all(acceptable.any(-1) & ~(acceptable[:, -1] & acceptable[:, :-1].any(-1))):
        raise ValueError("Each example must allow selection slots or generate")
    logits = logits.float()
    return (logits.logsumexp(-1) - logits.masked_fill(~acceptable, -torch.inf).logsumexp(-1)).mean()


def rejection_score(logits):
    return logits[..., -1].float() - logits[..., :-1].float().logsumexp(-1)


class BlindRouter(nn.Module):
    """Frozen audiovisual LM prefix with a shared learned scorer for each slot."""

    def __init__(self, base, tokenizer, position_encoding, hidden=2048, width=256):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.position_encoding = position_encoding
        prompt = ("<|im_start|>user\nLook at the video event and compare four candidate sounds. "
                  "Match to an audible candidate only if it would plausibly fit the visible event.\n")
        fragments = {
            "prefix": prompt,
            "visual_end": "\nEnd of video.\n",
            "audio_start": "\nCandidate audio:\n",
            "audio_end": "\nEnd of candidate audio.\n",
            "suffix": "\nChoose a plausible candidate or reject all four.<|im_end|>\n<|im_start|>assistant\n",
        }
        for key, string in fragments.items():
            ids = tokenizer.encode(string, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Empty prompt fragment: {key}")
            self.register_buffer(key, torch.tensor(ids, dtype=torch.long), persistent=False)
        self.target = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.context = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.sound = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.select = nn.Sequential(nn.Linear(4 * width, width), nn.GELU(), nn.Linear(width, 1))
        self.reject = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))

    def install_compiled_conv(self):
        """Reuse P1.1's compiled width-7 route for one right-padded document per row."""
        def build_forward(mask_states):
            def forward(module,hidden_states,past_key_values=None,attention_mask=None,seq_idx=None):
                if past_key_values is not None:
                    raise ValueError("The router encodes complete documents without a cache")
                # Input lengths and the trailing-only padding mask are constructed
                # in encode. Valid tokens cannot depend on any future padded cell.
                hidden_states=mask_states(hidden_states,attention_mask)
                left,gain,signal=module.in_proj(hidden_states).transpose(-1,-2).chunk(3,dim=-2)
                gated=left*signal
                if attention_mask is not None:
                    gated=gated*attention_mask[:,None,:].to(gated.dtype)
                value=gain*module._conv(gated)
                return module.out_proj(value.transpose(-1,-2).contiguous())
            return forward

        layers=[module for module in self.base.lm.modules() if type(module).__name__=="Lfm3ShortConv"]
        if len(layers)!=13:
            raise ValueError("Unexpected frozen language convolution layout")
        for module in layers:
            if module.conv_kernel_size!=7 or "_conv" not in module.__dict__:
                raise ValueError("Expected the inherited compiled width-7 implementation")
            helper=import_module(type(module).__module__).apply_mask_to_padding_states
            module.forward=MethodType(build_forward(helper),module)
        return len(layers)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def encode(self, batch):
        embed = self.base.lm.get_input_embeddings()
        tags = {key: embed(getattr(self, key)) for key in
                ("prefix", "visual_end", "audio_start", "audio_end", "suffix")}
        rows, indices, audio_pools, layouts = [], [], [], []
        for sample in batch:
            if len(sample.audio) != K or not sample.fast.numel() or not sample.slow.numel():
                raise ValueError("A blind example needs both visual streams and four audio streams")
            slow = self.base.visual_projector(sample.slow)
            fast = self.base.sync_projector(sample.fast)
            fast = fast + self.position_encoding(sample.fast_pts, fast.shape[-1], fast.dtype)
            parts = [tags["prefix"], slow, fast, tags["visual_end"]]
            cursor = sum(len(x) for x in parts)
            indices_row = [cursor - 1]
            spans, pools = [], []
            for audio in sample.audio:
                if audio.ndim != 2 or not len(audio):
                    raise ValueError("A candidate must have at least one valid encoded audio token")
                sound = self.base.audio_projector(audio)
                start = cursor + len(tags["audio_start"])
                spans.append((start, start + len(sound)))
                parts.extend((tags["audio_start"], sound, tags["audio_end"]))
                cursor = start + len(sound) + len(tags["audio_end"])
                indices_row.append(cursor - 1)
                pools.append(sound.float().mean(0))
            parts.append(tags["suffix"])
            rows.append(torch.cat([x.to(tags["prefix"].dtype) for x in parts]))
            indices.append([*indices_row, len(rows[-1])-1])
            audio_pools.append(torch.stack(pools))
            layouts.append({"slow_tokens":len(slow),"fast_tokens":len(fast),"audio_spans":spans,
                            "read_positions":indices[-1],"valid_tokens":len(rows[-1])})
        values = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        lengths = torch.tensor([len(row) for row in rows], device=values.device)
        mask = torch.arange(values.shape[1], device=values.device)[None] < lengths[:, None]
        output = self.base.lm(inputs_embeds=values, attention_mask=mask.long(),
                              use_cache=False, return_dict=True).last_hidden_state
        idx = torch.tensor(indices,device=values.device)
        hidden = output[torch.arange(len(batch),device=values.device)[:, None],idx].float()
        self.last_layout = [{**row,"padded_tokens":values.shape[1]} for row in layouts]
        return hidden, torch.stack(audio_pools)

    def forward(self, batch):
        hidden, pools = self.encode(batch)
        visual = self.target(hidden[:, 0])
        contextual = self.context(hidden[:, 1:K+1])
        acoustic = self.sound(pools)
        repeated = visual[:, None].expand_as(acoustic)
        candidates = self.select(torch.cat((repeated, contextual, acoustic, repeated*acoustic), -1)).squeeze(-1)
        reject = self.reject(torch.cat((visual, acoustic.amax(1), self.context(hidden[:, -1])), -1))
        return torch.cat((candidates,reject),-1)
