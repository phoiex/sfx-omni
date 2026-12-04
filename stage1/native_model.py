"""Native LFM3 with fresh fast-language input and the two inherited timing modules."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

REVISION = "21d75123f86c1f7ffb4bef1ea202710c4e7ebe67"
RAW_MODEL_SHA = "76c0ec2c3e27832fb19f886d5eb0afe37f03c5c32c4a796a7ce08cef119d2763"
OLD_SHA = "8d06c589abddaa36069fa15ef0726cb7157965abe04a0d1c042e61ebeeca5c73"
EXPORTED_OLD_SHA = "5fc475746d5ae99c5482356a333c6f0dc6da34566db4f38e10b02fcd9e154851"
SYNCH_SHA = "8aff082f2df5c3bc52759db0c865c7ee772ae6400b860d1b7e90413f2defb67c"
WIDTH = 2048
TIMING_KEYS = {
    "timing_sync.weight", "timing_sync.bias",
    "timing_head.shared.weight", "timing_head.shared.bias", "timing_head.output.weight", "timing_head.output.bias",
    "timing_head.dilated.weight", "timing_head.dilated.bias",
}
ATTN = {"q_proj", "k_proj", "v_proj", "o_proj"}
CONV = {"in_proj", "out_proj"}
FFN = {"w1", "w2", "w3"}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_sha(x):
    return hashlib.sha256(memoryview(x.detach().cpu().contiguous().view(torch.uint8).numpy())).hexdigest()


class LowRank(nn.Module):
    def __init__(self, original, rank):
        super().__init__()
        self.base = original
        self.rank = rank
        self.enabled = True
        self.a = nn.Parameter(torch.empty(rank, original.in_features, device=original.weight.device))
        self.b = nn.Parameter(torch.zeros(original.out_features, rank, device=original.weight.device))
        nn.init.kaiming_uniform_(self.a, a=5**0.5)

    def forward(self, x):
        result = self.base(x)
        if not self.enabled:
            return result
        return result + (2.0 * F.linear(F.linear(x, self.a), self.b)).to(result.dtype)


class FastLanguage(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(1536, WIDTH)
        self.out_proj = nn.Linear(WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.conv = nn.Conv1d(WIDTH, WIDTH, kernel_size=3, padding=1, groups=WIDTH)
        self.time = nn.Linear(5, WIDTH, bias=False)
        self.start = nn.Parameter(torch.empty(1, WIDTH))
        self.end = nn.Parameter(torch.empty(1, WIDTH))
        self.scale_logit = nn.Parameter(torch.tensor(math.log(.1/.9)))
        nn.init.normal_(self.start, std=.02)
        nn.init.normal_(self.end, std=.02)

    def forward(self, fast, pts, duration_s, visual, *, audit=False):
        x = self.norm(self.out_proj(F.gelu(self.in_proj(fast))))
        if not math.isfinite(duration_s) or duration_s<=0:
            raise ValueError("Fast-language encoding needs a known positive window duration")
        u = (pts.float()/duration_s).clamp(0,1)
        phase = u * (2*math.pi)
        time = torch.stack((2*u-1, phase.sin(), phase.cos(), (2*phase).sin(), (2*phase).cos()), -1)
        values = x + self.conv(x.T.unsqueeze(0))[0].T + self.time(time)
        # Match a learned fraction of the actual native visual embedding scale.
        # Bounding the relative positional inputs and the embedding RMS are separate operations.
        visual_rms = visual.detach().float().square().mean().sqrt().clamp_min(1e-6)
        scale = visual_rms * self.scale_logit.sigmoid()
        def normalized(z):
            rms = z.float().square().mean().add(1e-12).sqrt()
            return (z.float() * (scale/rms)).to(x.dtype)
        start, signal, end = (normalized(z) for z in (self.start,values,self.end))
        receipt=None
        if audit:
            rms=lambda z:float(z.detach().float().square().mean().sqrt())
            receipt={"duration_s":duration_s,"window_pts_s":pts.detach().tolist(),
                     "normalized_minmax":[float(u.min()),float(u.max())],
                     "time_feature_abs_max":float(time.abs().max()),"time_feature_sha256":tensor_sha(time),
                     "visual_rms":float(visual_rms),"trainable_relative_gain":float(self.scale_logit.detach().sigmoid()),
                     "block_rms":{"start":rms(start),"fast_content":rms(signal),"end":rms(end)},
                     "block_sha256":{"start":tensor_sha(start),"fast_content":tensor_sha(signal),"end":tensor_sha(end)}}
        return start, signal, end, receipt


@dataclass
class Visual:
    tokens: torch.Tensor
    counts: tuple
    source_pts: tuple


@dataclass
class Case:
    identity: str
    fast: torch.Tensor
    fast_pts: torch.Tensor
    global_view: Visual
    local_view: Visual
    target_pts: torch.Tensor
    video_mask: torch.Tensor
    onset_targets: torch.Tensor
    onset_mask: torch.Tensor
    activity_targets: torch.Tensor
    activity_mask: torch.Tensor
    onset_event_count: int
    language_task: str | None
    target_en: str | None
    focus_s: tuple | None
    duration_s: float


def layers_with_lora(lm):
    sites = []
    for idx, layer in enumerate(lm.layers):
        kind = lm.config.layer_types[idx]
        rank = 8 if idx < 10 else 16
        groups = (("conv", CONV), ("feed_forward", FFN)) if kind == "conv" else (
            ("self_attn", ATTN), ("feed_forward", FFN))
        for name, expected in groups:
            module = getattr(layer, name)
            found = {k for k, v in module.named_children() if isinstance(v, nn.Linear)}
            # Keep the native attention modulation unchanged; the four
            # attention projections are the adapted matrices.
            frozen = {"gate_proj"} if name == "self_attn" else set()
            if found != expected|frozen:
                raise ValueError(f"Actual {idx}/{kind} {name} linear layout {found} differs from {expected}")
            for target in sorted(expected):
                original = getattr(module, target)
                wrapper = LowRank(original, rank)
                setattr(module, target, wrapper)
                sites.append({"layer": idx, "type": kind, "module": f"{name}.{target}", "rank": rank,
                              "shape": list(original.weight.shape), "parameters": wrapper.a.numel() + wrapper.b.numel(),
                              "other_frozen_linears":sorted(frozen)})
    if len(lm.layers) != 24:
        raise ValueError("LFM3 language layer count is not 24")
    return sites


class Stage1(nn.Module):
    def __init__(self, components, tokenizer, legacy_support, old_export):
        super().__init__()
        self.encoder = nn.ModuleDict(components).eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.timing_sync = nn.Linear(1536, WIDTH)
        self.timing_head = legacy_support.DilatedTimingHead(WIDTH)
        self.old_position = legacy_support.position_encoding
        self.interp_pts = legacy_support.interp_pts
        self.fast_lang = FastLanguage()
        self.context_norm = nn.LayerNorm(WIDTH)
        self.context_projector = nn.Linear(WIDTH, WIDTH, bias=False)
        nn.init.zeros_(self.context_projector.weight)
        self.transfer = self.load_timing(old_export)
        self.sites = layers_with_lora(self.lm)
        self.text_head = nn.Linear(WIDTH, self.embedding.num_embeddings, bias=False, device="meta")
        self.text_head.weight = self.embedding.weight
        self.text_head.requires_grad_(False)
        self.visual_head = self.prompt_parts(None)[0][0]
        self.audit_fast_clock = False

    @property
    def lm(self):
        return self.encoder["language_model"]

    @property
    def embedding(self):
        return self.lm.get_input_embeddings()

    def load_timing(self, path):
        from safetensors import safe_open
        if digest(path) != EXPORTED_OLD_SHA:
            raise ValueError("The previous joint inference export does not have its verified SHA")
        new = {k: v for k, v in self.state_dict().items() if k.startswith(("timing_sync.", "timing_head."))}
        if set(new) != TIMING_KEYS:
            raise ValueError("Timing parameters differ from the intended 8-key allowlist")
        proof = {}
        with safe_open(str(path), framework="pt", device="cpu") as f, torch.no_grad():
            meta=f.metadata()
            if (meta["source_checkpoint_sha256"],meta["step"],meta["arm"])!=(OLD_SHA,"1000","joint"):
                raise ValueError("Earlier export does not bind the official joint step1000")
            old = {k for k in f.keys() if k.startswith(("timing_sync.", "timing_head."))}
            if old != TIMING_KEYS:
                raise ValueError("The archived joint export has a different timing schema")
            for name, value in new.items():
                archived = f.get_tensor(name)
                if archived.shape != value.shape or archived.dtype != value.dtype:
                    raise ValueError(f"Timing shape/dtype mismatch at {name}")
                value.copy_(archived)
                proof[name] = {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": tensor_sha(value)}
        return proof

    @contextmanager
    def lora_disabled(self):
        modules = [m for m in self.lm.modules() if isinstance(m, LowRank)]
        old = [m.enabled for m in modules]
        try:
            for m in modules:
                m.enabled = False
            yield
        finally:
            for m,value in zip(modules,old,strict=True):
                m.enabled = value

    def parameter_groups(self, lr):
        families = {
            "lora_00_09": .3, "lora_10_23": 1., "fast_language": 1., "context": 1.,
            "timing_sync": .1, "timing_head": .1,
        }
        bins = {name: [] for name in families}
        names = {name: [] for name in families}
        for pname, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if pname.startswith("encoder.language_model.layers.") and pname.endswith((".a", ".b")):
                name = "lora_00_09" if int(pname.split(".")[3]) < 10 else "lora_10_23"
            elif pname.startswith("fast_lang."):
                name = "fast_language"
            elif pname.startswith("context_"):
                name = "context"
            elif pname.startswith(("timing_sync.", "timing_head.")):
                name = pname.split(".", 1)[0]
            else:
                raise ValueError(f"Unexpected trainable parameter {pname}")
            bins[name].append(p)
            names[name].append(pname)
        optimizer = [{"name": key, "lr": lr*scale, "params": bins[key]} for key, scale in families.items()]
        return optimizer, names

    def ids(self, text):
        return torch.tensor(self.tokenizer.encode(text, add_special_tokens=False),
                            dtype=torch.long, device=self.embedding.weight.device)

    def text(self, string):
        return self.embedding(self.ids(string))

    def visual(self, view, offset):
        if not view.counts:
            return [], []
        if sum(view.counts) != len(view.tokens) or len(view.counts) != len(view.source_pts):
            raise ValueError("Native projected visual tokens do not match their PTS pairs")
        result, clock = [], []
        for tokens, pts in zip(view.tokens.split(view.counts), view.source_pts, strict=True):
            center = (pts[0] + pts[1]) / 2.0
            coarse=f"<{center:.1f} seconds>"
            precise=f" [frames {pts[0]*1000:.3f} ms, {pts[1]*1000:.3f} ms]"
            ids=self.ids(coarse+precise+"<|media_start|>")
            leading=self.embedding(ids)
            ending=self.text("<|media_end|>")
            result.extend((leading,tokens,ending))
            if self.audit_fast_clock:
                clock.append({"input_slice":[offset,offset+len(ids)],"tag_token_ids":ids.tolist(),
                              "native_coarse":coarse,"exact_source_ms":precise,"source_window_pts_s":list(pts),
                              "span_ms":(pts[1]-pts[0])*1000})
            offset+=len(leading)+len(tokens)+len(ending)
        return result,clock

    def verify_clock_tokens(self, inputs, rows):
        for row in rows:
            lo,hi=row["input_slice"]
            ids=torch.tensor(row["tag_token_ids"],dtype=torch.long,device=inputs.device)
            expected=self.embedding(ids).to(inputs.dtype)
            if not torch.equal(expected,inputs[lo:hi]):
                raise RuntimeError("Source PTS tokens are not at the claimed offsets in the actual LM input")
            row["actual_embedding_sha256"]=tensor_sha(inputs[lo:hi])

    def prompt_parts(self, focus, task=None):
        if focus is None:
            fragment = "Across the video"
        elif focus[1] is None:
            fragment = f"At {focus[0]:.3f} seconds"
        else:
            fragment = f"From {focus[0]:.3f} to {focus[1]:.3f} seconds"
        if task=="general":
            question=("Briefly describe the scene and the main actions visible across the video in natural English. "
                      "Mention visible objects and interactions. Leave uncertain details open.")
        else:
            question = (
                f"{fragment}, give one short, natural English sound-effects search description supported by the visible action. "
                "If the action or sound cannot be worked out from the picture, say so. Mention material only if clear."
            )
        marker = "STAGE1_VISUAL_INSERT"
        chat = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": marker + "\n" + question}], tokenize=False, add_generation_prompt=True)
        if chat.count(marker) != 1:
            raise ValueError("Native chat layout lacks a unique visual insert")
        return chat.split(marker), question

    def lm_forward(self, x):
        return self.lm(inputs_embeds=x.unsqueeze(0), attention_mask=torch.ones((1, len(x)), device=x.device,
                       dtype=torch.long), use_cache=False, return_dict=True).last_hidden_state[0]

    def teacher_ids(self, target):
        if target is None:
            return self.ids("")
        if not target.strip() or "<|" in target or "|>" in target:
            raise ValueError("Invalid assistant target")
        eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        ids = torch.cat((self.ids(target.strip()), self.ids("<|im_end|>")))
        if len(ids) > 97 or ids[-1] != eos:
            raise ValueError("Assistant target exceeds the fixed target budget or lacks its EOS")
        return ids

    def timing(self, case, context=None):
        fast = self.timing_sync(case.fast)
        base = fast + self.old_position(case.fast_pts, fast.shape[-1], fast.dtype)
        delta = torch.zeros_like(base) if context is None else self.context_projector(self.context_norm(context))
        aligned = self.interp_pts(base + delta, case.fast_pts, case.target_pts)
        logits = self.timing_head(aligned.unsqueeze(0), case.video_mask.unsqueeze(0))[0]
        return logits, delta

    def visual_prefix(self, case):
        # This path never reads the event focus, local tokens or any text answer.
        dtype = self.embedding.weight.dtype
        start,fast,end,clock=self.fast_lang(case.fast,case.fast_pts,case.duration_s,case.global_view.tokens,
                                           audit=self.audit_fast_clock)
        head=self.text(self.visual_head)
        global_parts,global_clock=self.visual(case.global_view,len(head))
        visual = [head,*global_parts,start]
        first_fast = sum(len(x) for x in visual)
        visual.extend((fast,end))
        last_fast = first_fast + len(case.fast)
        prefix=torch.cat([t.to(dtype) for t in visual],dim=0)
        self.verify_clock_tokens(prefix,global_clock)
        if clock is not None:
            clock["global_source_frames"]=global_clock
        return prefix, first_fast, last_fast, clock

    def language_prefix(self, case, visual):
        (_, tail), _ = self.prompt_parts(case.focus_s,case.language_task)
        local,clock=self.visual(case.local_view,len(visual))
        parts = [visual,*local,self.text(tail)]
        prefix=torch.cat([t.to(visual.dtype) for t in parts],dim=0)
        self.verify_clock_tokens(prefix,clock)
        return prefix,clock

    def forward(self, case, teacher=None, *, timing_only=False):
        visual, first_fast, last_fast, clock = self.visual_prefix(case)
        visual_states = self.lm_forward(visual)
        logits, delta = self.timing(case, visual_states[first_fast:last_fast])
        tokens_in_language = 0
        if timing_only or (teacher is None and case.target_en is None):
            text_ids = self.ids("")
            text_state = visual_states[-1:]
        else:
            prefix,local_clock = self.language_prefix(case,visual)
            if clock is not None:
                clock["local_source_frames"]=local_clock
            text_ids = self.teacher_ids(case.target_en) if teacher is None else teacher
            language_input = torch.cat((prefix,self.embedding(text_ids)),dim=0)
            hidden = self.lm_forward(language_input)
            tokens_in_language = len(language_input)
            first = len(prefix)-1
            text_state = hidden[first:first+max(1,len(text_ids))]
        return {"timing": logits, "delta": delta, "answer_state": text_state, "answer_ids": text_ids,
                "fast_language_clock":clock,
                "layout": {"fast": len(case.fast), "global": len(case.global_view.tokens),
                           "local": len(case.local_view.tokens) if tokens_in_language else 0,
                           "lm": tokens_in_language, "timing_lm": len(visual)}}

    @torch.inference_mode()
    def generate(self, case, limit):
        eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        visual, _, _, clock = self.visual_prefix(case)
        prefix,local_clock = self.language_prefix(case,visual)
        tokens = []
        for _ in range(limit):
            # Current prompt excludes answer labels; tokens here are only model-generated.
            generated = torch.tensor(tokens, device=case.fast.device, dtype=torch.long)
            state = self.lm_forward(torch.cat((prefix,self.embedding(generated)),dim=0))[-1:]
            token = int(self.text_head(state).float().argmax())
            tokens.append(token)
            if token == eos:
                break
        result={"tokens":tokens,"stop":"eos" if tokens[-1]==eos else "limit",
                "raw_text":self.tokenizer.decode(tokens,skip_special_tokens=True)}
        if clock is not None:
            result["model_input_clock"]={**clock,"local_source_frames":local_clock,"teacher_tokens":0}
        return result


def init_model(snapshot, old_export, p11):
    snapshot = Path(snapshot)
    if snapshot.name != REVISION or digest(snapshot/"model.safetensors") != RAW_MODEL_SHA:
        raise ValueError("Model is not the pinned official LFM3 weights")
    sys.path.insert(0, str(p11/"src"))
    from official import load_components
    from fix_model import DilatedTimingHead, interp_pts, position_encoding
    from kernels import install_wide_training_route
    from profiler_gate import install_lm_attention_gate
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    components, receipt = load_components(snapshot, ("language_model", "vision_tower", "multi_modal_projector",
                                                       "audio_encoder", "audio_projector"))
    support = SimpleNamespace(DilatedTimingHead=DilatedTimingHead, interp_pts=interp_pts,
                              position_encoding=position_encoding)
    tok = AutoTokenizer.from_pretrained(str(snapshot), trust_remote_code=True, local_files_only=True)
    model = Stage1(components, tok, support, old_export).cuda().eval()
    receipt["width7_training_modules"] = install_wide_training_route(model.lm, set())
    native_attention = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
    install_lm_attention_gate()
    gated_lm_attention = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]

    def route_attention(module, *args, **kwargs):
        # Vision calls the registry with attention_mask as a keyword.
        # The existing LM gate is deliberately limited to its own signature.
        if type(module).__name__ == "Lfm3Attention":
            return gated_lm_attention(module, *args, **kwargs)
        return native_attention(module, *args, **kwargs)

    ALL_ATTENTION_FUNCTIONS.register("flash_attention_2", route_attention)
    support.raw_model_source = receipt
    return model, receipt
