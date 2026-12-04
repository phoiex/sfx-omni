"""Shared natural-language interface for train, validation, and free video inference."""
from collections import Counter
from contextlib import contextmanager
import re
from types import MethodType

NO_EVENT = "No distinct sound-producing action is visible."
OCCLUDED = "The sound source cannot be determined from the visible evidence."
RATES = {"lora_00_09":3e-5,"lora_10_23":3e-5,"fast_language":1e-4}
LEADING_CLOCK = re.compile(r"^\s*(?:[\[<]|(?:\d+(?:\.\d+)?\s*(?:ms\b|seconds?\b)|\d{1,2}:\d{2}))",re.I)
CLOCK_ONLY = re.compile(
    r"^\s*(?:(?:[\[<](?:frames?\s*)?)?(?:\d+(?:[.:]\d+)?\s*(?:ms|s|seconds?)?(?:\s*(?:,|[-–]|to)\s*|\s*)?)+(?:[\]>])?[.!]?\s*)+$",re.I)


def frame_markers(pts):
    # Keep the native coarse marker and both true PTS to microsecond precision.
    center=(pts[0]+pts[1])/2
    return f"<{center:.1f} seconds>", f" (source times {pts[0]:.6f} and {pts[1]:.6f} seconds)"


def prompt_parts(self, focus, task=None):
    if focus is None:
        location="Across the video"
    elif focus[1] is None:
        location=f"At {focus[0]:.3f} seconds"
    else:
        location=f"From {focus[0]:.3f} to {focus[1]:.3f} seconds"
    if task=="general":
        question=("Describe the visible scene and main actions in natural English sentences. "
                  "Use only visible evidence. Time markers locate images and are not part of the answer.")
    else:
        question=(f"{location}, say what visible action would produce a sound and describe that sound for an effects library. "
                  "Answer in natural English sentences. Name the acting object, what it acts on, and the result when clear. "
                  "Mention material only if visible. Time markers locate images and are not part of the answer. "
                  f"If the view is clear with no distinct audible event, say '{NO_EVENT}' "
                  f"If the action is hidden or its source cannot be identified, say '{OCCLUDED}'")
    marker="STAGE1_VISUAL_INSERT"
    chat=self.tokenizer.apply_chat_template([{"role":"user","content":marker+"\n"+question}],
                                          tokenize=False,add_generation_prompt=True)
    if chat.count(marker)!=1:
        raise ValueError("Expected one native visual insert")
    return chat.split(marker),question


def visual(self, view, offset):
    if not view.counts:
        return [],[]
    if sum(view.counts)!=len(view.tokens) or len(view.counts)!=len(view.source_pts):
        raise ValueError("Invalid native source pair layout")
    result,rows=[],[]
    for tokens,pts in zip(view.tokens.split(view.counts),view.source_pts,strict=True):
        coarse,precise=frame_markers(pts)
        ids=self.ids(coarse+precise+"<|media_start|>")
        leading=self.embedding(ids)
        ending=self.text("<|media_end|>")
        result.extend((leading,tokens,ending))
        if self.audit_fast_clock:
            rows.append({"input_slice":[offset,offset+len(ids)],"tag_token_ids":ids.tolist(),
                         "native_coarse":coarse,"exact_source_ms":precise,"source_window_pts_s":list(pts),
                         "span_ms":(pts[1]-pts[0])*1000})
        offset+=len(leading)+len(tokens)+len(ending)
    return result,rows


def classify_answer(raw):
    s=" ".join(raw.split())
    if not s or CLOCK_ONLY.fullmatch(s):
        return "invalid_empty_or_clock",None
    if LEADING_CLOCK.search(s) or re.search(r"\[(?:frames?\b|\s*\d)|<\d|\bsource times \d",s,re.I):
        return "invalid_clock_copy",None
    if s.casefold().rstrip(".")==NO_EVENT.casefold().rstrip("."):
        return "no_visible_trigger",None
    if s.casefold().rstrip(".")==OCCLUDED.casefold().rstrip("."):
        return "abstain_occluded",None
    if not re.search("[A-Za-z]",s):
        return "invalid_no_language",None
    return "description",raw


def generate(self, case, limit):
    import torch
    eos=self.tokenizer.convert_tokens_to_ids("<|im_end|>")
    with torch.inference_mode():
        visual, _, _, clock=self.visual_prefix(case)
        prefix,local=self.language_prefix(case,visual)
        tokens=[]
        blocked=[]
        for step in range(limit):
            generated=torch.tensor(tokens,device=case.fast.device,dtype=torch.long)
            state=self.lm_forward(torch.cat((prefix,self.embedding(generated))))[-1:]
            scores=self.text_head(state).float().flatten()
            token=int(scores.argmax())
            if step==0:
                # Suppress generation of clock syntax at onset, before any text is emitted.
                # Leave EOS available so honest empty answers stay visible as failures.
                def allowed(i):
                    first=self.tokenizer.decode([int(i)],skip_special_tokens=True).lstrip()
                    return i==eos or (first and (first[0].isalpha() or first[0] in "'\""))
                if not allowed(token):
                    original=token
                    for proposed in scores.topk(128).indices.tolist():
                        if allowed(proposed):
                            token=proposed
                            break
                    if not allowed(token):
                        raise ValueError("No admissible first natural-language token")
                    blocked.append({"position":step,"model_argmax":original,"emitted":token})
            tokens.append(token)
            if token==eos:
                break
        raw=self.tokenizer.decode(tokens,skip_special_tokens=True)
        route,query=classify_answer(raw)
        result={"tokens":tokens,"stop":"eos" if tokens[-1]==eos else "limit","raw_text":raw,
                "routing":route,"query_en":query,"clock_guard_decisions":blocked}
        if clock is not None:
            result["model_input_clock"]={**clock,"local_source_frames":local,"teacher_tokens":0}
        return result


def attach(model):
    model.prompt_parts=MethodType(prompt_parts,model)
    model.visual=MethodType(visual,model)
    model.generate=MethodType(generate,model)
    model.visual_head=model.prompt_parts(None)[0][0]


def freeze_temporal(model):
    for name,param in model.named_parameters():
        if name.startswith(("timing_sync.","timing_head.","context_")):
            param.requires_grad_(False)


def language_groups(model):
    groups, names = model.parameter_groups(1e-4)
    result=[dict(g,lr=RATES[g["name"]]) for g in groups if g["name"] in RATES]
    if {g["name"] for g in result}!=set(RATES) or not all(g["params"] for g in result):
        raise ValueError("Language-only group layout differs")
    active={id(p) for _,p in model.named_parameters() if p.requires_grad}
    members=[p for g in result for p in g["params"]]
    if set(map(id,members))!=active or len(members)!=len(active):
        raise ValueError("Optimizer must cover exactly the live language tensors")
    return result,{k:names[k] for k in RATES}


def teacher_forward(model, case, teacher):
    """Apply actual answer-only CE tokens including EOS; no temporal gradients."""
    import torch
    if len(teacher)==0 or int(teacher[-1])!=model.tokenizer.convert_tokens_to_ids("<|im_end|>"):
        raise ValueError("Language CE requires a target ending in EOS")
    visual, _, _, _=model.visual_prefix(case)
    prefix, _=model.language_prefix(case,visual)
    # Causal shift: start at the last prompt state, stop before the teacher EOS.
    language_input=torch.cat((prefix,model.embedding(teacher[:-1])),dim=0)
    state=model.lm_forward(language_input)[len(prefix)-1:]
    if len(state)!=len(teacher):
        raise ValueError("Assistant token mask and causal shift differ")
    return model.text_head(state).float()


def timing_reference(model, case):
    import torch
    # Never read the changing language path. Release only these two frozen logits columns.
    with torch.inference_mode():
        logits,residual=model.timing(case,None)
    if residual.count_nonzero().item() or not torch.isfinite(logits).all().item():
        raise ValueError("Nonzero context or nonfinite frozen timing")
    return logits
