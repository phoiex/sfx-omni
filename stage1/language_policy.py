"""Shared prompt, bridge path and language-only optimizer for this comparison."""
from types import MethodType

import language as signed

MAX_NEW_TOKENS = 128
CONCISE = "one or two concise, natural English sentences"
ARMS = ("bridge", "pure_lora")
RATES = {"lora_00_09":3e-5,"lora_10_23":3e-5,"fast_language":1e-4}
GROUP_SIZES = {"lora_00_09":3350528, "lora_10_23":9404416, "fast_language":7370753}


def prompt_parts(self, focus, task=None):
    if self._comparison_prompt == "old":
        return signed.prompt_parts(self, focus, task)
    _, old = signed.prompt_parts(self, focus, task)
    if old.count("natural English sentences") != 1:
        raise ValueError("The registered prompt does not have its expected sentence instruction")
    question = old.replace("natural English sentences", CONCISE, 1)
    marker = "STAGE1_VISUAL_INSERT"
    chat = self.tokenizer.apply_chat_template([{"role":"user","content":marker+"\n"+question}],
                                               tokenize=False,add_generation_prompt=True)
    if chat.count(marker)!=1:
        raise ValueError("Expected exactly one native visual insert")
    return chat.split(marker),question


def prefix(self, case):
    import torch

    if self._comparison_arm == "bridge":
        visual,first,last,clock = self._signed_visual_prefix(case)
        if last-first!=len(case.fast) or len(visual)<=last:
            raise ValueError("The real bridge path lost its expected content/end slots")
        start = int(self.fast_lang.start.shape[0])
        end = int(self.fast_lang.end.shape[0])
        layout={"visual_prefix_tokens":len(visual),"native_vision_tokens":len(case.global_view.tokens),
                "bridge_start_tokens":start,"bridge_content_tokens":last-first,"bridge_end_tokens":end,
                "bridge_content_range":[first,last]}
        return visual, first, last, (clock or {}) | {"layout":layout}

    # Native slow visual tokens and tags go directly to the language prefix.
    # This branch does not access the projection, learned bridge positions, or either marker.
    head=self.text(self.visual_head)
    pieces,stamps=self.visual(case.global_view,len(head))
    visual=torch.cat([p.to(self.embedding.weight.dtype) for p in (head,*pieces)],dim=0)
    self.verify_clock_tokens(visual,stamps)
    boundary=len(visual)
    layout={"visual_prefix_tokens":boundary,"native_vision_tokens":len(case.global_view.tokens),
            "bridge_start_tokens":0,"bridge_content_tokens":0,"bridge_end_tokens":0,"bridge_content_range":None}
    return visual,boundary,boundary,{"global_source_frames":stamps,"layout":layout}


def record_language_prefix(self, case, visual):
    out, local=self._signed_language_prefix(case,visual)
    self._comparison_prompt_prefix_length=len(out)
    return out,local


def install(model):
    # Signed generation retains greedy decode, exact tokens, EOS and the clock guard.
    model._signed_visual_prefix=model.visual_prefix
    model._signed_language_prefix=model.language_prefix
    model.visual_prefix=MethodType(prefix,model)
    model.language_prefix=MethodType(record_language_prefix,model)
    model.prompt_parts=MethodType(prompt_parts,model)
    select(model,"bridge","new")


def select(model,arm,prompt):
    if arm not in ARMS or prompt not in {"old","new"}:
        raise ValueError("Unknown registered model arm or prompt")
    model._comparison_arm=arm
    model._comparison_prompt=prompt
    model.visual_head=model.prompt_parts(None)[0][0]


def language_name(name):
    return name.startswith("encoder.language_model.layers.") and name.endswith((".a",".b"))


def optimizer_preflight(model, arm):
    """Return the real groups and empty AdamW on the actual model objects. Never take an update here."""
    import torch

    if arm not in ARMS:
        raise ValueError("Unknown optimizer arm")
    actual=dict(model.named_parameters())
    for name,p in actual.items():
        p.requires_grad_(language_name(name) or (arm=="bridge" and name.startswith("fast_lang.")))
    all_groups,names=model.parameter_groups(1e-4)
    wanted={k for k in RATES if arm=="bridge" or k!="fast_language"}
    groups=[dict(g,lr=RATES[g["name"]]) for g in all_groups if g["name"] in wanted]
    if {g["name"] for g in groups}!=wanted:
        raise ValueError("Missing real language parameter group")
    opt=torch.optim.AdamW(groups,weight_decay=.01,fused=True)
    active={id(p) for p in actual.values() if p.requires_grad}
    members=[p for g in opt.param_groups for p in g["params"]]
    if set(map(id,members))!=active or len(set(map(id,members)))!=len(members) or opt.state:
        raise ValueError("AdamW does not match the exact live parameter identities")
    for g in opt.param_groups:
        name=g["name"]
        if [id(actual[k]) for k in names[name]]!=[id(p) for p in g["params"]] or g["lr"]!=RATES[name]:
            raise ValueError("Ordered actual optimizer members or rate differ")
        if sum(p.numel() for p in g["params"])!=GROUP_SIZES[name]:
            raise ValueError("Unexpected language parameter count")
    return opt,{g["name"]:{"lr":g["lr"],"weight_decay":g["weight_decay"],"fused":g["fused"],"names":names[g["name"]],
                 "tensors":len(names[g["name"]]),"parameters":GROUP_SIZES[g["name"]]} for g in opt.param_groups}


def teacher_forward(model,case,teacher):
    if model._comparison_prompt!="new":
        raise ValueError("Only the new shared prompt is permitted for the next training preflight")
    return signed.teacher_forward(model,case,teacher)
