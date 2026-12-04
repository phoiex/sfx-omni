from packing import pack_case,CROP_SEED
import language_policy as policy
import bare_video as base


def prepare(ref,row,route,root):
    import torch
    from automatic_policy import apply_serving_policy
    from inputs import geometry_loader
    from language import timing_reference
    from native_model import tensor_sha

    media=row["media"]
    if row["target_en"] is not None:
        raise ValueError("Teacher text cannot enter endpoint evaluation/serving")
    if route=="bare":
        data=geometry_loader(ref.loader,media,root,CROP_SEED)
        case,packed=ref.builder(media|{"language_task":"event","target_en":None,"focus_s":None},data)
    else:
        case,packed,data=pack_case(ref.builder,ref.loader,row,root,with_decoded=True)
    if case.onset_mask.any().item() or case.activity_mask.any().item():
        raise ValueError("The evaluation path received timing teachers")
    t=timing_reference(ref.model,case)
    base_case=case
    trace=None
    if route in {"automatic","bare"}:
        case,packed,trace=apply_serving_policy(ref.model,ref.builder,case,packed,data,row,
                                               "old",ref.peak,ref.morphology,baseline_logits=t)
    proof={"video_sha256":media["video_sha256"],"decoded_rgb_sha256":tensor_sha(torch.as_tensor(data["rgb"])),
           "source_time_base":data["source_time_base"],"source_pts_ticks":data["source_pts_ticks"].tolist(),
           "crop":[float(data["crop_start_s"]),float(data["crop_end_s"])],
           "fast_sha256":tensor_sha(base_case.fast),"fast_pts_s":base_case.fast_pts.tolist(),
           "timing_sha256":tensor_sha(t),"timing_logits":t.float().tolist(),
           "target_pts_s":base_case.target_pts.tolist(),"video_valid":base_case.video_mask.tolist(),
           "proposals":trace["proposal"] if trace else None,"frame_sources":trace["frame_sources"] if trace else [],
           "actual_pairs":packed["global"]["pairs"] if case is not None else [],
           "slow_pack_sha256":packed["global"]["pack_sha256"] if case is not None else None,
           "actual_slow_token_sha256":tensor_sha(case.global_view.tokens) if case is not None else None}
    if case is not None and (len(proof["actual_pairs"])!=5 or packed["local"] or case.target_en is not None):
        raise ValueError("The native five-pair budget or the teacher-free contract changed")
    return case,base_case,proof


def generate(ref,case,tcase,proof,arm,prompt,limit):
    from language import timing_reference
    from native_model import tensor_sha

    model=ref.model
    policy.select(model,arm,prompt)
    t=timing_reference(model,tcase)
    if tensor_sha(t)!=proof["timing_sha256"] or t.float().tolist()!=proof["timing_logits"]:
        raise ValueError("Changing the language arm changed frozen timing")
    if case is None:
        return {"base_logits_sha256":tensor_sha(t),"query":None,"status":"no_automatic_proposal","prompt":None,
                "bridge_forward_calls":0,"max_new_tokens":limit}
    requests=[]
    def audit(_module,_args):
        requests.append(1)
    hook=model.fast_lang.register_forward_pre_hook(audit)
    try:
        q=model.generate(case,limit)
        prompt_parts,actual_prompt=model.prompt_parts(case.focus_s,case.language_task)
    finally:
        hook.remove()
    if len(requests)!=(1 if arm=="bridge" else 0):
        raise ValueError("The real language forward executed a different bridge path")
    actual=q["model_input_clock"]
    layout=actual["layout"]
    if arm=="pure_lora" and any(layout[f"bridge_{k}_tokens"] for k in ("start","content","end")):
        raise ValueError("The pure LoRA path contains bridge tokens")
    if arm=="bridge" and (layout["bridge_start_tokens"],layout["bridge_content_tokens"],layout["bridge_end_tokens"])!=(1,len(case.fast),1):
        raise ValueError("The connected path does not use the audited start/content/end")
    if actual["teacher_tokens"]!=0 or len(actual["global_source_frames"])!=5:
        raise ValueError("The real model input lost its visual clock or included teacher tokens")
    eos=model.tokenizer.convert_tokens_to_ids("<|im_end|>")
    tks=q["tokens"]
    if (q["stop"]!="eos" or (tks[-1]!=eos or eos in tks[:-1])) and not (q["stop"]=="limit" and len(tks)==limit and eos not in tks):
        raise ValueError("The actual stop does not correspond to EOS or the generation budget")
    if (policy.CONCISE in actual_prompt)!=(prompt=="new"):
        raise ValueError("The selected prompt family was not in the model invocation")
    return {"base_logits_sha256":tensor_sha(t),"query":q,"status":q["routing"],
            "prompt":actual_prompt,"prompt_text_token_ids":[model.ids(x).tolist() for x in prompt_parts],
            "actual_prefix_tokens":model._comparison_prompt_prefix_length,"bridge_forward_calls":len(requests),
            "max_new_tokens":limit}
