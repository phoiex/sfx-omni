"""Single production dispatch for the frozen old and onset-inside-segment policies."""
from segment_pairs import segment_pairs

POLICIES=("old", "new")
DEFAULT_POLICY="old"


def pick_automatic(policy, pts, indices, duration, proposal, uniform, distribute, old_pairs):
    if policy=="old":
        return old_pairs(pts,indices,duration,[q["interval_s"] for q in proposal["proposal"]["selected"]],
                         uniform,distribute)
    if policy=="new":
        return segment_pairs(pts,indices,duration,proposal,uniform,distribute,old_pairs)
    raise ValueError("Automatic inference requires an explicitly reviewed old or new policy")


def apply_serving_policy(model,builder,base,base_clock,decoded,row,policy,peak_fn,morph,*,baseline_logits=None):
    import torch
    from features import FrozenVisual, distribute_pairs, pair_plan
    from guided_builder import native_pack
    from language import timing_reference
    from native_model import tensor_sha
    from protocol import focused_pairs, proposals

    if policy not in POLICIES:
        raise ValueError("Unknown production automatic sampling policy")
    timing=timing_reference(model,base) if baseline_logits is None else baseline_logits
    grid,valid=base.target_pts.tolist(),base.video_mask.tolist()
    onset,activity=zip(*timing.float().sigmoid().tolist(),strict=True)
    duration=float(decoded["crop_end_s"])-float(decoded["crop_start_s"])
    result={"policy":policy,"grid_s":grid,"video_valid":valid,"onset_p":list(onset),
            "activity_p":list(activity),"base_logits_sha256":tensor_sha(timing),
            "fast_input_sha256":tensor_sha(base.fast),
            "proposal":proposals(grid,valid,onset,activity,duration,peak_fn,morph)}
    if not result["proposal"]["selected"]:
        return None,None,result | {"status":"no_automatic_proposal","frame_sources":[]}

    picks=[]
    def choose(pts,indices,length,focus,configuration):
        if focus is not None:
            raise ValueError("A locked or annotated focus leaked into automatic visual selection")
        uniform,local=pair_plan(pts,indices,length,None,configuration)
        if len(uniform)!=5 or local:
            raise ValueError("Automatic routing must preserve the standard five-pair visual budget")
        plan=pick_automatic(policy,pts,indices,length,result,uniform,distribute_pairs,focused_pairs)
        picks.extend(item for _,item in plan)
        return [i for i,_ in plan],[]

    media=row["media"]
    native_row=media | {"language_task":row["language_task"],"target_en":None,"focus_s":None}
    original_motion=builder.motion
    builder.motion=lambda *_:(base.fast,base.fast_pts,base.video_mask.cpu(),base_clock["motion"])
    try:
        case,clock=native_pack(builder,FrozenVisual.__call__,native_row,decoded,choose)
    finally:
        builder.motion=original_motion
    if not (len(picks)==len(clock["global"]["pairs"])==5 and not clock["local"]
            and case.focus_s is None and case.target_en is None):
        raise ValueError("Automatic route produced an unexpected visual/prompt layout")
    final=timing_reference(model,case)
    if (tensor_sha(case.fast)!=result["fast_input_sha256"] or not torch.equal(case.target_pts,base.target_pts)
            or not torch.equal(case.video_mask,base.video_mask) or not torch.equal(timing,final)):
        raise ValueError("Automatic remapping changed the frozen fast input or either timing column")
    return case,clock,result | {"status":"planned","frame_sources":picks,
                               "repacked_logits_sha256":tensor_sha(final)}
