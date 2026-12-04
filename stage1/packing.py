from data_contract import verify
CROP_SEED=20261128


def validate_locked_plan(row):
    plan=row["frame_pairs"]
    audited=row.get("locked_observation")
    if audited:
        declared={view:[[*p["source_frame_ids"],*p["window_ms"]] for p in pairs]
                  for view,pairs in audited["source_pairs"].items()}
    else:
        declared=None
    if isinstance(plan,list):
        plan={"global":plan,"local":[]}
    if not isinstance(plan,dict) or set(plan)!={"global","local"} or len(plan["global"])!=5 or plan["local"]:
        raise ValueError("The formal release must bind five original pairs before the fast language block")
    if declared is not None and declared!=plan:
        raise ValueError("Declared native views differ from the frozen exposure")
    all_pairs=[p for v in ("global","local") for p in plan[v]]
    if row["language_task"] not in ("event","general","abstain") or not 3<=len(all_pairs)<=5:
        raise ValueError("Unexpected language task or slow-pair budget")
    if any(len(b)!=4 or b[1]!=b[0]+1 or not b[2]<b[3] for b in all_pairs):
        raise ValueError("Pair is not two original neighbors on a forward source clock")
    if len({i for p in all_pairs for i in p[:2]})!=2*len(all_pairs):
        raise ValueError("An original source frame occurs in more than one pair")
    if any(plan[k]!=sorted(plan[k],key=lambda p:p[0]) for k in ("global","local")):
        raise ValueError("Source order changed within a native visual view")
    return plan


def locked_native_offsets(row,data):
    plan=validate_locked_plan(row)
    by_ids={tuple(p["source_frame_ids"]):p for p in data["pair_clock_fields"]}
    offsets={}
    for k,want in plan.items():
        offsets[k]=[]
        for left,right,ms0,ms1 in want:
            actual=by_ids.get((left,right))
            if actual is None or max(abs(a-b) for a,b in zip(actual["window_ms"],(ms0,ms1),strict=True))>1e-6:
                raise ValueError(f"Actual frame or source PTS differs on {row['id']}: {left},{right}")
            i,j=actual["rgb_indices"]
            if j!=i+1 or actual["source_time_base"]!=data["source_time_base"]:
                raise ValueError("Actual RGB adjacency or source clock changed")
            offsets[k].append(i)
    return offsets


def pack_case(builder,loader,row,release,*,with_decoded=False):
    from features import FrozenVisual
    from guided_builder import native_pack
    from inputs import geometry_loader

    media=row["media"]
    verify(release/media["video_path"],media["video_sha256"])
    data=geometry_loader(loader,media,release,row.get("crop_seed",CROP_SEED))
    focus=None if row["focus_s"] is None else tuple(row["focus_s"])
    case_row=media|{"language_task":row["language_task"],"target_en":None,"focus_s":focus}
    offsets=locked_native_offsets(row,data)
    def planner(pts,indices,duration,focus,config):
        if list(indices)!=data["source_frame_indices"].tolist():
            raise ValueError("Native pack reordered the frozen input source frames")
        return offsets["global"],offsets["local"]
    case,clock=native_pack(builder,FrozenVisual.__call__,case_row,data,planner)
    if case.onset_mask.any().item() or case.activity_mask.any().item():
        raise ValueError("Language-only exposure received active timing supervision")
    for view, starts in offsets.items():
        actual=clock[view]["pairs"] if clock[view] else []
        from_loader={q["rgb_indices"][0]:q for q in data["pair_clock_fields"]}
        for got, i in zip(actual,starts,strict=True):
            wanted=from_loader[i]
            if (got["frame_ids"]!=wanted["source_frame_ids"] or got["source_pts_ticks"]!=wanted["source_pts_ticks"]
                    or got["source_time_base"]!=wanted["source_time_base"]):
                raise ValueError("Actual native projector used different source frames")
    return (case,clock,data) if with_decoded else (case,clock)
