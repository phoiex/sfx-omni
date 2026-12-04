"""Load a reviewed scale release without initializing a model or touching held-out answers."""
from collections import Counter
from pathlib import Path
import json
from hashlib import file_digest, sha256
from fractions import Fraction

CATEGORIES={"physical_event","real_quiet","occluded","general","ui_active","ui_static"}
EOS=124900
FIXED_REVIEW="159db05f"
HISTORIC="bf3e089f6b5e0ab7e346470efbe27b6c9bba5c26de9d3838708c647d418bd57b"
START = 20261127
CROP = 20261201


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    with Path(path).open() as f:
        return [json.loads(l) for l in f if l.strip()]


def first_pass_size(order):
    return next((i for i, row in enumerate(order) if "first_epoch_update" in row), len(order))


def released_schedule(root, lock, train, first):
    from epoch_order import SECOND_EPOCH_SEED, second_epoch_schedule

    entry = lock["files"].get("second_ordered_schedule")
    if entry is None:
        if "second_epoch_seed" in lock:
            raise ValueError("A two-pass release is missing its second schedule")
        return first
    if lock.get("second_epoch_seed") != SECOND_EPOCH_SEED:
        raise ValueError("Unexpected second-pass seed")
    second = rows(artifact(root, entry))
    if second != second_epoch_schedule(first, train, SECOND_EPOCH_SEED):
        raise ValueError("Second-pass order, first-pass link or batch payload differs")
    return first + second


def canonical(data):
    return json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)


def digest(data):
    return sha256(canonical(data).encode()).hexdigest()


def verify(path,want):
    if sha(path)!=want:
        raise ValueError(f"Release byte identity differs: {path}")
    return path


def artifact(root,meta):
    path=Path(meta["path"])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Release path is not confined")
    return verify(root/path,meta["sha256"])


def bind_pairs(row, obs):
    plan=row["frame_pairs"]
    if isinstance(plan,list):
        plan={"global":plan,"local":[]}
    if set(plan)!={"global","local"} or plan["local"] or len(plan["global"])!=5:
        raise ValueError(f"Five native global pairs required: {row['id']}")
    if len({k for p in plan["global"] for k in p[:2]})!=10:
        raise ValueError(f"Repeated source frame: {row['id']}")
    media=row["media"]
    clock=media["clock"]
    video_path=Path(media["video_path"])
    if video_path.is_absolute() or ".." in video_path.parts:
        raise ValueError("Unconfined media path")
    t0,t1=media["crop_start_s"],media["crop_end_s"]
    pts=clock["source_pts_s"]
    base=float(Fraction(clock["source_time_base"]))
    ticks=clock.get("source_pts_ticks",[round(t/base) for t in pts])
    ids=clock["source_frame_indices"]
    delivery=clock["delivery_pts_s"]
    if not len(pts)==len(ids)==len(delivery)==len(ticks):
        raise ValueError("Incomplete frame clock")
    kept=[i for i,t in enumerate(delivery) if t0-1e-10<=t<t1-1e-10 and
          (i==0 or delivery[i-1]<t0-1e-10 or ids[i]!=ids[i-1])]
    native_origin=clock["source_window_origin_pts_s"]+t0
    lookup={ids[i]:j for j,i in enumerate(kept)}
    prev=-1
    for k,(a,b,ms0,ms1) in enumerate(plan["global"]):
        left,right=lookup[a],lookup[b]
        i,j=kept[left],kept[right]
        actual=[(pts[i]-native_origin)*1000,(pts[j]-native_origin)*1000]
        if (a<=prev or b!=a+1 or j!=i+1 or right!=left+1 or not ms0<ms1
                or max(abs(u-v) for u,v in zip(actual,[ms0,ms1]))>1e-6
                or any(abs(ticks[x]*base-pts[x])>1e-6 for x in (i,j))):
            raise ValueError(f"False native pair or PTS: {row['id']}")
        prev=b
        if obs is not None:
            w=obs["source_pairs"]["global"][k]
            if (w["source_pts_ticks"]!=[ticks[i],ticks[j]] or w["source_frame_ids"]!=[a,b]
                    or w["rgb_indices"]!=[left,right] or w["source_time_base"]!=clock["source_time_base"]
                    or max(abs(u-v) for u,v in zip(w["window_ms"],actual))>1e-6):
                raise ValueError(f"Frozen observation's actual pair differs: {row['id']}")
    if obs is not None and (obs["source_pairs"]["local"] or len(obs["source_pairs"]["global"])!=5
                            or obs["onset_valid"] or obs["activity_valid"]
                            or obs["media_sha256"]!=media["video_sha256"] or obs["crop_s"]!=[t0,t1]):
        raise ValueError(f"Teacher timing or frozen crop differs: {row['id']}")
    return plan


def historical_stratum(row):
    if row["domain"]=="ui":
        return "ui_static" if row["target_en"]=="No distinct sound-producing action is visible." else "ui_active"
    return {"event":"physical_event","abstain":"occluded","general":"general"}[row["language_task"]]


def release(path,want,*,historical=False,only_steps=None,tokenizer_path=None):
    from tokenizers import Tokenizer

    verify(path,want)
    lock=read(path)
    if historical!=(want==HISTORIC):
        raise PermissionError("The prior 32-step release is inspection-only")
    if lock["status"]!="SEALED" or lock["optimizer_updates"]!=0:
        raise PermissionError("Expected a fresh sealed data release")
    root=path.parent
    f=lock["files"]
    obs_path=artifact(root,lock["cpu_artifacts"]["sample_frames"])
    names=("train","ordered_schedule","tokenizer","native_weight_identity","partition_audit","development","ui_matched")
    files={k:artifact(root,f[k]) for k in names if k!="tokenizer"}
    files["tokenizer"]=verify(Path(tokenizer_path), f["tokenizer"]["sha256"]) if tokenizer_path else artifact(root,f["tokenizer"])
    tok=Tokenizer.from_file(str(files["tokenizer"]))
    if tok.encode("<|im_end|>",add_special_tokens=False).ids!=[EOS]:
        raise ValueError("Tokenizer EOS changed")
    raw=rows(files["train"])
    train={r["id"]:r for r in raw}
    if len(train)!=len(raw):
        raise ValueError("Duplicate exposure ID")
    observed=rows(obs_path)
    by_id={r["id"]:r for r in observed}
    if len(by_id)!=len(observed) or by_id.keys()!=train.keys():
        raise ValueError("Per-exposure receipts do not bind the released exposures")
    steps=rows(files["ordered_schedule"])
    if [x["update"] for x in steps]!=list(range(1,len(steps)+1)) or not steps or any("first_epoch_update" in s for s in steps):
        raise ValueError("The ordered first pass has gaps")
    order=[k for s in steps for k in s["ids"]]
    if Counter(order)!=dict.fromkeys(train,1):
        raise ValueError("The first pass is an exact traversal, without duplicated exposures")
    if only_steps is not None:
        if not historical or not 1<=only_steps<=len(steps):
            raise PermissionError("Only historical CPU fixtures may take a schedule slice")
        steps=steps[:only_steps]
    ordered = steps if historical else released_schedule(root, lock, train, steps)
    if len(ordered)>len(steps):
        files["second_ordered_schedule"] = artifact(root, f["second_ordered_schedule"])
    panels={k:rows(files[k]) for k in ("development","ui_matched")}
    exposures={}
    for name,items in panels.items():
        if len({r["id"] for r in items})!=len(items) or any(r["target_en"] is not None or r["target_token_ids"] is not None for r in items):
            raise ValueError("Duplicate evaluation papers or teacher input in a read-only cohort")
        for row in items:
            bind_pairs(row,None)
    if [len(panels[k]) for k in ("development","ui_matched")]!=[40,24]:
        raise ValueError("Monitoring panel must remain the 40/24 historical cohort")
    partition=read(files["partition_audit"])
    if partition["sealed_76_used"] is not False:
        raise ValueError("Sealed test access is outside the run")
    totals=Counter()
    stratum={}
    for s in steps:
        actual=Counter()
        task=dict.fromkeys(("ce_event","ce_abstain","ce_general"),0)
        for uid in s["ids"]:
            row=train[uid]
            obs=by_id[uid]
            if obs["update"]!=s["update"]:
                raise ValueError("Exposure attached to the wrong statistical step")
            key=historical_stratum(row) if historical else row["stratum"]
            if key not in CATEGORIES:
                raise ValueError(f"Invalid reporting stratum for {uid}")
            route={
                "physical_event":"event","ui_active":"event","ui_static":"event",
                "real_quiet":"event","occluded":"abstain","general":"general",
            }[key]
            if row["language_task"]!=route:
                raise ValueError(f"Conflicting language task for {uid}")
            t=row["target_en"]
            token_ids=tok.encode(t,add_special_tokens=False).ids if t else []
            if not token_ids or len(token_ids)>=128 or EOS in token_ids or row["target_token_ids"]!=token_ids+[EOS]:
                raise ValueError("Changed real answer or EOS")
            n=len(token_ids)+1
            if obs["feedback_ce"]!={k:n if k=="ce_"+route else 0 for k in task} or obs["teacher_eos_id"]!=EOS:
                raise ValueError("Incorrect per-exposure CE mask")
            origin=row["media"]["crop_start_s"]
            focus=row["focus_s"]
            local=None if focus is None else [x-origin if x is not None else None for x in focus]
            if obs["local_focus"]!=local:
                raise ValueError("Changed delivered focus or source origin")
            bind_pairs(row,obs)
            row["locked_observation"]=obs
            row["crop_seed"]=int(s["cold_audit_crop_seed"])
            exposures[uid]=row
            stratum[uid]=row["domain"]+"/"+key
            actual[row["domain"]]+=n
            task["ce_"+route]+=n
        if s["ce_tokens_by_domain"]!=dict(actual) or s["ce_tokens_by_task"]!=task or s["onset_valid"] or s["activity_valid"]:
            raise ValueError(f"Atomic update denominator or timing masks differ: {s['update']}")
        totals.update(actual)
    return lock,exposures,ordered,panels,stratum,{"logical_steps":len(steps),"exact_schedule_steps":len(ordered),
                "second_epoch_seed":lock.get("second_epoch_seed"),"exposures":len(exposures),"ce":dict(totals),
                "declared_files":{name:sha(p) for name,p in files.items()},"inspection_only":historical}
