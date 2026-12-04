"""Scale training, same-clock monitoring and teacher-free native-video inference."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
import os
import random
from time import monotonic
import fcntl
from data_contract import CROP, EOS, START, canonical, digest, first_pass_size, read, release, sha, verify
import 训练监测 as monitor
from runtime import runtime
HERE=Path(__file__).resolve().parent
PURE="pure_lora"
MODEL="LiquidAI/LFM3-Omni-2B@21d75123f86c1f7ffb4bef1ea202710c4e7ebe67"
PRECISION="frozen-native-dtypes-v1"
SEEN=("development","ui_matched")
FROZEN=("timing_sync.","timing_head.","context_","fast_lang.")
GROUPS={"lora_00_09","lora_10_23"}


def atomic(path,value):
    payload=(canonical(value)+"\n").encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=payload:
            raise ValueError(f"Existing immutable receipt differs: {path}")
        return
    tmp=path.with_suffix(path.suffix+".partial")
    with tmp.open("wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def profile(meta):
    return {"base":MODEL,"initialization":"clean native + eight existing approved timing weights; no trained endpoint",
            "model_seed":START,"fallback_crop_seed":CROP,"timing": "zero-residual frozen 25 Hz, compare both valid columns",
            "precision":PRECISION,"bridge":{"calls":0,"tokens":0,"trainable_parameters":0},
            "only_trainable_groups":sorted(GROUPS),"optimizer":"fused AdamW / empty state / weight_decay .01",
            "clip_l2":1.0,"first_update_lr":3e-5,"last_update_lr":3e-6,
            "keep_steps":monitor.checkpoints(meta["logical_steps"]),
            "second_epoch_seed":meta.get("second_epoch_seed"),
            "lr_steps":2*meta["logical_steps"],"sampling":"old with five actual adjacent source frame pairs and true PTS",
            "prompt":"one or two concise, natural English sentences","new_token_limit":128,"eos":EOS,
            "stop_guard":"signed natural first-token and answer clock-copy protection",
            "native_marker_style":"native angle token and precise source seconds; no square bracket clock",
            "eval_projection":["development/automatic","ui_matched/locked"],
            "empty_automatic_eval":"retain deployment skip; generate a separate five-pair teacher-free Across answer",
            "confirmation_language_control":"full-window Across for every real confirmation case at both endpoints",
            "seen_monitor_panel":list(SEEN),"new_confirmations_are_never_used_for_selection":True,
            "sealed_76_access":False}


def seen_receipt(run,candidate,step):
    root=run/"eval"/f"step-{step:08d}"/"seen"
    seen=read(root/"完成.json")
    if (seen["candidate"],seen["step"],seen["outputs"],seen["optimizer_updates"])!=(candidate,step,64,0):
        raise ValueError("Independent evaluation does not bind this run and registered 64-row panel")
    verify(root/"原预测.jsonl",seen["predictions_sha256"])
    if seen["forced_across_queries"]!=seen["no_proposal"]:
        raise ValueError("A missing automatic focus has no independently generated language diagnostic")
    return seen


def check_records(records,order):
    if len(records)>len(order):
        raise ValueError("Committed records exceed the sealed schedule")
    for update,(row,batch) in enumerate(zip(records,order),1):
        if (row["update"]!=update or batch["update"]!=update or
                row.get("first_epoch_update")!=batch.get("first_epoch_update") or
                [w["id"] for w in row["witnesses"]]!=batch["ids"] or
                row["denominator"]!=sum(batch["ce_tokens_by_domain"].values()) or
                row["bridge_calls"] or any(row["timing_differences"].values())):
            raise ValueError(f"Committed record disagrees with the exact batch or freeze at update {update}")


def validate_progress(a,proof,records,order):
    n=proof["profile"]["lr_steps"]//2
    registered=proof["profile"]["keep_steps"]
    cursor=len(records)
    if a.step>len(order):
        raise PermissionError("Requested step is outside the sealed schedule")
    if cursor>a.step:
        raise ValueError("Request precedes the actual persisted cursor")
    if cursor<a.step and (a.run/"eval/锁箱端点绑定.json").is_file():
        raise PermissionError("The one-time confirmation endpoint has already been fixed")
    if a.mode=="train" and cursor:
        raise ValueError("The existing latest checkpoint requires resume")
    if a.mode=="resume" and cursor==0:
        raise ValueError("Resume requires a persisted checkpoint")
    if cursor!=a.step and a.step!=next((x for x in registered if x>cursor),None):
        raise PermissionError("Stop at the next registered checkpoint before advancing")
    key=digest(proof)
    check_records(records,order)
    seen_receipt(a.run,key,0)
    if cursor not in registered or cursor in (0,2) or cursor==a.step:
        return
    seen=seen_receipt(a.run,key,cursor)
    decision=read(a.run/"monitor"/f"step-{cursor:08d}.json")
    old_steps=[x for x in registered if 2<x<cursor]
    previous=None
    if old_steps:
        old=old_steps[-1]
        old_seen=seen_receipt(a.run,key,old)
        old_decision=read(a.run/"monitor"/f"step-{old:08d}.json")
        if (old_decision["candidate"],old_decision["step"],old_decision["prediction_sha256"])!=(
                key,old,old_seen["predictions_sha256"]):
            raise PermissionError("Previous blinded review does not bind its prediction bytes")
        previous=monitor.Monitor(**old_decision["marks"])
    baseline=seen_receipt(a.run,key,0)
    if (decision["candidate"],decision["step"],decision["prediction_sha256"],decision["baseline_sha256"])!=(
            key,cursor,seen["predictions_sha256"],baseline["predictions_sha256"]):
        raise PermissionError("Blinded review does not bind these same-run predictions")
    base=monitor.Monitor(**decision["baseline_marks"])
    if old_steps and old_decision["baseline_marks"]!=decision["baseline_marks"]:
        raise ValueError("Blinded reviews must keep the same frozen zero-step marks")
    now=monitor.Monitor(**decision["marks"])
    actual=monitor.semantic_gate(base,now,previous)
    if decision["semantics"]!=actual or actual["action"]=="stop":
        raise PermissionError("The recomputed blinded monitor stopped this run")
    if actual["action"]=="warning" and decision.get("warning_reviewed") is not True:
        raise PermissionError("A warning requires explicit review before the next registered interval")
    if cursor==n:
        gain=(now.complete_relation>base.complete_relation or now.visible_details>base.visible_details)
        floor=(now.complete_relation>=base.complete_relation and now.visible_details>=base.visible_details and
               now.static_quiet>=10 and now.strict_change>=base.strict_change and
               now.strict_pair>=base.strict_pair and now.clear_false_refusal<=2)
        extra=a.run/"monitor"/"frozen"/f"step-{cursor:08d}-review.json"
        authorized=decision.get("second_pass_authorized") is True
        if not authorized and extra.is_file():
            raw=extra.with_name(f"step-{cursor:08d}.json")
            approval=read(extra)
            frozen=read(raw)
            authorized=((approval.get("candidate"),approval.get("step"),approval.get("score_sha256"))==
                        (key,cursor,sha(raw)) and approval.get("second_pass_authorized") is True and
                        all(decision.get(k)==v for k,v in frozen.items()))
        if not gain or not floor or not authorized:
            raise PermissionError("Second pass requires accepted relationship/detail gains and guardrails")


def features(case,pack,timing,tensor_sha):
    valid=case.video_mask
    if timing.ndim!=2 or tuple(timing.shape)!=(len(valid),2) or not bool(valid.any()):
        raise ValueError("Expected two real timing columns with a nonempty valid mask")
    if not bool(timing[valid].isfinite().all()):
        raise FloatingPointError("Nonfinite frozen timing on the valid grid")
    return {"fast_sha256":tensor_sha(case.fast),"slow_sha256":tensor_sha(case.global_view.tokens),
            "pairs":pack["global"]["pairs"],"fast_pts_s":case.fast_pts.tolist(),"grid_s":case.target_pts.tolist(),
            "mask":valid.tolist(),"logits_all":timing.float().tolist(),"logits_sha256":tensor_sha(timing),
            "effective_cells":int(valid.sum())}


def verify_case(m,case,packed,target,row):
    expected=row["locked_observation"]
    parts,question=m.prompt_parts(case.focus_s,case.language_task)
    if (question!=expected["prompt_text"] or "one or two concise, natural English sentences" not in question
            or "[" in question or "]" in question or m.ids(parts[-1]).tolist()!=expected["prompt_tail_token_ids"]
            or target.tolist()!=row["target_token_ids"] or case.target_en is not None
            or list(case.focus_s or [])!=list(expected["local_focus"] or [])
            or bool(case.onset_mask.any()) or bool(case.activity_mask.any())
            or packed["local"] or len(packed["global"]["pairs"])!=5):
        raise ValueError(f"Different native question, answer, raw frame budget, or target mask: {row['id']}")
    for got,want in zip(packed["global"]["pairs"],expected["source_pairs"]["global"],strict=True):
        if (got["frame_ids"]!=want["source_frame_ids"] or got["source_pts_ticks"]!=want["source_pts_ticks"]
                or got["source_time_base"]!=want["source_time_base"]):
            raise ValueError("Actual slow path changed native frame identity")


def restore(torch,opt,groups,params,binding,path,expected_step=None,*,set_device_rng=None):
    checkpoint=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    n=binding["profile"]["lr_steps"]//2
    step=checkpoint["step"]
    if (checkpoint["candidate"]!=digest(binding) or not 1<=step<=2*n or
            [row["update"] for row in checkpoint["records"]]!=list(range(1,step+1)) or
            checkpoint["schedule_cursor"]!={"step":step,"rate_used":monitor.learning_rate(step,n),
                "next_rate":monitor.learning_rate(step+1,n) if step<2*n else None}
            or expected_step is not None and expected_step!=step):
        raise ValueError("Wrong checkpoint control, step, or cosine cursor")
    changed={k:v for k,v in checkpoint["language"].items()}
    if set(changed)!=set(params) or any((t.shape,t.dtype)!=(params[k].shape,params[k].dtype) for k,t in changed.items()):
        raise ValueError("Checkpoint has wrong LoRA names or dtype")
    current_names={n for g in groups.values() for n in g["names"]}
    if any(not bool(t.isfinite().all()) for t in changed.values()):
        raise ValueError("Checkpoint contains nonfinite language weights")
    if current_names!=set(changed):
        raise ValueError("Checkpoint does not cover the real ordered named groups")
    if opt is not None:
        ahead=checkpoint["optimizer"]
        reference=opt.state_dict()["param_groups"]
        expected=[dict(g,lr=monitor.learning_rate(step,n)) for g in reference]
        if ahead["param_groups"]!=expected:
            raise ValueError("Checkpoint changed optimizer groups or LR")
        members={i:params[name] for g in expected for i,name in zip(g["params"],groups[g["name"]]["names"],strict=True)}
        if set(ahead["state"])!=set(members):
            raise ValueError("Missing or additional AdamW state parameters")
        for i,state in ahead["state"].items():
            if set(state)!={"step","exp_avg","exp_avg_sq"} or state["step"].numel()!=1 or state["step"].item()!=step:
                raise ValueError("AdamW per-tensor step differs from the checkpoint cursor")
            for k in ("exp_avg","exp_avg_sq"):
                t=state[k]
                if (t.shape,t.dtype)!=(members[i].shape,members[i].dtype) or not bool(t.isfinite().all()):
                    raise ValueError("AdamW moments have wrong dtype, shape, or nonfinite values")
        opt.load_state_dict(ahead)
        if opt.state_dict()["param_groups"]!=expected:
            raise ValueError("Actual resumed AdamW group options differ")
        torch.set_rng_state(checkpoint["rng"]["cpu"])
        if set_device_rng is not None:
            set_device_rng(checkpoint["rng"]["cuda"])
        random.setstate(checkpoint["rng"]["python"])
    with torch.no_grad():
        for k,t in changed.items():
            params[k].copy_(t)
    return checkpoint["records"]


def save_update(a,torch,binding,params,opt,records,n,*,get_device_rng=None):
    current=records[-1]["update"]
    dst=a.run/"latest.pt"
    tmp=a.run/"latest.partial"
    state={"candidate":digest(binding),"step":current,"language":{k:v.detach().cpu() for k,v in params.items()},
           "optimizer":opt.state_dict(),"records":records,
           "schedule_cursor":{"step":current,"rate_used":monitor.learning_rate(current,n),
               "next_rate":monitor.learning_rate(current+1,n) if current<2*n else None},
           "rng":{"cpu":torch.get_rng_state(),"cuda":(get_device_rng or torch.cuda.get_rng_state)(),"python":random.getstate()}}
    with tmp.open("wb") as f:
        torch.save(state,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,dst)
    publish(a,binding,current,records[-1])


def publish(a,binding,current,last):
    if current in binding["profile"]["keep_steps"]:
        endpoint=a.run/"checkpoints"/f"step-{current:08d}.pt"
        endpoint.parent.mkdir(exist_ok=True)
        if not endpoint.exists():
            os.link(a.run/"latest.pt",endpoint)
        if not endpoint.samefile(a.run/"latest.pt") and sha(endpoint)!=sha(a.run/"latest.pt"):
            raise ValueError("A retained checkpoint cannot be overwritten")
        atomic(endpoint.with_suffix(".json"),{"candidate":digest(binding),"step":current,"checkpoint_sha256":sha(endpoint)})
    atomic(a.run/"updates"/f"{current:08d}.json",last)


def verify_optimizer_groups(opt,params,groups,lr):
    if len(opt.param_groups)!=len(groups):
        raise ValueError("Unexpected live AdamW group count")
    for actual, name in zip(opt.param_groups,groups,strict=True):
        registered=groups[name]
        if (actual["name"]!=name or actual["lr"]!=lr or actual["weight_decay"]!=registered["weight_decay"] or
                actual["fused"]!=registered["fused"] or
                [id(p) for p in actual["params"]]!=[id(params[k]) for k in registered["names"]]):
            raise ValueError("Actual AdamW rate, options or parameter ordering differs")


def monitor_update(record,strata,step,lr):
    for field,split in (("ce_tokens_by_domain",lambda x:x.split("/")[0]),
                        ("ce_tokens_by_task",lambda x:{"physical_event":"ce_event","real_quiet":"ce_event",
                           "ui_active":"ce_event","ui_static":"ce_event","occluded":"ce_abstain","general":"ce_general"}[x.split("/")[1]])):
        expected=step[field]
        actual=Counter()
        for witness in record["witnesses"]:
            actual[split(strata[witness["id"]])]+=witness["ce_units"]
        if any(actual[k]!=expected.get(k,0) for k in actual.keys()|expected.keys()):
            raise ValueError(f"Actual evaluated {field} differs from the logical step")
    if [w["id"] for w in record["witnesses"]]!=step["ids"]:
        raise ValueError("Actual evaluated witnesses differ from the signed ordered step")
    if not all(v>0 for v in record["group_step_l2"].values()):
        raise ValueError("Every registered LoRA group needs a measured finite update")
    return monitor.inspect_update(row=record,by_id=strata,expected_units=sum(step["ce_tokens_by_domain"].values()),
                                  expected_lr=lr,frozen_equal=not any(record["timing_differences"].values()),
                                  bridge_calls=record["bridge_calls"])


def clean_state_receipt(a,key,ref,opt,groups,params,tensor_sha):
    tracked={k:v for k,v in ref.model.named_parameters() if k.startswith(FROZEN)}
    initial={k:tensor_sha(p.detach().reshape(-1)) for k,p in params.items()}
    known={k:tensor_sha(v.detach().reshape(-1)) for k,v in tracked.items()}
    receipt={"candidate":key,"step":0,"groups":groups,"blank_adamw":not opt.state,
             "actual_adamw_groups":opt.state_dict()["param_groups"],
             "native_weight_identity":ref.binding["native_weight_identity"],
             "frozen_sha256":known,"initial_lora_sha256":initial}
    atomic(a.run/"initial.json",receipt)
    return known


def retain_zero(a,torch,key,ref,opt,groups,params,tensor_sha):
    clean_state_receipt(a,key,ref,opt,groups,params,tensor_sha)
    start=a.run/"checkpoints"/"step-00000000.pt"
    start.parent.mkdir(parents=True,exist_ok=True)
    hashes=read(a.run/"initial.json")["initial_lora_sha256"]
    if not start.exists():
        pending=start.with_suffix(".partial")
        snapshot={"candidate":key,"step":0,"initial_sha256":sha(a.run/"initial.json"),
                  "language":{n:t.detach().cpu() for n,t in params.items()},
                  "optimizer":opt.state_dict(),"rng":{"cpu":torch.get_rng_state(),
                      "cuda":torch.cuda.get_rng_state(),"python":random.getstate()},
                  "schedule_cursor":{"step":0,"rate_used":None,"next_rate":monitor.learning_rate(1,1)}}
        with pending.open("wb") as f:
            torch.save(snapshot,f)
            f.flush()
            os.fsync(f.fileno())
        os.link(pending,start)
        pending.unlink()
    zero=torch.load(start,map_location="cpu",mmap=True,weights_only=True)
    if ((zero["candidate"],zero["step"],zero["initial_sha256"])!=(key,0,sha(a.run/"initial.json")) or
            zero["optimizer"]["state"] or set(zero["language"])!=set(params) or
            {n:tensor_sha(t.reshape(-1)) for n,t in zero["language"].items()}!=hashes):
        raise ValueError("Step0 does not match the clean LoRA initialization")
    checksum=sha(start)
    atomic(start.with_suffix(".json"),{"candidate":key,"step":0,"checkpoint_sha256":checksum})
    return checksum


def training(a,key,binding,dat):
    from torch.nn.functional import cross_entropy

    lock,train,order,_,strata,_=dat
    seen_receipt(a.run,key,0)
    torch,live,ref,opt,groups,params,tensor_sha,timing_reference=runtime(a,lock)
    m=ref.model
    frozen={k:v for k,v in m.named_parameters() if not v.requires_grad}
    versions={k:v._version for k,v in frozen.items()}
    known=clean_state_receipt(a,key,ref,opt,groups,params,tensor_sha)
    original_prefix=m.visual_prefix
    def checked_prefix(case):
        value=original_prefix(case)
        layout=value[3]["layout"]
        if any(layout[f"bridge_{k}_tokens"] for k in ("start","content","end")):
            raise ValueError("Training language prefix contains bridge slots")
        return value
    m.visual_prefix=checked_prefix
    records=[]
    if (a.run/"科学停线.json").exists():
        raise PermissionError("This candidate stopped on a scientific invariant")
    if (a.run/"latest.pt").is_file():
        if a.mode=="train":
            raise PermissionError("Use normal resume for an existing run")
        records=restore(torch,opt,groups,params,binding,a.run/"latest.pt",set_device_rng=torch.cuda.set_rng_state)
        check_records(records,order)
        publish(a,binding,len(records),records[-1])
    validate_progress(a,binding,records,order)
    n=first_pass_size(order)
    calls=[]
    hook=m.fast_lang.register_forward_pre_hook(lambda *_:calls.append(1))
    for update in range(len(records)+1,a.step+1):
        step=order[update-1]
        begin=monotonic()
        torch.cuda.reset_peak_memory_stats()
        lr=monitor.learning_rate(update,n)
        for g in opt.param_groups:
            g["lr"]=lr
        opt.zero_grad(set_to_none=True)
        calls.clear()
        witnesses=[]
        axes={"onset_max_abs":0.,"activity_max_abs":0.,"onset_changed_cells":0,"activity_changed_cells":0}
        loss=0.
        slated=sum(step["ce_tokens_by_domain"].values())
        try:
            verify_optimizer_groups(opt,params,groups,lr)
            for uid in step["ids"]:
                row=train[uid]
                case,pack=live.pack_case(ref.builder,ref.loader,row,a.release.parent)
                target=m.teacher_ids(row["target_en"])
                verify_case(m,case,pack,target,row)
                with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                    t=timing_reference(m,case)
                    s=cross_entropy(live.policy.teacher_forward(m,case,target),target,reduction="sum")
                if not torch.isfinite(s).item() or calls:
                    raise FloatingPointError("Nonfinite CE or an active visual bridge")
                units=len(target)
                loss+=s.item()
                (s/slated).backward()
                witnesses.append({"id":uid,"ce_units":units,"ce_sum":s.item(),"input":features(case,pack,t,tensor_sha)})
                del case,pack,t,s
            if sum(w["ce_units"] for w in witnesses)!=slated or any(p.grad is not None for p in frozen.values()):
                raise ValueError("Different effective CE or a frozen parameter received gradient")
            gn={}
            for g,k in groups.items():
                grad=[params[name].grad for name in k["names"] if params[name].grad is not None]
                if not grad:
                    raise FloatingPointError("Missing effective optimizer gradient")
                gn[g]=float(torch.linalg.vector_norm(torch.stack([q.detach().float().norm() for q in grad])))
            if not all(isfinite(value) for value in gn.values()) or not any(gn.values()):
                raise FloatingPointError("Zero or nonfinite gradient")
            norm=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True))
            if not isfinite(norm) or norm<=0:
                raise FloatingPointError("Zero or nonfinite gradient")
            before={k:p.detach().clone() for k,p in params.items()}
            opt.step()
            verify_optimizer_groups(opt,params,groups,lr)
            moves={name:sum(float((params[k].detach().float()-before[k].float()).square().sum()) for k in group["names"])**.5
                   for name,group in groups.items()}
            del before
            if not all(v>0 and isfinite(v) for v in moves.values()) or not all(torch.isfinite(v).all().item() for v in params.values()):
                raise FloatingPointError("Parameter movement is zero or nonfinite")
            with torch.inference_mode():
                for witness in witnesses:
                    case,pack=live.pack_case(ref.builder,ref.loader,train[witness["id"]],a.release.parent)
                    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                        t=timing_reference(m,case)
                    previous=witness["input"]
                    current=features(case,pack,t,tensor_sha)
                    for i,k in enumerate(("onset","activity")):
                        diff=[abs(p[i]-q[i]) for p,q,v in zip(previous["logits_all"],current["logits_all"],previous["mask"],strict=True) if v]
                        axes[k+"_max_abs"]=max(axes[k+"_max_abs"],max(diff,default=0.))
                        axes[k+"_changed_cells"]+=sum(x!=0 for x in diff)
                    for name in ("fast_sha256","slow_sha256","pairs","fast_pts_s","grid_s","mask"):
                        if previous[name]!=current[name]:
                            raise ValueError("Frozen source or feature changed")
            if any(v._version!=versions[k] for k,v in frozen.items()) or {
                    k:tensor_sha(frozen[k].detach().reshape(-1)) for k in known}!=known:
                raise ValueError("Frozen weight changed")
            record={"update":update,"denominator":slated,"ce_sum":loss,"normalized_ce":loss/slated,
                "grad_preclip_l2":norm,"clip_scale":min(1.,1./(norm+1e-6)),"group_rates":{g["name"]:g["lr"] for g in opt.param_groups},
                "group_step_l2":moves,"grad_group_preclip_l2":gn,"witnesses":witnesses,"timing_differences":axes,
                "observed_25hz_cells":sum(w["input"]["effective_cells"] for w in witnesses),
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                "elapsed_s":monotonic()-begin,"bridge_calls":len(calls)}
            if "first_epoch_update" in step:
                record["first_epoch_update"]=step["first_epoch_update"]
            log=monitor_update(record,strata,step,lr)
        except (ValueError,FloatingPointError) as e:
            atomic(a.run/"科学停线.json",{"candidate":key,"uncommitted_update":update,"last_valid":len(records),"error":str(e)})
            raise
        for group_column,key_function in (("ce_by_domain",lambda k:k.split("/",1)[0]),
                                          ("ce_by_category",lambda k:k.split("/",1)[1])):
            groups_ce={}
            for key_stratum,tally in log["strata"].items():
                item=groups_ce.setdefault(key_function(key_stratum),{"ce_sum":0.,"ce_tokens":0,"exposures":0})
                item["ce_sum"]+=tally["numerator"]
                item["ce_tokens"]+=tally["units"]
                item["exposures"]+=tally["exposures"]
            for item in groups_ce.values():
                item["ce_per_token"]=item["ce_sum"]/item["ce_tokens"] if item["ce_tokens"] else None
            record[group_column]=groups_ce
        record["monitor"]=log
        records.append(record)
        save_update(a,torch,binding,params,opt,records,n)
        print(canonical({**log,"timing_differences":axes,"resource":record["peak_allocated_bytes"]}),flush=True)
    hook.remove()


def prepare_across(ref, live, row, root):
    from features import pair_plan
    from inputs import geometry_loader

    data=geometry_loader(ref.loader,row["media"],root,CROP)
    pts=data["source_pts_s"]
    indices=data["source_frame_indices"]
    duration=float(data["crop_end_s"]-data["crop_start_s"])
    starts,local=pair_plan(pts-pts[0],indices,duration,None,{"global_pairs":5})
    if len(starts)!=5 or local:
        raise ValueError("The native video does not support five disjoint adjacent pairs")
    actual={p["rgb_indices"][0]:p for p in data["pair_clock_fields"]}
    pairs=[]
    for start in starts:
        p=actual[start]
        pairs.append(p["source_frame_ids"]+p["window_ms"])
    if row.get("target_en") is not None or row.get("target_token_ids") is not None:
        raise ValueError("Across diagnostics cannot use a language target")
    unrestricted=row|{"focus_s":None,"language_task":"event","frame_pairs":{"global":pairs,"local":[]}}
    return live.prepare(ref,unrestricted,"locked",root)


def checked_answer(ref,live,case,timing,proof):
    result=live.generate(ref,case,timing,proof,PURE,"new",128)
    if result["bridge_forward_calls"] or result["query"] is not None and any(
            result["query"]["model_input_clock"]["layout"][f"bridge_{k}_tokens"] for k in ("start","content","end")):
        raise ValueError("Bridge was invoked or injected during teacher-free generation")
    if any(c in (result["prompt"] or "") for c in "[]"):
        raise ValueError("Bracketed clock appeared in user question")
    return result


def needs_across_control(route,status,cohort):
    return route=="automatic" and (status=="no_automatic_proposal" or cohort=="confirmation")


def check_diagnostic(row,baseline=None,*,cohort="seen"):
    primary=row["actual"]
    skipped=primary["status"]=="no_automatic_proposal"
    needs_across=needs_across_control(row["mode"],primary["status"],cohort)
    if row["mode"]=="automatic" and ((primary["query"] is None)!=skipped or (not row["proof"]["actual_pairs"])!=skipped):
        raise ValueError("The automatic route and its actual input or answer disagree")
    diagnostic=row["forced_across"]
    if (diagnostic is not None)!=needs_across:
        raise ValueError("Wrong Across diagnostic for this automatic route")
    if needs_across:
        if diagnostic["actual"]["query"] is None:
            raise ValueError("The full-window language control has no generated answer")
        data_keys=("video_sha256","decoded_rgb_sha256","source_time_base","source_pts_ticks","crop","fast_sha256",
                   "fast_pts_s","timing_sha256","timing_logits","target_pts_s","video_valid")
        if any(row["proof"][k]!=diagnostic["proof"][k] for k in data_keys):
            raise ValueError("Across diagnostic changed the source or frozen timing")
        if len(diagnostic["proof"]["actual_pairs"])!=5 or diagnostic["proof"]["proposals"] is not None:
            raise ValueError("Across diagnostic must use five pairs selected independently of peaks")
    if baseline is not None:
        previous=baseline["forced_across"]
        if (previous is not None)!=needs_across or needs_across and previous["proof"]!=diagnostic["proof"]:
            raise ValueError("Step zero and the trained diagnostic saw different full-window inputs")


def eval_or_video(a,key,binding,dat):
    lock,_,order,panels,_,_=dat
    torch,live,ref,opt,groups,params,tensor_sha,timing_reference=runtime(a,lock)
    endpoint=None
    endpoint_sha=None
    if not a.step and a.mode=="eval":
        endpoint_sha=retain_zero(a,torch,key,ref,opt,groups,params,tensor_sha)
    if a.step:
        endpoint=a.run/"checkpoints"/f"step-{a.step:08d}.pt"
        stamp=read(endpoint.with_suffix(".json"))
        if stamp["candidate"]!=key or stamp["step"]!=a.step:
            raise PermissionError("Evaluation is not using this candidate's retained checkpoint")
        endpoint_sha=stamp["checkpoint_sha256"]
        verify(endpoint,endpoint_sha)
        history=restore(torch,None,groups,params,binding,endpoint,a.step)
        check_records(history,order)
    model=ref.model
    model.requires_grad_(False)
    root=a.run/"eval"/f"step-{a.step:08d}"/a.cohort
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        if a.mode=="video":
            media=live.base.bare_media(a.video)
            row={"id":media["id"],"media":media,"target_en":None,"focus_s":None,
                 "language_task":"event","target_token_ids":None}
            selected=[(row,"bare" if a.video_policy=="automatic" else "bare-across",a.video.parent)]
            root=a.output
        elif a.cohort=="seen":
            selected=[(x,"automatic" if k=="development" else "locked",a.release.parent) for k in SEEN for x in panels[k]]
        else:
            raise ValueError("Only the development monitor is available in this distribution")
        output=[]
        for row,route,media_root in selected:
            path=root/"逐窗"/f"{row['id']}.json"
            canonical_zero=None
            if a.mode=="eval" and a.step:
                zero=a.run/"eval/step-00000000"/a.cohort/"逐窗"/f"{row['id']}.json"
                canonical_zero=read(zero)
                if canonical_zero["candidate"]!=key or canonical_zero["step"]!=0 or canonical_zero["mode"]!=route:
                    raise ValueError("Baseline belongs to a different run, route or endpoint")
            if path.exists():
                result=read(path)
                if (result["candidate"]!=key or result["step"]!=a.step or result["checkpoint_sha256"]!=endpoint_sha
                        or result["mode"]!=route or result["proof"]["video_sha256"]!=row["media"]["video_sha256"]):
                    raise ValueError("Same-run output uses a different medium or checkpoint")
                if canonical_zero is not None and result["proof"]!=canonical_zero["proof"]:
                    raise ValueError("Cached endpoint changed its source, frame pairs or frozen timing")
                check_diagnostic(result,canonical_zero,cohort=a.cohort)
                output.append(result)
                continue
            if route=="bare-across":
                case,time,proof=prepare_across(ref,live,row,media_root)
            else:
                case,time,proof=live.prepare(ref,row,route,media_root)
            if canonical_zero is not None and canonical_zero["proof"]!=proof:
                raise ValueError(f"Candidate endpoint changed frozen input or either timing column: {row['id']}")
            actual=checked_answer(ref,live,case,time,proof)
            diagnostic=None
            if needs_across_control(route,actual["status"],a.cohort):
                if actual["status"]=="no_automatic_proposal" and (actual["query"] is not None or case is not None):
                    raise ValueError("An automatic skip cannot already contain a language input")
                cross,clock,full=prepare_across(ref,live,row,media_root)
                if cross is None or cross.focus_s is not None or cross.target_en is not None:
                    raise ValueError("Expected the full window with no teacher or local focus")
                diagnostic={"proof":full,"actual":checked_answer(ref,live,cross,clock,full)}
            result={"id":row["id"],"candidate":key,"mode":route,"step":a.step,
                    "checkpoint_sha256":endpoint_sha,"proof":proof,"actual":actual,
                    "forced_across":diagnostic,
                    "optimizer_updates":0}
            check_diagnostic(result,canonical_zero,cohort=a.cohort)
            atomic(path,result)
            output.append(result)
    root.mkdir(parents=True,exist_ok=True)
    payload="".join(canonical(r)+"\n" for r in output).encode()
    leaf=root/"原预测.jsonl"
    temp=leaf.with_suffix(".partial")
    if leaf.exists() and leaf.read_bytes()!=payload:
        raise ValueError("Evaluation frozen aggregate changed")
    if not leaf.exists():
        temp.write_bytes(payload)
        temp.replace(leaf)
    atomic(root/"完成.json",{"candidate":key,"step":a.step,"predictions_sha256":sha(leaf),
                             "outputs":len(output),"automatic_rows":sum(r["mode"]=="automatic" for r in output),
                             "no_proposal":sum(r["actual"]["status"]=="no_automatic_proposal" for r in output),
                             "forced_across_no_proposal":sum(r["actual"]["status"]=="no_automatic_proposal" and r["forced_across"] is not None for r in output),
                             "forced_across_queries":sum(r["forced_across"] is not None for r in output),
                             "optimizer_updates":0})


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("inspect","eval","video","train","resume"))
    parser.add_argument("--assets",type=Path,default=Path(os.environ.get("SFX_ASSETS","assets")))
    parser.add_argument("--models",type=Path,default=Path(os.environ.get("SFX_MODELS","models")))
    parser.add_argument("--run",type=Path,default=Path("runs/local"))
    parser.add_argument("--step",type=int,default=0)
    parser.add_argument("--video",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--video-policy",choices=("automatic","across"),default="automatic")
    a=parser.parse_args()
    a.assets=a.assets.resolve();a.models=a.models.resolve();a.run=a.run.resolve();a.cohort="seen"
    a.release=a.assets/"03_video_datasets/scale/发布锁.json"
    a.release_sha="a6ba44481f7a0c01b047820440173960d1fb45a3d991d31b5f40f051abdb0dde"
    tokenizer=a.models/"lfm3"/MODEL.split("@")[1]/"tokenizer.json"
    dat=release(a.release,a.release_sha,tokenizer_path=tokenizer)
    proof,_,order,_,_,meta=dat
    if a.mode=="inspect":
        print(canonical(meta));return
    configuration=profile(meta)
    bound_sources={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob("*.py"))}
    binding={"data_sha256":a.release_sha,"assets":meta["declared_files"],"source_code":bound_sources,"profile":configuration,
             "native_runtime_sources":proof["native_runtime_sources"],"portable_run_format":1}
    key=digest(binding)
    if a.step not in configuration["keep_steps"] or a.step>len(order):
        parser.error("Select a registered step: "+str(configuration["keep_steps"]))
    if a.mode in ("train","resume") and a.step<1:parser.error("Training requires an explicit positive --step")
    if a.mode=="video":
        if a.video is None or a.output is None:parser.error("video requires --video and a separate --output directory")
        a.video=a.video.resolve();a.output=a.output.resolve()
    a.run.mkdir(parents=True,exist_ok=True)
    with (a.run/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic(a.run/"绑定.json",binding)
        if a.mode in ("train","resume"):training(a,key,binding,dat)
        else:eval_or_video(a,key,binding,dat)

if __name__=="__main__":
    main()
