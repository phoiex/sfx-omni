"""Build candidate tensors on SSD, fit the blind readout, and export raw predictions."""
import argparse
import fcntl
from dataclasses import replace
import itertools
from unittest.mock import patch
import json
from pathlib import Path
import random
import sys
import time
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from frozen import PRIOR, ExactVisualCache, VisualCache, load_foundation, sha
from router import ACTIONS, BlindRouter, marginal_loss, rejection_score


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def variant_key(digest,gain=0,zero=False):
    return f"{digest}:{gain}:{int(zero)}"


def safe_file(root,name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Media path outside the registered root")
    return path


def write_atomic(path, contents):
    tmp=path.with_suffix(path.suffix+".partial")
    tmp.write_text(contents)
    tmp.replace(path)


def prepare(args, rows, config):
    from audio import CandidateEncoder
    enc=CandidateEncoder(args.prior,args.snapshot,args.cache)
    if enc.binding.split(":")[0]!=config["foundation_model_sha256"]:
        raise ValueError("Wrong base audio encoder")
    records={}
    for row in rows:
        for candidate in row["candidates"]:
            inputs = [(candidate["wash_path"],candidate["wash_sha256"],False)]
            if row["split"] in ("test","validation"):
                inputs.append((candidate["wash_path"],candidate["wash_sha256"],True))
                inputs.extend((m["path"],m["sha256"],False) for m in candidate["gain"].values())
            for path,digest,zero in inputs:
                key=variant_key(digest,zero=zero)
                if key in records:
                    continue
                _,meta=enc.encode_file(safe_file(args.media_root,path),digest,zero=zero)
                records[key]={**meta,"path":meta["cache_key"]+".safetensors"}
    index={"manifest_sha256":sha(args.manifest),"encoder_binding":enc.binding,"entries":records}
    write_atomic(args.cache/"index.json",json.dumps(index,sort_keys=True)+"\n")
    print(json.dumps({"status":"pass","distinct_encoded_conditions":len(records),"encoder_binding":enc.binding}))


class TensorInput:
    def __init__(self,args,config):
        if args.thin_fixture:
            self.visual=ExactVisualCache(args.visual_index,scope="fixture_legacy_full_clip_5s_pts_slice")
            self.visual_index_sha256=self.visual.index["original_index_sha256"]
            if self.visual_index_sha256!=config["foundation_feature_index_sha256"]:
                raise ValueError("Wrong original fixture visual index")
        elif args.fixture:
            self.visual=VisualCache(args.visual_index,config["foundation_feature_index_sha256"])
            self.visual_index_sha256=sha(args.visual_index)
        else:
            self.visual=ExactVisualCache(args.visual_index)
            self.visual_index_sha256=sha(args.visual_index)
        self.thin_fixture=args.thin_fixture
        self.root=args.cache
        cache=json.loads((args.cache/"index.json").read_bytes())
        if cache["manifest_sha256"] != sha(args.manifest) or cache["encoder_binding"].split(":")[0]!=config["foundation_model_sha256"]:
            raise ValueError("Candidate cache belongs to different inputs or encoder")
        self.entries=cache["entries"]
        self.verified=set()

    def load_sound(self,candidate,gain=0,zero=False):
        digest=candidate["gain"][str(gain)]["sha256"] if gain else candidate["wash_sha256"]
        key=variant_key(digest,zero=zero)
        entry=self.entries[key]
        file=safe_file(self.root,entry["path"])
        if key not in self.verified:
            if sha(file)!=entry["cache_sha256"]:
                raise ValueError("Candidate tensor changed")
            self.verified.add(key)
        with safe_open(file,framework="pt",device="cpu") as source:
            return source.get_tensor("audio").cuda()

    def __call__(self,row):
        source=row["video"]
        if source["index_sha256"] != self.visual_index_sha256:
            raise ValueError("Routing manifest and visual index differ")
        entry=self.visual.entries[source["feature_id"]]
        expected=(entry["source_shard_sha256"] if self.thin_fixture else
                  entry["sha256"] if isinstance(entry,dict) else entry[1])
        if source["shard_sha256"]!=expected:
            raise ValueError("Routing manifest and visual shard differ")
        slow,fast,pts=self.visual.crop(source["feature_id"],*source["window_s"],video_sha256=source["sha256"])
        return self.make_example(row,slow,fast,pts)

    def make_example(self,row,slow,fast,pts):
        from router import BlindExample
        audio=tuple(self.load_sound(x) for x in row["candidates"])
        return BlindExample(slow.cuda(),fast.cuda(),pts.cuda(),audio)


def supervision(rows):
    result=torch.zeros((len(rows),len(ACTIONS)),device="cuda",dtype=torch.bool)
    for i,row in enumerate(rows):
        result[i,[ACTIONS.index(name) for name in row["acceptable_actions"]]]=True
    return result


def logits_for(model,examples):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return model(examples)


def atomic_checkpoint(path,value):
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(dir=path.parent,prefix=path.stem+".",suffix=".partial",delete=False) as temp:
        torch.save(value,temp)
    Path(temp.name).replace(path)


def fit(args,model,load,rows,configuration,binding,benchmark=False):
    train=[x for x in rows if x["split"]=="train"]
    validation=[x for x in rows if x["split"]=="validation"]
    if not train or (not benchmark and not validation):
        raise ValueError("Require locked training and validation splits")
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    if not parameters or any(n.startswith("base.") for n in parameters):
        raise ValueError("Only the new readout may be trainable")
    optimizer=torch.optim.AdamW(parameters.values(),lr=configuration["learning_rate"],
                                weight_decay=configuration["weight_decay"],fused=True)
    schedule=random.Random(configuration["seed"])
    start=0
    best=(float("inf"),0)
    if args.resume is not None:
        latest=json.loads((args.output/"latest.json").read_text())
        if args.resume.name!=latest["path"] or sha(args.resume)!=latest["sha256"]:
            raise ValueError("Resume from the last committed checkpoint")
        state=torch.load(args.resume,map_location="cuda",weights_only=False)
        if state["binding"]!=binding or state["readout"].keys()!=parameters.keys():
            raise ValueError("Checkpoint provenance differs")
        with torch.no_grad():
            for name,value in state["readout"].items():
                parameters[name].copy_(value)
        optimizer.load_state_dict(state["optimizer"])
        schedule.setstate(state["schedule_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])
        start,best=state["step"],tuple(state["best_validation"])
        if start>=configuration["steps"]:
            raise ValueError("Formal run is already at its fixed limit")
    steps=configuration["benchmark_steps" if benchmark else "steps"]
    interval=steps if benchmark else configuration["checkpoint_interval"]
    torch.cuda.reset_peak_memory_stats()
    step_seconds=[]
    for step in range(start+1,steps+1):
        model.train()
        positions=schedule.choices(range(len(train)),k=configuration["batch_size"])
        tick=time.monotonic()
        sample=[train[i] for i in positions]
        examples=[load(x) for x in sample]
        optimizer.zero_grad(set_to_none=True)
        if benchmark and step==1:
            from torch.profiler import profile,ProfilerActivity,record_function
            from profiler_gate import scan,scope_passes
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
                loss=marginal_loss(logits_for(model,examples),supervision(sample))
                loss.backward()
                with record_function("p12/router/fused_adamw"):
                    optimizer.step()
            raw=args.output/"k4-cuda-trace.json"
            trace.export_chrome_trace(str(raw))
            coverage=scan(raw,{"p11/model/attention/":("flash",False),
                               "p11/model/conv/":("conv",False,(3,4)),
                               "p12/router/fused_adamw":("optimizer",False)})
            attention=[k for k in coverage if k.startswith("p11/model/attention/")]
            conv=[k for k in coverage if k.startswith("p11/model/conv/")]
            if len(attention)!=11 or len(conv)!=13 or not all(scope_passes(v) for v in coverage.values()) or "p12/router/fused_adamw" not in coverage:
                raise RuntimeError("Actual K4 forward/optimizer did not use all compiled CUDA paths")
            write_atomic(args.output/"k4-profile-receipt.json",json.dumps({
                "binding":binding,"raw_trace_sha256":sha(raw),"scopes":coverage,
                "lm_attention_and_conv_backward":"Inapplicable: frozen encoder/LM run in no_grad",
                "head_backward":True})+"\n")
        else:
            loss=marginal_loss(logits_for(model,examples),supervision(sample))
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        elapsed=time.monotonic()-tick
        step_seconds.append(elapsed)
        valid=all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in parameters.values())
        nonzero=any(p.grad.abs().max().item()>0 for p in parameters.values() if p.grad is not None)
        if not valid or not nonzero or not torch.isfinite(loss) or any(p.grad is not None for p in model.base.parameters()):
            raise RuntimeError("Invalid gradient custody in blind routing")
        print(json.dumps({"step":step,"loss":loss.item(),"seconds":elapsed,"draw_positions":positions,
                          "layout":model.last_layout if benchmark else None,"peak_allocated":torch.cuda.max_memory_allocated(),
                          "peak_reserved":torch.cuda.max_memory_reserved(),
                          "trainable_parameters":sum(p.numel() for p in parameters.values()),"frozen_gradients":0}),flush=True)
        if step % interval == 0 or step == steps:
            if not benchmark:
                model.eval()
                with torch.no_grad():
                    value=sum(marginal_loss(logits_for(model,[load(x)]),supervision([x])).item() for x in validation)/len(validation)
                best=min(best,(value,step))
            path=args.output/f"step-{step:04}.pt"
            atomic_checkpoint(path,{"binding":binding,"step":step,"readout":{n:p.detach().cpu() for n,p in parameters.items()},
                                    "optimizer":optimizer.state_dict(),"schedule_rng":schedule.getstate(),
                                    "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
                                    "best_validation":best})
            write_atomic(args.output/"latest.json",json.dumps({"path":path.name,"sha256":sha(path),
                          "step":step,"best":best if not benchmark else None})+"\n")
    if benchmark:
        import statistics
        if start!=0 or len(step_seconds)!=20:
            raise ValueError("The actual benchmark must cover one clean 20-step attempt")
        steady=step_seconds[1:]
        write_atomic(args.output/"benchmark-receipt.json",json.dumps({
            "status":"pass","binding":binding,"actual_steps":20,"k":4,
            "samples_per_second":len(steady)*configuration["batch_size"]/sum(steady),
            "median_step_s":statistics.median(steady),"peak_reserved":torch.cuda.max_memory_reserved(),
            "profile_receipt_sha256":sha(args.output/"k4-profile-receipt.json")})+"\n")


@torch.no_grad()
def smoke(args,model,load,rows,binding):
    model.eval()
    examples=[load(row) for row in rows]
    logits=logits_for(model,examples)
    expected=supervision(rows)
    layout=model.last_layout
    checks=[]
    for row,value,ex,ls in zip(rows,logits,examples,layout,strict=True):
        lengths=[end-start for start,end in ls["audio_spans"]]
        contiguous=all(e<b for (_,e),(b,_) in zip(ls["audio_spans"],ls["audio_spans"][1:]))
        if lengths!=[len(audio) for audio in ex.audio] or not contiguous or max(e for _,e in ls["audio_spans"])>=ls["valid_tokens"]:
            raise ValueError("Candidates do not have four distinct valid attention spans")
        checks.append({"sample_id":row["sample_id"],"layout":ls,
                       "waveform_sha256_in_slot_order":[a["wash_sha256"] for a in row["candidates"]],
                       "candidate_encoder_token_lengths":lengths,"five_untrained_logits":value.tolist()})
    reverse=logits_for(model,[replace(ex,audio=ex.audio[::-1]) for ex in examples])
    if not torch.isfinite(logits).all() or not torch.isfinite(reverse).all() or torch.equal(reverse,logits):
        raise RuntimeError("Four-slot route is invalid or did not observe the slot change")
    if not expected[:,:-1].any() or not expected[:,-1].any():
        raise ValueError("Smoke did not exercise both supervision action types")
    write_atomic(args.output/"smoke-receipt.json",json.dumps({
        "status":"pass","fixture_only":args.fixture,"binding":binding,"examples":checks,
        "accepts_selection_and_generation":True,"slot_reversal_changed_untrained_logits":True,
        "accuracy_evaluated":False},allow_nan=False)+"\n")


def evaluation_conditions(load,row,example,diagnostics):
    original=tuple(range(4))
    yield {"variant_id":"base","order":original},example
    if not diagnostics:
        return
    for order in itertools.permutations(original):
        if order!=original:
            yield {"variant_id":"perm-"+"".join("ABCD"[i] for i in order),"order":order},replace(
                example,audio=tuple(example.audio[i] for i in order))
    for slot,candidate in enumerate(row["candidates"]):
        for gain in (-3,3):
            audio=list(example.audio)
            audio[slot]=load.load_sound(candidate,gain=gain)
            yield {"variant_id":f"gain-{chr(65+slot)}-{'p3' if gain>0 else 'm3'}","order":original,"slot":slot,"gain_db":gain},replace(example,audio=tuple(audio))
    audio=tuple(load.load_sound(c,zero=True) for c in row["candidates"])
    yield {"variant_id":"zero-audio","order":original},replace(example,audio=audio)


@torch.no_grad()
def predict(args,model,load,rows,binding):
    ckpt=torch.load(args.checkpoint,map_location="cuda",weights_only=False)
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    if ckpt["binding"]!=binding or ckpt["readout"].keys()!=parameters.keys():
        raise ValueError("Router checkpoint is incompatible")
    for key,param in parameters.items():
        param.copy_(ckpt["readout"][key])
    model.eval()
    part=args.output/f"{args.split}-parts"
    part.mkdir(exist_ok=True)
    expected={"binding":binding,"checkpoint_sha256":sha(args.checkpoint),"split":args.split}
    with (part/"predict.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=part/"identity.json"
        if identity.exists():
            if json.loads(identity.read_text())!=expected:
                raise ValueError("Frozen prediction run identity differs")
        else:
            write_atomic(identity,json.dumps(expected,sort_keys=True)+"\n")
        records=[]
        probes=[]
        for row in rows:
            if row["split"]!=args.split:
                continue
            sid=row["sample_id"]
            if not sid.isalnum():
                raise ValueError("Invalid anonymized sample ID")
            saved=part/(sid+".jsonl")
            if not saved.exists():
                ex=load(row)
                completed=[]
                for condition,alternate in evaluation_conditions(load,row,ex,args.split in ("test","validation")):
                    data={"sample_id":sid,**condition,"status":"ok"}
                    try:
                        value=logits_for(model,[alternate])[0]
                        if not torch.isfinite(value).all():
                            raise RuntimeError("Nonfinite action logits")
                        action=int(value.argmax())
                        data.update(action=ACTIONS[action],selected_asset_id=row["candidates"][condition["order"][action]]["asset_id"]
                                    if action<4 else None,in_bank_margin=float(value[:4].max()-value[4]),
                                    rejection_score=float(rejection_score(value)),logits=value.float().tolist())
                    except RuntimeError as exc:
                        data.update(status="failed",reason=str(exc),rejection_score=None,action=None,logits=None)
                    completed.append(data)
                write_atomic(saved,"".join(json.dumps(x,allow_nan=False)+"\n" for x in completed))
            unit=jsonl(saved)
            ids={row["variant_id"] for row in unit}
            if len(ids)!=len(unit) or len(ids)!=33 or "base" not in ids or "zero-audio" not in ids:
                raise ValueError("Stored predictions do not cover each registered variant exactly once")
            records.extend(item for item in unit if item["variant_id"]!="zero-audio")
            probes.extend(item for item in unit if item["variant_id"]=="zero-audio")
        if not records:
            raise ValueError("No requested evaluation rows")
        for title,output in ((args.split,records),(args.split+"-audio-dependency",probes)):
            write_atomic(args.output/(title+".jsonl"),"".join(json.dumps(x,allow_nan=False)+"\n" for x in output))


@torch.no_grad()
def predict_onsets(args,model,load,rows,tokenizer):
    from model import Sample
    from scipy.signal import find_peaks
    from extract_query import prompt_tokens
    prefix,suffix=prompt_tokens(tokenizer)
    ids=set(args.demo_ids.read_text().splitlines())
    chosen=[row for row in rows if row["sample_id"] in ids]
    if {row["sample_id"] for row in chosen} != ids:
        raise ValueError("Unknown fixed demo sample IDs")
    model.eval()
    with (args.output/"predicted-onsets.jsonl").open("x") as out:
        for row in chosen:
            source=row["video"]
            parts=load.visual.crop(source["feature_id"],*source["window_s"],for_timing=True,video_sha256=source["sha256"])
            slow,fast,fast_pts,counts,slow_pts,targets,video=[t.cuda() for t in parts]
            empty=model.prefix[:0]
            no_audio=torch.empty((0,768),device="cuda",dtype=torch.bfloat16)
            sample=Sample("blind","blind","timing",prefix,suffix,empty,
                          fast,fast_pts,slow,counts,slow_pts,no_audio,no_audio,targets,
                          video,targets*0,video&False,targets*0,video&False)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                result=model.base([sample])["timing"][0][1][:,0].float().sigmoid()
            value=result.masked_fill(~video,-1).tolist()
            indices=find_peaks([-1,*value,-1],height=.8,distance=2)[0]-1
            print(json.dumps({"sample_id":row["sample_id"],"onset_threshold":.8,
                              "onset_s":[float(targets[int(i)]) for i in indices],
                              "source":"frozen p11-v2 joint visual-only timing prediction",
                              "target_pts_s":targets.tolist(),"onset_probabilities":result.tolist()}),
                  file=out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","smoke","benchmark","train","predict","timing"))
    for key in ("manifest","snapshot","cache","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--prior",type=Path,default=PRIOR)
    p.add_argument("--media-root",type=Path)
    p.add_argument("--visual-index",type=Path)
    p.add_argument("--foundation",type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--benchmark-receipt",type=Path)
    p.add_argument("--demo-ids",type=Path)
    p.add_argument("--split",default="test")
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--thin-fixture",action="store_true")
    a=p.parse_args()
    config_path=ROOT/"configs/experiment-v1.json"
    config=json.loads(config_path.read_bytes())
    rows=jsonl(a.manifest)
    if not rows or any(len(row["candidates"])!=4 for row in rows):
        p.error("Provide the normalized four-candidate manifest")
    if a.thin_fixture and not a.fixture:
        p.error("A projected slice export must remain fixture-only")
    if any(bool(row["fixture_only"]) != a.fixture for row in rows):
        p.error("Use --fixture only with the isolated engineering inputs")
    if a.fixture and a.phase in ("train","predict","timing"):
        p.error("Context-cropped fixture is ineligible for formal results")
    if a.phase=="prepare":
        if a.media_root is None:
            p.error("prepare requires --media-root")
        prepare(a,rows,config)
        return
    if a.visual_index is None or a.foundation is None:
        p.error("runtime requires --visual-index and --foundation")
    if a.phase=="predict" and a.checkpoint is None:
        p.error("predict requires --checkpoint")
    if a.phase=="timing" and a.demo_ids is None:
        p.error("timing requires the fixed demo selection")
    a.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    base,tok,pos,identity=load_foundation(a.prior,a.snapshot,a.foundation,config)
    torch.manual_seed(config["seed"])
    from profiler_gate import install_lm_attention_gate
    install_lm_attention_gate()
    model=BlindRouter(base,tok,pos,width=config["trainable_width"]).cuda()
    binding={"config":sha(config_path),"manifest":sha(a.manifest),"audio_index":sha(a.cache/"index.json"),
             "visual_index":sha(a.visual_index),"official_model":identity["model_sha256"],
             "foundation_checkpoint":config["foundation_checkpoint_sha256"],
             "foundation_actual_payload":identity["p11_actual_inference_payload_sha256"],
             "source":{str(path.relative_to(ROOT)):sha(path) for path in
                       [Path(__file__),*sorted((ROOT/"src").glob("*.py"))]}}
    from gpu_runtime import runtime_signature
    binding["runtime"]=runtime_signature()
    binding["fixture_only"]=a.fixture
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 is required")
    if a.phase=="train":
        if a.benchmark_receipt is None:
            p.error("Formal training requires a passing current K4 benchmark receipt")
        gate=json.loads(a.benchmark_receipt.read_bytes())
        if gate["status"]!="pass" or gate["binding"]!=binding or gate["actual_steps"]!=20 or gate["k"]!=4:
            raise ValueError("Formal training and the actual K4 benchmark differ")
    load=TensorInput(a,config)
    if a.phase in ("benchmark","train","predict"):
        comparison=None
        if a.phase=="benchmark":
            train=[row for row in rows if row["split"]=="train"]
            draws=random.Random(config["seed"]).choices(range(len(train)),k=config["batch_size"])
            examples=[load(train[i]) for i in draws]
            model.eval()
            with torch.no_grad():
                native=logits_for(model,examples).float()
        changed=model.install_compiled_conv()
        if a.phase=="benchmark":
            with torch.no_grad():
                compiled=logits_for(model,examples).float()
            if not torch.isfinite(native).all() or not torch.isfinite(compiled).all():
                raise RuntimeError("Nonfinite compiled convolution warmup")
            comparison={"layers":changed,"sample_indices":draws,"layout":model.last_layout,
                        "native_vs_compiled_max_abs_readout_logit":float((compiled-native).abs().max()),
                        "no_optimizer_update":True}
            write_atomic(a.output/"conv-routing-precheck.json",json.dumps(comparison)+"\n")
    if a.phase=="smoke":
        smoke(a,model,load,rows,binding)
    elif a.phase=="predict":
        predict(a,model,load,rows,binding)
    elif a.phase=="timing":
        predict_onsets(a,model,load,rows,tok)
    else:
        from gpu_runtime import forbid_processes
        with (a.output/"fit.lock").open("a") as lock, patch("subprocess.Popen", side_effect=forbid_processes):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if bool(a.resume) != (a.output/"latest.json").exists():
                raise ValueError("Use a clean run directory or resume the committed checkpoint")
            fit(a,model,load,rows,config,binding,a.phase=="benchmark")


if __name__=="__main__":
    main()
