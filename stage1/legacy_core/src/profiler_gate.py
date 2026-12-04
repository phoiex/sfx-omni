"""Associate actual per-call front/back CUDA kernels to scopes via Kineto trace IDs."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import json
import re
import torch
from torch.profiler import record_function


_RECOMPUTE=ContextVar("p11_checkpoint_recompute",default=False)
_FORWARD_ONLY_REASONS={"checkpoint_recompute","no_grad"}


@contextmanager
def recompute_context():
    marker=_RECOMPUTE.set(True)
    try:
        yield
    finally:
        _RECOMPUTE.reset(marker)


def checkpoint_contexts():
    return nullcontext(),recompute_context()


def model_cuda_scope(name):
    if _RECOMPUTE.get():
        name+="|fwd-only:checkpoint_recompute"
    elif not torch.is_grad_enabled():
        name+="|fwd-only:no_grad"
    return record_function(name)


def in_span(event, container):
    return (event.get("pid")==container.get("pid") and event.get("tid")==container.get("tid")
            and container["ts"]<=event["ts"]<=container["ts"]+container.get("dur",0)+1e-6)


def details(event, name):
    for key,val in event.get("args",{}).items():
        if key.casefold()==name.casefold():return val
    return None


def kernel_kind(name):
    op=name.lower()
    if re.search(r"(?<![\w:])flash::flash_",op) or op in ("flash_fwd","flash_bwd"):kind="flash"
    elif "causal_conv1d" in op:kind="conv"
    elif "fused_adam" in op or ("multi_tensor_apply_kernel" in op and "fusedadammathfunctor" in op):
        return "optimizer","fwd"
    else:return None,None
    if re.search(r"fwd|forward",op):return kind,"fwd"
    if re.search(r"bwd|backward",op):return kind,"bwd"
    return None,None


def operator_family(name):
    key=re.sub(r"[^a-z0-9]","",name.lower())
    if "flashattn" in key:return "flash"
    if "causalconv1d" in key:return "conv"
    return None


def kernel_width(name):
    found=re.search(r"causal_conv1d_\w+_kernel_traits<\s*\d+,\s*([234])\b",name,re.IGNORECASE)
    return int(found.group(1)) if found else None


def scope_passes(result):
    """Require every observed invocation to launch the intended compiled path."""
    if not result or not result.get("invocations"):
        return False
    calls=result["invocations"]
    backward=sum(x["backward_expected"] for x in calls)
    return (result["calls"]==result["verified_calls"]==result["verified_forward_calls"]==len(calls) and
            result["expected_backward_calls"]==result["verified_backward_calls"]==backward and
            all(x["forward_verified"] and x["fwd"] and (x["backward_verified"] and x["bwd"]
                if x["backward_expected"] else bool(x["forward_only_reason"])) for x in calls) and
            len({x["invocation_id"] for x in calls})==len(calls))


def scan(path, scopes):
    traces=json.loads(path.read_text())["traceEvents"]
    scopes_found={}
    events=[e for e in traces if e.get("ph")=="X" and "ts" in e]
    for e in events:
        name, _, marker = e.get("name","").partition("|fwd-only:")
        if e.get("cat")=="user_annotation" and any(name.startswith(p) for p in scopes):
            if marker and marker not in _FORWARD_ONLY_REASONS:
                raise ValueError(f"Unknown forward-only channel: {marker}")
            scopes_found.setdefault(name,[]).append((e,marker or None))
    runtimes= [e for e in events if e.get("cat") in ("cuda_runtime","cuda_driver")]
    kernel_by_correlation={}
    for e in events:
        if e.get("cat")!="kernel":continue
        cor=details(e,"correlation")
        if cor is not None:
            kernel_by_correlation.setdefault(cor,[]).append(e)
    cpu_autograd=[e for e in events if e.get("cat")=="cpu_op" and operator_family(e.get("name",""))]
    per_thread=defaultdict(list)
    for launch in runtimes:
        per_thread[(launch.get("pid"),launch.get("tid"))].append(launch)
    thread_times={}
    for thread, launches in per_thread.items():
        launches.sort(key=lambda k:k["ts"])
        thread_times[thread]=[e["ts"] for e in launches]
    backward_by_seq=defaultdict(list)
    for event in cpu_autograd:
        if "backward" in event["name"].lower():
            backward_by_seq[(operator_family(event["name"]),details(event,"sequence number"))].append(event)
    def descendant_kernels(container):
        thread=(container.get("pid"),container.get("tid"))
        times=thread_times.get(thread,[])
        first=bisect_left(times,container["ts"])
        last=bisect_right(times,container["ts"]+container.get("dur",0)+1e-6)
        return [(e,details(e,"correlation")) for launch in per_thread.get(thread,[])[first:last]
                for e in kernel_by_correlation.get(details(launch,"correlation"),[])]
    results={}
    for name, spans in scopes_found.items():
        prefix=max((p for p in scopes if name.startswith(p)),key=len)
        kind,need_bwd,*extra=scopes[prefix]
        widths=set(extra[0]) if extra else set()
        products=[]
        for ordinal,(span,reason) in enumerate(sorted(spans,key=lambda p:p[0]["ts"])):
            forward=descendant_kernels(span)
            chosen=[{"name":e["name"],"correlation":c} for e,c in forward if kernel_kind(e["name"])==(kind,"fwd")]
            actual_widths={kernel_width(k["name"]) for k in chosen}
            passed_fwd=bool(chosen) and widths.issubset(actual_widths)
            expected_bwd=need_bwd and reason is None
            linked=[]
            required_sequences=set()
            if expected_bwd:
                for node in cpu_autograd:
                    seq=details(node,"sequence number")
                    if (not in_span(node,span) or "backward" in node["name"].lower()
                        or seq is None or seq<0 or operator_family(node["name"])!=kind):
                        continue
                    node_fwd={kernel_width(e["name"]) for e,_ in descendant_kernels(node)
                              if kernel_kind(e["name"])==(kind,"fwd")}
                    if not node_fwd:
                        continue
                    required_sequences.add(seq)
                    for backward in backward_by_seq[(kind,seq)]:
                        for e,cor in descendant_kernels(backward):
                            if kernel_kind(e["name"])==(kind,"bwd") and kernel_width(e["name"]) in node_fwd:
                                linked.append({"sequence":seq,"name":e["name"],"correlation":cor,
                                               "forward_autograd":node["name"],"backward_autograd":backward["name"]})
            linked=list({(x["sequence"],x["correlation"]):x for x in linked}.values())
            complete_bwd=(bool(required_sequences) and required_sequences=={x["sequence"] for x in linked}
                          and widths.issubset({kernel_width(x["name"]) for x in linked}))
            external=details(span,"external id")
            products.append({"invocation_id":str(external) if external is not None else f"{name}:{ordinal}:{span['ts']}",
                             "annotation_ts_us":span["ts"],"annotation_tid":span.get("tid"),
                             "fwd":chosen,"bwd":linked,"forward_verified":passed_fwd,
                             "forward_only_reason":reason or (None if need_bwd else "configured_forward_only"),
                             "backward_expected":expected_bwd,"expected_sequences":sorted(required_sequences),
                             "backward_verified":expected_bwd and complete_bwd,
                             "valid":passed_fwd and (not expected_bwd or complete_bwd)})
        results[name]={"calls":len(products),"verified_calls":sum(x["valid"] for x in products),
                       "verified_forward_calls":sum(x["forward_verified"] for x in products),
                       "expected_backward_calls":sum(x["backward_expected"] for x in products),
                       "verified_backward_calls":sum(x["backward_verified"] for x in products),"invocations":products}
    return results


def install_lm_attention_gate():
    """Guard actual dispatched LFM3 calls and tag full/sliding kernels separately."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    backend=ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
    metadata={}
    def verified(module,q,k,v,mask,*args,**kwargs):
        if type(module).__name__!="Lfm3Attention":
            return backend(module,q,k,v,mask,*args,**kwargs)
        if module.config._attn_implementation!="flash_attention_2":
            raise RuntimeError("LFM3 attention attempted backend fallback")
        window=kwargs.get("sliding_window")
        layer=int(module.layer_idx)
        category=module.config.layer_types[layer]
        if (category,window) not in (("full_attention",None),("sliding_attention",256)):
            raise ValueError(f"Unexpected official window at {layer}: {category}, {window}")
        name=f"p11/model/attention/{category}/{layer}"
        metadata[name]={"layer":layer,"branch":category,"window":window,"q_shape":list(q.shape),
                        "padding_mask_shape":list(mask.shape) if mask is not None else None}
        with model_cuda_scope(name):
            return backend(module,q,k,v,mask,*args,**kwargs)
    ALL_ATTENTION_FUNCTIONS.register("flash_attention_2",verified)
    return metadata
