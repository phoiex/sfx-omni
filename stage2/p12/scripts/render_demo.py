"""Render frozen predictions on the exact silent clip, using 48 kHz masters."""
import argparse
from collections import defaultdict
import hashlib
from html import escape
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT.parents[1] / "2026-11-21/p115-sfx-bank"
BANK_SHA = "84ecb39cda1783877ea54c39cfb8aad918ae68b98a450b8a3ec77f71e9392f08"
RATE = 48000
DURATION = 5
SLOTS = "ABCD"


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def rows(file):
    return [json.loads(line) for line in file.read_text().splitlines() if line]


def score_action(values, threshold, omni):
    if values is None:
        return None, None
    n = max(range(4),key=lambda i:values[i])
    confidence = values[n]-values[4] if omni else values[n]
    return (SLOTS[n] if confidence>=threshold else "generate"), SLOTS[n]


def bind_dataset(dataset):
    lock = json.loads((dataset/"lock.json").read_text())
    for name in ("test.model-inputs.jsonl","test.offline-scoring.jsonl","test.clap-predictions.jsonl"):
        if lock["files"][name]!=sha(dataset/name):
            raise ValueError(f"Unbound dataset file {name}")
    return json.loads((dataset/"lock.json").read_text())


def predetermined(reference):
    groups = defaultdict(list)
    for row in reference:
        key = tuple(tuple(category) for category in row["target_classes"])
        groups[key].append(row["pair_id"])
    return [sorted(set(groups[key]))[0] for key in sorted(groups)]


def mix(master, points):
    path = BANK / master["master_path"]
    if sha(path) != master["master_sha256"]:
        raise ValueError("Bank master audio changed")
    waveform = subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-map","0:a:0",
                                        "-ar",str(RATE),"-ac","2","-f","f32le","-"])
    source = np.frombuffer(waveform,dtype="<f4").reshape(-1,2)
    if not len(source) or not np.isfinite(source).all():
        raise ValueError("Invalid selected master")
    audio = np.zeros((RATE*DURATION,2),np.float32)
    placements = []
    for predicted in points:
        if not 0<=predicted<DURATION or not math.isfinite(predicted):
            raise ValueError("Predicted onset outside visible video")
        offset = round((predicted-float(master["t_attack_s"]))*RATE)
        left = max(0,offset)
        right = min(len(audio),offset+len(source))
        if right>left:
            audio[left:right] += source[left-offset:right-offset]
        placements.append({"predicted_s":predicted,"asset_t_attack_s":float(master["t_attack_s"]),
                           "start_sample_signed":offset,"retained_samples":max(0,right-left)})
    return audio, placements


def mux(video, audio, path):
    if path.exists():
        raise FileExistsError(path)
    subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(video),"-f","f32le",
                    "-ar",str(RATE),"-ac","2","-i","pipe:0","-map","0:v:0","-map","1:a:0",
                    "-c:v","copy","-c:a","aac","-b:a","192k","-movflags","+faststart",str(path)],
                   input=audio.astype("<f4",copy=False).tobytes(),check=True)
    subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(path),"-f","null","-"],check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",type=Path,required=True)
    for arg in ("omni","onsets","clap-lock","omni-lock","out"):
        cli.add_argument("--"+arg,type=Path)
    cli.add_argument("--select-only",action="store_true")
    args = cli.parse_args()
    bind_dataset(args.dataset)
    ref = rows(args.dataset/"test.offline-scoring.jsonl")
    initial_pairs = predetermined(ref)
    if args.select_only:
        for row in ref:
            if row["pair_id"] in initial_pairs:
                print(row["sample_id"])
        return
    if not (args.omni and args.onsets and args.clap_lock and args.omni_lock and args.out):
        cli.error("Rendering requires both score locks, router predictions, predicted onsets and an output directory")
    model_inputs={row["sample_id"]:row for row in rows(args.dataset/"test.model-inputs.jsonl")}
    bank_path=BANK/"manifest-sfx-bank.jsonl"
    if sha(bank_path)!=BANK_SHA:
        raise ValueError("Frozen v9 bank changed")
    bank={x["asset_id"]:x for x in rows(bank_path)}
    omni={r["sample_id"]:r for r in rows(args.omni) if r["variant_id"]=="base"}
    clap={r["sample_id"]:r for r in rows(args.dataset/"test.clap-predictions.jsonl") if r["variant_id"]=="base"}
    timings={r["sample_id"]:r for r in rows(args.onsets)}
    ct=json.loads(args.clap_lock.read_text()); ot=json.loads(args.omni_lock.read_text())
    selected = [row for row in ref if row["pair_id"] in initial_pairs]
    failures = [row for row in selected if score_action(omni[row["sample_id"]].get("logits"),ot["threshold"],True)[0]
                not in row["answers"]]
    # If the preselected set misses all failures, append the first real failure by ID,
    # retaining the preselected set and distinguishing the extra case in the index.
    if not failures:
        additional = [row for row in ref if score_action(omni[row["sample_id"]].get("logits"),ot["threshold"],True)[0]
                      not in row["answers"]]
        if additional:
            failure = min(additional,key=lambda r:r["sample_id"])
            if any(r["pair_id"]==failure["pair_id"] for r in selected):
                raise AssertionError("Failure selection lost its source pair")
            selected.extend(row for row in ref if row["pair_id"]==failure["pair_id"])
    if not set(r["sample_id"] for r in selected) <= timings.keys():
        raise ValueError("Run the existing timing predictor for the fixed demos and optional failure audit")
    if shutil.disk_usage(ROOT).free<30*2**30+2**30:
        raise OSError("Mac free-disk reserve would be exceeded")
    args.out.mkdir(parents=True,exist_ok=False)
    index = []
    for row in selected:
        sid = row["sample_id"]
        media = model_inputs[sid]
        video = ROOT/media["video"]["path"]
        if media["video"]["sha256"]!=sha(video) or row["pair_id"]!=media["pair_id"]:
            raise ValueError("Demo input video and model record differ")
        sample = args.out/sid
        sample.mkdir()
        assets = {s["slot"]:s["asset_id"] for s in row["slots"]}
        points = timings[sid]["onset_s"]
        ca, forced = score_action(clap[sid].get("cosines"),ct["threshold"],False)
        oa, _ = score_action(omni[sid].get("logits"),ot["threshold"],True)
        takes = []
        for name, action in (("clap-forced",forced),("omni",oa)):
            selected_asset = None
            if not action or action=="generate" or not points:
                audio=np.zeros((RATE*DURATION,2),np.float32)
                placed=[]
            else:
                selected_asset=assets[action]
                audio,placed=mix(bank[selected_asset],points)
            takes.append((name,action,selected_asset,placed,audio))
        peak=max(1.,*(float(np.abs(audio).max()) for *_,audio in takes))
        captures=[]
        for name,action,selected_asset,placements,audio in takes:
            path=sample/(name+".mp4")
            mux(video,audio/peak,path)
            captures.append({"method":name,"action":action,"asset_id":selected_asset,
                             "placements":placements,"file":str(path.relative_to(args.out)),
                             "sha256":sha(path),"shared_gain":1/peak,"silent":bool(not np.any(audio))})
        clips=[]
        for slot in media["slots"]:
            source=ROOT/slot["audio"]["path"]
            if sha(source)!=slot["audio"]["sha256"]:
                raise ValueError("Audition waveform changed")
            to=sample/(slot["slot"]+".wav")
            shutil.copyfile(source,to)
            clips.append(str(to.relative_to(args.out)))
        index.append({"sample_id":sid,"pair_id":row["pair_id"],"scoring_state":row["set_state"],
                      "curation":("fixed_class_example" if row["pair_id"] in initial_pairs else "appended_failure_audit"),
                      "video_sha256":media["video"]["sha256"],"target_classes":row["target_classes"],
                      "onset_s":points,"query":media["query"],"clap_threshold_action":ca,
                      "omni_correct_by_dataset":oa in row["answers"],"outputs":captures,"candidate_wavs":clips})
    (args.out/"index.json").write_text(json.dumps(index,ensure_ascii=False,indent=2)+"\n")
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
          '<title>P1.2 视频选库试听</title><style>body{font:16px system-ui;max-width:62rem;margin:2rem auto;padding:0 1rem;color:inherit}article{padding:1rem 0;border-top:1px solid #8887}.players{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,20rem),1fr));gap:1rem}video,audio{width:100%}p{overflow-wrap:anywhere}</style>',
          '<h1>视频选库试听</h1><p>两个版本使用同一段静音画面和同一组预测起音。CLAP 强贴总在四槽中选择最高分；Omni 可以拒识。拒识轨保留静音。</p>']
    correct_reject=next((row for row in index if row["scoring_state"]=="out_of_bank"
        and row["omni_correct_by_dataset"] and row["outputs"][1]["action"]=="generate"),None)
    false_allow=next((row for row in index if row["scoring_state"]=="out_of_bank"
        and not row["omni_correct_by_dataset"]),None)
    links=[f'<a href="#{row["sample_id"]}">{label}</a>' for row,label in
           ((correct_reject,"听正确拒识"),(false_allow,"听缺类误放")) if row is not None]
    if links:
        html.append("<p>"+" · ".join(links)+"</p>")
    for item in index:
        title=" · ".join("/".join(cat) for cat in item["target_classes"])
        state="库内有匹配" if item["scoring_state"]=="in_bank" else "四槽均不匹配"
        raw=escape(item["query"]["text"])
        onset="、".join(f"{n:.2f} s" for n in item["onset_s"]) or "未检出"
        judgment="判对" if item["omni_correct_by_dataset"] else "判错"
        html.append(f'<article id="{item["sample_id"]}"><h2>{escape(title)} · {state}</h2><p>Omni 按配对标注{judgment}</p><p>查询 {raw}</p><p>预测起音 {onset}</p><div class="players">')
        for take in item["outputs"]:
            label="CLAP 强贴" if take["method"]=="clap-forced" else "Omni 路由"
            route=take["action"] or "推理失败"
            hint="，静音" if take["silent"] else ""
            html.append(f'<div><p>{label} · {escape(route)}{hint}</p><video controls preload="metadata" src="{escape(take["file"])}"></video></div>')
        html.append('</div><div class="players">')
        for slot,path in zip(SLOTS,item["candidate_wavs"],strict=True):
            html.append(f'<label>{slot}<audio controls preload="none" src="{escape(path)}"></audio></label>')
        html.append('</div></article>')
    html.append("<script>document.addEventListener('play',e=>{for(const m of document.querySelectorAll('video,audio'))if(m!==e.target)m.pause()},true)</script></html>")
    (args.out/"index.html").write_text("\n".join(html)+"\n",encoding="utf-8")
    print(json.dumps({"examples":len(index),"output":str(args.out),"index_sha256":sha(args.out/"index.json")}))


if __name__=="__main__":
    main()
