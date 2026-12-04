"""Apply the validation lock to the paired original and waveform-zero conditions."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"evaluation"))
from score import SLOTS, action, bind, rows


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("probe","predictions","reference","threshold-lock","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    ref=rows(a.reference)
    lock=json.loads(a.threshold_lock.read_text())
    if lock["method"]!="omni" or lock["score_py_sha256"]!=sha(ROOT/"evaluation/score.py"):
        raise ValueError("Probe must use the frozen Omni validation threshold")
    a_raw=rows(a.predictions)
    b_raw=rows(a.probe)
    if any(r["variant_id"]!="zero-audio" for r in b_raw):
        raise ValueError("Probe records must be the real zero-waveform condition")
    _, normal=bind(ref,a_raw,"omni",("base",),allow_other_variants=True)
    _, zero=bind(ref,[dict(row,variant_id="base") for row in b_raw],"omni",("base",))
    groups={}
    per_row=[]
    threshold=lock["threshold"]
    for r in ref:
        key=(r["sample_id"],"base")
        direct, _, original,_=action(normal[key],"omni",threshold,SLOTS)
        silence, _, muted,_=action(zero[key],"omni",threshold,SLOTS)
        change=None if original is None or muted is None else muted-original
        per_row.append({"sample_id":key[0],"state":r["set_state"],"original_action":direct,"zero_action":silence,
                        "original_margin":original,"zero_margin":muted,"zero_minus_original_margin":change,
                        "original_correct":direct in r["answers"],"zero_correct":silence in r["answers"]})
    for label in ("all","in_bank","out_of_bank"):
        group=[r for r in per_row if label=="all" or r["state"]==label]
        comparable=[r for r in group if r["zero_minus_original_margin"] is not None]
        shifts=[r["zero_minus_original_margin"] for r in comparable]
        groups[label]={"rows":len(group),"finite_pairs":len(comparable),"missing_pairs":len(group)-len(comparable),
                       "decision_flips":sum(r["original_action"]!=r["zero_action"] for r in comparable),
                       "mean_abs_margin_shift":mean(map(abs,shifts)) if shifts else None,
                       "original_correct":sum(r["original_correct"] for r in group),
                       "zero_correct":sum(r["zero_correct"] for r in group)}
    result={"threshold_lock_sha256":sha(a.threshold_lock),"base_sha256":sha(a.predictions),"probe_sha256":sha(a.probe),
            "reference_sha256":sha(a.reference),"groups":groups,"rows":per_row}
    with a.output.open("x") as out:
        json.dump(result,out,allow_nan=False,indent=2)
        out.write("\n")
    print("PASS",a.output)


if __name__=="__main__":
    main()
