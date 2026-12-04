"""Same-parent held-out differences between the two frozen action systems."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"evaluation"))
from score import SEED, N_BOOT, SLOTS, action, bind, rows


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("reference","clap-predictions","omni-predictions","clap-lock","omni-lock","output"):
        p.add_argument("--"+field,type=Path,required=True)
    a=p.parse_args()
    reference=rows(a.reference)
    if {record["split"] for record in reference}!={"test"}:
        raise ValueError("Use the frozen held-out comparison")
    proof={"reference_sha256":sha(a.reference),"scorer_sha256":sha(ROOT/"evaluation/score.py")}
    guesses={}
    for name in ("clap","omni"):
        predicted=getattr(a,name+"_predictions")
        calibration=getattr(a,name+"_lock")
        lock=json.loads(calibration.read_bytes())
        if lock["method"]!=name or lock["score_py_sha256"]!=proof["scorer_sha256"]:
            raise ValueError("Calibration lock belongs to a different method/scorer")
        _, data=bind(reference,rows(predicted),name,("base",),allow_other_variants=True)
        guesses[name]={r["sample_id"]:action(data[r["sample_id"],"base"],name,lock["threshold"],SLOTS)[0]
                       for r in reference}
        proof[name]={"predictions_sha256":sha(predicted),"threshold_lock_sha256":sha(calibration)}
    fields=("five_actions","in_bank","out_of_bank")
    groups={key:defaultdict(list) for key in fields}
    for r in reference:
        sid=r["sample_id"]
        ok={key:int(guess[sid] in r["answers"]) for key,guess in guesses.items()}
        for group in ("five_actions",r["set_state"]):
            groups[group][r["video_parent"]].append((ok["omni"],ok["clap"]))
    stats={}
    for field,group in groups.items():
        rng=random.Random(SEED)
        parents=sorted(group)
        sums={key:(sum(a-b for a,b in group[key]),len(group[key])) for key in parents}
        if not parents:
            stats[field]=None
            continue
        diff,size=map(sum,zip(*sums.values()))
        distr=[]
        for _ in range(N_BOOT):
            scores=rng.choices(parents,k=len(parents))
            d,n=map(sum,zip(*(sums[x] for x in scores)))
            distr.append(d/n)
        distr.sort()
        stats[field]={"delta_omni_minus_clap":diff/size,"paired_parents":len(parents),"rows":size,
                      "omni_only_correct":sum(a and not b for arr in group.values() for a,b in arr),
                      "clap_only_correct":sum(b and not a for arr in group.values() for a,b in arr),
                      "paired_parent_bootstrap_ci95":[distr[int(.025*(N_BOOT-1))],distr[int(.975*(N_BOOT-1))]]}
    with a.output.open("x") as file:
        json.dump({**proof,"seed":SEED,"bootstrap_count":N_BOOT,"metrics":stats},file,indent=2,allow_nan=False)
        file.write("\n")
    print("PASS",a.output)


if __name__=="__main__":
    main()
