"""Verify the two B-owned streams, then create a loader-side join."""
import argparse
import json
from pathlib import Path
import sys
import wave

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from frozen import sha


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def normalize(path, output, fixture):
    lock=json.loads((path/"lock.json").read_bytes())
    stems = ("",) if fixture else ("train.","validation.","test.")
    for name in (stem+kind+".jsonl" for stem in stems for kind in ("model-inputs","offline-scoring")):
        if sha(path/name)!=lock["files"][name]:
            raise ValueError(f"Dataset lock mismatch: {name}")
    private={r["sample_id"]:r for stem in stems for r in read(path/(stem+"offline-scoring.jsonl"))}
    actions={s:f"select_{i+1}" for i,s in enumerate("ABCD")} | {"generate":"generate"}
    rows=[]
    for model in (row for stem in stems for row in read(path/(stem+"model-inputs.jsonl"))):
        sid=model["sample_id"]
        offline=private.pop(sid)
        if model["schema_version"]!="p12-blind-router-v1" or (model["pair_id"],model["split"])!=(offline["pair_id"],offline["split"]):
            raise ValueError(f"Mismatched model and scoring pair {sid}")
        if fixture != (model["split"]=="fixture"):
            raise ValueError("Fixture and formal data may not share one file")
        media=model["video"]
        if sha(ROOT/media["path"])!=media["sha256"] or media["duration_s"]!=5 or media["audio_present"]:
            raise ValueError("Expected the exact silent five-second event")
        v=model["visual_cache"]
        if not fixture and (not v["exact_5s_eligible"] or v["context_scope"]!="exact_5s_frozen_towers"
                            or model["query"]["kind"]!="self-query"):
            raise ValueError("Ineligible visual context or query in the formal dataset")
        feature_id=v["fields"]["fast"]["tensor_key"].split("/")[1]
        candidates=[]
        for position,m,o in zip("ABCD",model["slots"],offline["slots"],strict=True):
            if (m["slot"],o["slot"])!=(position,position):
                raise ValueError("Input/scoring slot order differs")
            sound=m["audio"]
            file=ROOT/sound["path"]
            if sha(file)!=sound["sha256"]:
                raise ValueError("Fixed wash SHA differs")
            with wave.open(str(file),"rb") as obj:
                if (obj.getframerate(),obj.getnframes(),obj.getnchannels(),obj.getsampwidth())!=(16000,44000,1,2):
                    raise ValueError("Expected exact candidate sample format")
            gain=o.get("gain_audio_refs",{})
            if not fixture and model["split"] != "train":
                for sign in ("-3","3"):
                    alternate=gain[sign]
                    if sha(ROOT/alternate["path"]) != alternate["sha256"] or (
                            alternate["samples"],alternate["sample_rate_hz"]) != (44000,16000):
                        raise ValueError("Frozen evaluation level perturbation differs")
            candidates.append({"wash_path":sound["path"],"wash_sha256":sound["sha256"],
                               "asset_id":o["asset_id"],"gain":gain})
        answers=[actions[a] for a in offline["answers"]]
        if not answers or ("generate" in answers and len(answers)!=1):
            raise ValueError("Invalid eligible action set")
        rows.append({"sample_id":sid,"split":"train" if fixture else {"val":"validation"}.get(model["split"],model["split"]),
                     "fixture_only":fixture,"video":{"feature_id":feature_id,"window_s":[0.,5.],"sha256":media["sha256"],
                      "index_sha256":v["index_sha256"],"shard_sha256":v["shard_sha256"]},
                     "candidates":candidates,"acceptable_actions":answers})
    if private or len({r["sample_id"] for r in rows})!=len(rows):
        raise ValueError("Missing or duplicate samples")
    with output.open("x") as out:
        for row in rows:
            print(json.dumps(row,sort_keys=True),file=out)
    print(json.dumps({"status":"pass","engineering_fixture_only":fixture,"samples":len(rows),
                      "normalized_sha256":sha(output),"candidate_slots_per_row":4}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--fixture",action="store_true")
    a=p.parse_args()
    normalize(a.dataset,a.output,a.fixture)
