"""F605. Compare readouts with the same evidence and one different rendering."""
import json
from pathlib import Path
import sys
import tempfile
import time

import torch

from memory_fetch import digest
from memory_reader import Reader,load,save
from memory_choices import evaluate, BATCH
from memory_display_text import ARMS, checks, extract, metrics

SPEC = Path(__file__).resolve().parents[1]/"tasks/00593-memory-role-display.json"
SOURCE = {"pilot":"cecdff285e88207f8e28f7de55edf35805024ecbf83046e4c85ea2267c4603f9",
          "run":"0a0e15b8bd2a4a6d3bf6c36665f47385da5c6849e994ae30665bf27c82aa8bb1"}


def execute(reader, src, target, mode):
    target.mkdir(exist_ok=False,parents=True)
    pilot = mode=="pilot"
    path = src/mode/"rows.jsonl"
    assert digest(path)==SOURCE[mode]
    cases = [json.loads(line) for line in path.read_text().splitlines()]
    counts = checks(cases)
    rows = [{} for _ in cases]
    t = time.monotonic()
    for arm in ARMS:
        print(arm,flush=True)
        results = evaluate(reader,[extract(c,arm) for c in cases],pilot=pilot)
        if arm=="sentence":
            assert all(c["supplied"]==a for c,a in zip(cases,results,strict=True))
            counts["original"]=len(results)
        for r,a in zip(rows,results,strict=True):
            r[arm]=a
    counts["prompts"]=len(cases)*len(ARMS)
    scores = metrics(cases,rows)
    with (target/"rows.jsonl").open("x") as fd:
        for r in rows:
            fd.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
    save(target/"scores.json",scores)
    save(target/"timing.json",dict(seconds=time.monotonic()-t,batch=BATCH,
        peak=torch.cuda.max_memory_allocated(),source=SOURCE[mode],**reader.info))
    if pilot:
        save(target/"preflight.json",dict(spec_sha256=digest(SPEC),**reader.info,
              observations=[dict(group=k,count=v,metric="errors",value=0) for k,v in counts.items()]))
    for arm in ARMS:
        print(arm,scores["cells"][arm+"-valid"])
    print(scores["effects"],scores["reversal"])


def main(stage,model,src,out):
    assert __debug__ and stage in ("pilot","run","verify")
    reader = Reader(model)
    assert all(not p.requires_grad for p in reader.net.parameters())
    src,out = Path(src),Path(out)
    if stage!="pilot":
        info=load(out/"pilot/preflight.json")
        assert info["spec_sha256"]==digest(SPEC) and all(info[k]==v for k,v in reader.info.items())
        observations={o["group"]:o for o in info["observations"]}
        spec=load(SPEC)
        for group in ("input","control","measurement"):
            for r in spec[group]:
                o=observations[r["group"]]
                assert o["value"]==0 and o["count"]>=r["min_count"]
    if stage!="verify":
        execute(reader,src,out/stage,stage)
        return
    with tempfile.TemporaryDirectory() as scratch:
        for mode in ("pilot","run"):
            path=Path(scratch)/mode
            execute(reader,src,path,mode)
            for f in ("scores.json","rows.jsonl"):
                assert digest(path/f)==digest(out/mode/f)
                print("Verified",mode,f,digest(path/f))


if __name__=="__main__":
    main(*sys.argv[1:])
