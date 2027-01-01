"""F604. Let a frozen model choose its next read before it gives one answer."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import time

import torch

from continuous import Journal
from memory_fetch import digest
from memory_reader import START, END, Reader, save, load
from memory_policy import LETTERS, Browsing, choose, response_prompt
from memory_choice_cases import dataset, make_cases, query, supplied, setup
from memory_choice_scores import report

SPEC = Path(__file__).resolve().parents[1]/"tasks/00592-memory-reader-choices.json"
BATCH = 48


@torch.no_grad()
def evaluate(reader, prompts, *, menus=None, pilot=False):
    """Independent contexts, each scored at its final position without padding."""
    ids = [reader.single(c) for c in LETTERS]
    tokens = reader.tokenizer([START+p+END for p in prompts],add_special_tokens=False)["input_ids"]
    buckets = defaultdict(list)
    results = [None]*len(prompts)
    for i,s in enumerate(tokens):
        buckets[len(s)].append(i)
    start = time.monotonic()
    n, billed = 0, 0
    for width,group in sorted(buckets.items()):
        for i in range(0,len(group),BATCH):
            ix = group[i:i+BATCH]
            x = torch.tensor([tokens[j] for j in ix], device="cuda")
            z = reader.embed(x)
            scores = reader.logits(z)
            if pilot:
                direct = reader.net(input_ids=x, use_cache=False,logits_to_keep=1).logits[:,-1]
                torch.testing.assert_close(scores, direct.float(),rtol=0,atol=0)
                assert all(reader.tokenizer.decode(tokens[j]) == START+prompts[j]+END for j in ix)
            assert torch.isfinite(scores).all()
            top = scores.topk(2,dim=-1)
            for j, tid, values, restricted in zip(ix,top.indices.tolist(),top.values.tolist(),
                                                   scores[:,ids].tolist(),strict=True):
                top_word = reader.tokenizer.decode([tid[0]]) if values[0]>values[1] else ""
                if menus is None:
                    results[j] = dict(width=width, answer=top_word, ids=tid, logits=values)
                else:
                    ops = menus[j]
                    scores_for_ops = restricted[:len(ops)]
                    pick = choose(ops,scores_for_ops)
                    letter = LETTERS[ops.index(pick)] if pick else ""
                    results[j] = dict(width=width, options=ops, scores=scores_for_ops, action=pick,
                                      letter=letter, raw=top_word)
            n += len(ix)
            billed += len(ix)*width
    print(f"{n} contexts, {billed} positions, {time.monotonic()-start:.2f}s",flush=True)
    return results


def route(reader, states, pilot, seed=604):
    logs = [[] for _ in states]
    for turn in range(2):
        ix, prompts, menus = [], [], []
        for i,s in enumerate(states):
            if s.options() and not any(c["action"] is None for c in logs[i]):
                public = (s.query.activity + "\n" + s.query.item).encode()
                order = int.from_bytes(sha256(public).digest()[:4], "big")
                menu, prompt = s.menu(seed+2*order+turn)
                ix.append(i)
                prompts.append(prompt)
                menus.append(menu)
        if ix:
            decisions = evaluate(reader,prompts,menus=menus,pilot=pilot)
            for i,choice in zip(ix,decisions,strict=True):
                logs[i].append(choice)
                if choice["action"] is not None:
                    states[i].take(choice["action"])
    return logs


def execute(reader, src, target, pilot):
    target.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    reader.single("Unknown")
    records = dataset(src)
    with Journal(src/"journal.jsonl",readonly=True) as store:
        cases = list(make_cases(records,store))
        counts = setup(records,cases,store) if pilot else None
        states = [Browsing(store,query(c),hide_second=c["kind"]=="missing") for c in cases]
        logs = route(reader, states, pilot)
        for c,s,log in zip(cases,states,logs,strict=True):
            c.update(choices=log,trace=s.trace,oracle=[h.trace() for h in supplied(store,c)])
        for mode in ("selected","supplied","off"):
            prompts = []
            for c, s in zip(cases,states,strict=True):
                evidence = s.hits if mode=="selected" else supplied(store,c) if mode=="supplied" else []
                prompts.append(response_prompt(c["question"],evidence))
            print(mode,flush=True)
            answers = evaluate(reader,prompts,pilot=pilot)
            for c,a in zip(cases,answers,strict=True):
                c[mode] = a
    stats = report(cases)
    save(target/"scores.json",stats)
    with (target/"rows.jsonl").open("x") as file:
        for c in cases:
            file.write(json.dumps(c,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n")
    save(target/"timing.json", dict(batch=BATCH, seconds=time.monotonic()-started,
         peak=torch.cuda.max_memory_allocated(), **reader.info))
    if pilot:
        for i,c in enumerate(cases):
            if c["kind"] in ("missing", "conflict"):
                original = cases[i-1]
                assert c["question"] == original["question"] and c["trace"][0]["value"] == original["trace"][0]["value"]
                for k in ("options","action"):
                    assert c["choices"][0][k] == original["choices"][0][k]
                counts["same-first"] += 1
        counts["prompts"] = sum(len(x)+3 for x in logs)
        save(target/"preflight.json", dict(spec_sha256=digest(SPEC), **reader.info,
            observations=[dict(metric="errors",group=k,count=v,value=0) for k,v in counts.items()]))
    for kind in ("initial","middle","current","city","missing","conflict"):
        s = stats["cells"][kind]
        print(kind, *(f"{k}={s[k]}" for k in ("n","sufficient","strict","supplied","off")))
    print("Complete",stats["complete"])


def main(stage, model, source, output):
    assert __debug__ and stage in ("pilot","run","verify")
    reader = Reader(model)
    assert not any(p.requires_grad for p in reader.net.parameters())
    path, src = Path(output),Path(source)
    if stage == "pilot":
        execute(reader,src/stage,path/stage,True)
        return
    pre = load(path/"pilot/preflight.json")
    assert pre["spec_sha256"]==digest(SPEC) and all(pre[k]==v for k,v in reader.info.items())
    actual = {o["group"]:o for o in pre["observations"]}
    spec = load(SPEC)
    for group in ("input","control","measurement"):
        for r in spec[group]:
            assert actual[r["group"]]["count"]>=r["min_count"] and actual[r["group"]]["value"]==0
    if stage=="run":
        execute(reader,src/stage,path/stage,False)
    else:
        with tempfile.TemporaryDirectory() as scratch:
            for mode in ("pilot","run"):
                folder = Path(scratch)/mode
                execute(reader,src/mode,folder,mode=="pilot")
                for f in ("scores.json","rows.jsonl"):
                    assert digest(folder/f)==digest(path/mode/f)
                    print("Verified", mode, f, digest(folder/f))


if __name__=="__main__":
    main(*sys.argv[1:])
