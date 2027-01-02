"""F622 open replay. The archive, query, and work logs use the F621 schema."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch

from memory_eval import example
from .audit import load, log, require, save
from .flat import cache, dot
from .inputs import damaged
from .middle import ARMS, REFS, builders, prior, check_layers
from .pairs import select
from .routing import expand
from .trial_open import History, emit, evaluate, summarize
from .verify_flat import cases, check, COPY_DIGEST, DIGESTS


class MiddleHistory(History):
    refs = REFS
    mean_pairs = ("A", "P")

    def check_layers(self):
        check_layers(self.stacks)

    def check_selections(self, traces, visits, cue):
        """Replay actual eligible quartet scores and compare complete window identities."""
        super().check_selections(traces,visits,cue)
        for arm,t in traces.items():
            choices = expand(np.asarray(t["top_groups"]),len(self.first[1]))
            scores = dot(self.stacks[arm][1][choices],cue)
            ids = choices[select(scores,self.first[1][choices],16)]
            t["middle_groups"] = sorted(ids.tolist())
            require({int(i) for j in ids for i in self.order[4*j:4*j+4]} == visits[arm][1],
                    (arm,"quartet selection"))
        require(visits["H"][:2]==visits["P"][:2] and
                all(traces["H"][k]==traces["P"][k] for k in
                    ("top_groups","middle_groups","top_reads","middle_reads","bottom_reads")),
                "changed earlier decision or work")


def parity(row, old):
    """Every prior control field except time and extra C-only diagnostics."""
    check(row,{k:v for k,v in old.items() if k!="arms"},"F621 question")
    for name in REFS:
        before, after = old["arms"][name],row["arms"][name]
        check(after,{k:v for k,v in before.items() if k not in ("retrieval_ms","query_ms","trace")},
              (row["case"],name,"F621 ranking"))
        check(after["trace"],{k:v for k,v in before["trace"].items() if not k.startswith("best_C_")},
              (row["case"],name,"F621 trace"))


def storage(bills, name, history_type=MiddleHistory):
    """Retained search vectors. Excludes temporaries, source text, order and model weights."""
    def cost(n):
        pair_size = 8 if name in history_type.mean_pairs else 4
        return 768*(((n+1)//2)*pair_size + ((n+3)//4+(n+7)//8)*4)
    return mean(cost(b["windows"]) for b in bills)


def sweep(panel,sources,folder,bank,merges,histories,history_type=MiddleHistory,compare=parity):
    previous = log(prior()/"open"/f"{panel}.jsonl")
    altered = {c.id:w for c,w in damaged(sources)} if panel == "fixed" else {}
    groups, bills, inputs = defaultdict(list), defaultdict(list), []
    total = 0
    with (folder/f"{panel}.jsonl").open("x") as stream:
        for ds,scale,case in cases(panel,sources):
            inputs.append([ds,scale,case.digest()])
            meta = dict(dataset=ds,scale=scale,case=case.id)
            history = history_type(bank,merges)
            for i,q in enumerate(case.queries,1):
                history.advance(case.records,q.at,total)
                common,answers,traces = evaluate(history,q,case.records,total,
                         panel=="copy",ds=="longmemeval",
                         altered.pop(case.id) if panel=="fixed" else None)
                for a in merges:
                    answers[a]["trace"] = traces[a]
                entry = dict(**meta,index=i,common=common,arms=answers)
                compare(entry,next(previous))
                emit(stream,entry)
                groups[ds,scale].append(entry)
                total += 1
            history.advance(case.records,len(case.records),total)
            bills[ds,scale].extend(history.billing)
            emit(histories,dict(panel=panel,**meta,snapshots=history.billing))
            if len(inputs)%500==0:
                print(panel,len(inputs),"histories passed",flush=True)
    source = sha256(json.dumps(inputs,separators=(",",":")).encode()).hexdigest()
    require(source==DIGESTS[panel] and next(previous,None) is None and not altered,
            ("coverage",panel))
    result, damage = [], {a:{} for a in merges}
    for g,entries in groups.items():
        task = summarize(g,entries,bills[g],panel=="copy",refs=history_type.refs,widths=history_type.widths)
        for a,r in task["arms"].items():
            r["mean_summary_bytes"] = storage(bills[g],a,history_type)
            r["mean_leaf_bytes"] = mean(b["windows"]*768*4 for b in bills[g])
            if panel=="fixed":
                count = dict(n=0,intact=0,damaged=0,gained=0,lost=0)
                for e in entries:
                    key, = e["common"]["support"]
                    row = e["arms"][a]
                    good,bad = key in row["ranking"], key in row["swapped"]["ranking"]
                    for k,v in zip(count,(1,good,bad,good and not bad,bad and not good),strict=True):
                        count[k] += int(v)
                damage[a][str(g[1])] = count
        result.append(task)
    print(panel,"verified",len(inputs),"histories",total*len(merges),"rankings",flush=True)
    return result,damage


def run(sources, out, history_type=MiddleHistory, compare=parity, build=builders,
        references=REFS, arms=ARMS):
    require(out.resolve()!=prior().resolve() and not (out/"open.json").exists(),"fresh output")
    reader = Path(example.__file__)
    require(sha256(reader.name.encode()+b"\0"+sha256(reader.read_bytes()).digest()).hexdigest()
            ==COPY_DIGEST,"copy reader")
    torch.set_num_threads(1)
    bank,merges = cache(os.environ["E5_CACHE"]),build()
    require(tuple(merges)==arms,"method coverage")
    folder = out/"open"
    folder.mkdir()
    panels = {}
    with (folder/"histories.jsonl").open("x") as logs:
        for panel in DIGESTS:
            panels[panel],swaps = sweep(panel,sources,folder,bank,merges,logs,history_type,compare)
            logs.flush()
            if panel=="fixed":
                damage = swaps
    primary, = (t for t in panels["public"] if t["dataset"]=="longmemeval")
    old = load(prior()/"open.json")
    for name in references:
        require(damage[name]==old["damage"][name],(name,"rotated controls"))
        v = old["primary"]["arms"][name]
        check(primary["arms"][name],{k:v[k] for k in ("all","any","single","multi","reads")},
              (name,"reference"))
    for v in primary["arms"].values():
        v["met_open_target"] = v["all"]>=390 and v["reads"]<133692
    require(sum(t["queries"] for group in panels.values() for t in group)==3637,"question count")
    save(out/"open.json",dict(primary=primary,panels=panels,damage=damage,digests=DIGESTS,k=4,
                               bootstrap=old["bootstrap"]))
    for a,v in primary["arms"].items():
        print(a,v["all"],v["single"],v["multi"],v["reads"],flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
