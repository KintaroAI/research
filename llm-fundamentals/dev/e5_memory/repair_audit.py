"""F621. Join the geometry and search logs and score the three prespecified criteria."""
from collections import Counter
from pathlib import Path
import sys

from .audit import load, log, require, save
from .model import digest
from .repair import ARMS
from .repair_learn import qualified


def run(work, out, spec):
    qualified(work, out, spec)
    ref = load(out/"transfer_check.json")
    geo = load(out/"geometry.json")
    require(ref["transfer_sha256"] == digest(out/"transfer.npz")
            and ref["summary_sha256"] == digest(out/"transfer.json")
            and geo["log_sha256"] == digest(out/"geometry.jsonl"), "changed replay")
    rows = {r["key"]:r for r in log(out/"geometry.jsonl")}
    primary = load(out/"open.json")["primary"]["arms"]
    transfer = load(out/"transfer.json")["arms"]
    totals = {a:Counter() for a in ARMS}
    losses = {a:Counter() for a in ARMS}
    for item in log(out/"open/public.jsonl"):
        if item["dataset"] != "longmemeval":
            continue
        path = rows.pop(item["case"])
        support = set(item["common"]["support"])
        for a, record in item["arms"].items():
            t = totals[a]
            trace = record["trace"]
            require(path["n"]==trace["n_windows"], "wrong archive")
            tail = trace.get("singleton")
            require((tail is not None)==(path["n"]%8==1), "wrong last group")
            t["reads"] += record["reads"]
            if not support:
                t["unsupported"] += 1
                t["empty"] += int(not record["ranking"])
            else:
                win = int(support <= set(record["ranking"]))
                t["complete"] += win
                t["multi" if len(support)>1 else "single"] += win
                t["eligible"] += 1
                t["singleton_complete"] += int(tail is not None)*win
                t["singleton_supported"] += int(tail is not None)
                if not win and support <= set(item["arms"]["A"]["ranking"]):
                    # A session can survive pruning after its strongest passage is gone.
                    loss = losses[a]
                    loss["n"] += 1
                    loss["multiple"] += int(len(support)>1)
                    loss["singleton"] += int(tail is not None)
                    for stage in ("top","middle","visited"):
                        loss[stage] += int(support <= set(trace[stage]))
                        best = support <= set(trace["best_"+stage])
                        loss["best_A_"+stage] += int(best)
                    loss["rank_without_best"] += int(support <= set(trace["visited"]) and not best)
            if tail is None:
                continue
            t["tails"] += 1
            for v,margin in zip(path["arms"][a],tail["margins"],strict=True):
                require(abs(v["margin"]-margin)<1e-7 and v["support"]==tail["relevant"],
                        (a,item["case"],"geometry mismatch"))
            top = path["arms"][a][-1]
            t["irrelevant_wins"] += int(top["margin"]>0 and not top["support"])
            t["visits"] += int(tail["window"] in trace["windows"])
            if top["support"]:
                t["required_window_visited"] += int(tail["window"] in trace["windows"])
                t["required_session_returned"] += int(tail["address"] in record["ranking"])
    require(not rows, "missing query")
    result = {}
    for a,t in totals.items():
        p = primary[a]
        s = p["singleton"]
        g = geo["arms"][a][-1]
        require((t["tails"],t["eligible"],t["singleton_supported"],t["unsupported"])==(64,470,58,30)
                and t["irrelevant_wins"]==s["irrelevant_won"]==g["singletons"]-g["win_support"]
                and t["visits"]==s["visited"] and t["singleton_complete"]==s["complete"]
                and t["required_window_visited"]==s["levels"]["pair"]["relevant_opened"]
                and t["complete"]==p["all"] and all(t[k]==p[k] for k in ("reads","single","multi")),
                (a,"cross-check"))
        open_ok = t["complete"]>=390 and t["reads"]<133692
        require(open_ok==p["met_open_target"], "open decision")
        require(losses[a]["n"]==p["vs"]["A"]["lost"] and
                losses[a]["visited"]==p["vs"]["A"]["lost_at_rank"], "loss partition")
        result[a] = dict(counts=dict(t), losses_vs_A=dict(losses[a]), open_target=open_ok,
                         transfer_over_A=transfer[a]["complete"]>transfer["A"]["complete"],
                         transfer_over_C=transfer[a]["complete"]>transfer["C"]["complete"],
                         calibration_vs_C=(t["irrelevant_wins"]<totals["C"]["irrelevant_wins"]
                                           and abs(g["offset"])<abs(geo["arms"]["C"][-1]["offset"])))
        print(a,result[a])
    save(out/"audit.json",result)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
