"""F625 audit: selection, evidence survival, latent controls and paired differences."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

from .audit import load, log, require, save
from .latent_fit import TRAIN, center, predictor
from .latent_open import ARMS
from .model import digest
from .repair import frozen, reference
from .route_learn import SEED, STEPS, dataset, partition, validation


def fits(work,out):
    info = load(out/"training.json")
    valid = dataset(work,"dev")
    groups = partition(valid[0],valid[2],np.random.default_rng(SEED+1))
    mu = center(dataset(work,"train")[0])
    ref = reference()
    require(info["stream_sha256"]==ref["stream_sha256"] and
            info["aux_sha256"]==load(out/"qualification.json")["aux_sha256"],"fit schedule")
    checked = {}
    for a in TRAIN:
        row = info["arms"][a]
        history = load(out/(a+"_curve.json"))
        require([j["step"] for j in history]==[0,16,64,128,*range(256,STEPS+1,256)]
                and all(np.isfinite(float(j["mean"])+float(j["aux"])) for j in history),
                ("checkpoints",a))
        selected = min(history[1:],key=lambda j:j["mean"])
        require(row["step"]==selected["step"] and row["best"]==selected["mean"] and
                row["parameters"]==ref["arms"]["C"]["parameters"],("selection",a))
        head = predictor(out,a)
        net = frozen(out,a,info)
        require(torch.equal(head.center,mu) and sum(p.numel() for p in head.parameters())==
                row["head_parameters"], ("predictor",a))
        # Same device and batching as the fit, with no optimizer or learning.
        value = validation(net.cuda(),valid,groups)
        require(np.max(abs(value-np.asarray(selected["dev"])))<1.e-6, ("saved model loss",a))
        checked[a] = dict(step=selected["step"], dev=float(value.mean()), aux=selected["aux"])
    return checked


def panel(out):
    table = load(out/"open.json")["primary"]["arms"]
    requests = [r for r in log(out/"open/public.jsonl") if r["dataset"]=="longmemeval"]
    require(len(requests)==500 and Counter(len(r["common"]["support"]) for r in requests)[0]==30,
            "missing requests")
    labels = [set(r["common"]["support"]) for r in requests]
    eligible = [i for i,s in enumerate(labels) if s]
    require(len(eligible)==470 and sum(len(s)>4 for s in labels)==14,"coverage")
    wins,totals = {},{}
    for arm in ARMS:
        r = [v["arms"][arm] for v in requests]
        hits = [labels[i]&set(row["ranking"]) for i,row in enumerate(r)]
        wins[arm] = np.array([labels[i]==hits[i] for i in eligible])
        count = dict(all=int(wins[arm].sum()),any=sum(bool(x) for x in hits),
                     single=sum(len(g)==1 and g==s for g,s in zip(labels,hits)),
                     multi=sum(len(g)>1 and g==s for g,s in zip(labels,hits)),
                     reads=sum(v["reads"] for v in r), candidates=sum(v["candidates"] for v in r))
        require(all(table[arm][k]==v for k,v in count.items()), (arm,"totals"))
        lone = [(v["trace"]["singleton"],g,h) for v,g,h in zip(r,labels,hits)
                if "singleton" in v["trace"]]
        require(len(lone)==64 and table[arm]["singleton"]["won"]==
                sum(t["margins"][2]>0 for t,g,h in lone) and
                table[arm]["singleton"]["complete"]==sum(bool(g) and h==g for t,g,h in lone),
                (arm,"lone windows"))
        count["met"] = count["reads"]<133692 and count["all"]>=390
        totals[arm] = count
    rng = np.random.default_rng(625)
    draw = rng.integers(0,len(eligible),(20000,len(eligible)),dtype=np.int16)
    pairs = {}
    for a in ARMS:
        if a=="J":
            continue
        diff = wins["J"].astype(int)-wins[a].astype(int)
        pairs[a] = dict(gained=int((diff>0).sum()),lost=int((diff<0).sum()),
                        net=int(diff.sum()),ci95=np.quantile(diff[draw].sum(1),[.025,.975]).tolist())
    return dict(totals=totals,J_vs=pairs,seed=625,draws=20000)


def paired_contexts(latent):
    """Paired article bootstrap of true-versus-displaced forced choices."""
    rows = latent["arms"]
    articles = sorted(rows["J"]["head"]["by_article"])
    require(len(articles)==latent["articles"]==44, "context articles")
    n = np.array([rows["J"]["head"]["by_article"][a]["n"] for a in articles])
    require(n.sum()==1693,"context coverage")
    draw = np.random.default_rng(625).multinomial(len(n),np.full(len(n),1/len(n)),20000)
    denom = draw@n
    scores = {}
    for arm,value in rows.items():
        for field in ("head","direct"):
            if field not in value:
                continue
            row = value[field]
            items = [row["by_article"][a] for a in articles]
            wins = np.array([v["wins"] for v in items])
            require(np.array_equal(n,[v["n"] for v in items]) and wins.sum()==row["wins"]
                    and all(v["unordered"]>=v["ordered"]-1.e-10 for v in items),
                    (arm,field,"context counts"))
            scores[arm+"_"+field] = wins
    contrasts = {}
    for k in ("J_head","J_direct"):
        pair = {}
        for ref in scores:
            if ref==k:
                continue
            delta = scores[k]-scores[ref]
            pair[ref] = dict(net=int(delta.sum()),ci95_pp=np.quantile(100*(draw@delta)/denom,
                              [.025,.975]).tolist())
        contrasts[k] = pair
    return contrasts


def run(work,out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    result = fits(work,out)
    report = load(out/"transfer.json")
    require(digest(out/"transfer.npz")==report["replay"]["transfer_sha256"],"article data changed")
    comparisons = report["arms"]["J"]
    passed = all(comparisons["vs_"+a]["direct16"][2]["ci95_pp"][0]>0 for a in ("A","C","S","R"))
    require(passed==report["decision"]["passed"],"primary decision")
    open_check = panel(out)
    conversation = {a:open_check["totals"][a]["met"] and report["arms"][a]["complete"]>
                    report["arms"]["A"]["complete"] for a in TRAIN}
    context = paired_contexts(load(out/"latent.json"))
    save(out/"audit.json",dict(checkpoints=result,article_gate=passed,
                               conversation_candidate=conversation,open=open_check,context=context))
    print("primary",passed,"conversation",conversation,"fits",result,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
