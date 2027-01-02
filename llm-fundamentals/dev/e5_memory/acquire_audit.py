"""F646 CPU audit of frozen training choices and a single AdamW trajectory.

Reconstruct labels and scores from the training archive and top two logits.
The saved choices cannot establish the full KL or replicate the student forward pass.
"""
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from memory_fetch import FILES, REV
from .audit import load, require, save
from .campaign import verify
from .continue_audit import (F630, check_probe, hashed, prompts, teacher as check_teacher,
                             template, winners)
from .graph_audit import digest
from .prefix_audit import training

STEPS = (0,128,256,512,768,1024)
GRID = {s:(f"step{s}.json" if s else "start.json") for s in STEPS}
PARAMS = ("net.0.weight","net.0.bias","net.2.weight","net.2.bias")


def reference(qwen,prior,prefix,teacher,old):
    names = ("tokenizer.json","config.json","model.safetensors.index.json")
    require(all(digest(qwen/k)==FILES[k] for k in names) and old["reader"]["revision"]==REV,
            "Qwen revision")
    require(digest(prefix/"fit.json")==F630["fit.json"]==old["prefix"] and
            old["train"]==hashed(prior,("train.npy","train_ids.npy","table.npy")) and
            all(digest(teacher/k)==old["files"][k] for k in ("teacher.json","teacher.npy")),
            "training files")
    events = list(training())
    require(events==load(prior/"train_events.json") and len(set(events))==2688,"pair and color grid")
    config = load(qwen/"config.json")
    tokenizer = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    head,tails = template(tokenizer)
    gold,prompt_hash = prompts(prior,tokenizer,head,tails)
    report,hit = check_teacher(qwen,teacher,old,gold,tails["training"],config)
    probe = check_probe(old["probe"],hit,len(tails["training"][0]))
    vocab = config["vocab_size"]
    text = winners(load(teacher/"teacher.json")["top"]["Text"],(2688,2),vocab)[0]
    require(hit.all() and report["passed"] and np.array_equal(text,gold) and
            not (text[np.arange(len(text))^2]==gold).any() and probe["passed"] is False,
            "F643 teacher or probe")
    return gold,text,vocab,dict(prompt_ids=prompt_hash,teacher=report,probe=probe)


def state_hash(state):
    h = sha256()
    for k in sorted(state):
        h.update(state[k].contiguous().numpy().tobytes())
    return h.hexdigest()


def initial(prior):
    x,ids,table = [np.load(prior/f,allow_pickle=False) for f in ("train.npy","train_ids.npy","table.npy")]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(630)
        layers = torch.nn.Sequential(torch.nn.Linear(768,256),torch.nn.GELU(),torch.nn.Linear(256,8192))
    state = {"net."+k:v for k,v in layers.state_dict().items()}
    energy = np.square(table,dtype=np.float64).mean(1)
    rms = np.sqrt(energy[np.searchsorted(np.unique(ids),ids)].mean())
    state.update(mean=torch.tensor(x.mean(0,dtype=np.float64),dtype=torch.float32),
                 std=torch.tensor(x.std(0,dtype=np.float64),dtype=torch.float32),
                 rms=torch.tensor(rms,dtype=torch.float32))
    return state


def checkpoint(path,step,prev):
    item = torch.load(path,map_location="cpu",weights_only=True)
    state,opt = item["model"],item["optimizer"]
    require(state.keys()==prev.keys(),(step,"projection layout"))
    for k,v in state.items():
        require(v.dtype==torch.float32 and v.shape==prev[k].shape and torch.isfinite(v).all().item()
                and torch.equal(v,prev[k])==(k not in PARAMS),(step,k,"projection or normalization"))
    group, = opt["param_groups"]
    require(group["params"]==list(range(4)) and set(opt["state"])==set(range(4)) and
            group["lr"]==.0003 and group["weight_decay"]==.01 and group["eps"]==1.e-8 and
            tuple(group["betas"])==(.9,.999) and not group["amsgrad"] and not group["maximize"],
            (step,"AdamW options"))
    for i,k in enumerate(PARAMS):
        m = opt["state"][i]
        require(m["step"].item()==step and (m["exp_avg_sq"]>=0).all().item(), (step,k,"AdamW step"))
        for field in ("exp_avg","exp_avg_sq"):
            t = m[field]
            require(t.shape==state[k].shape and t.dtype==torch.float32 and
                    torch.isfinite(t).all().item() and t.any().item(),(step,k,field))
    return state


def recount(pred,gold,text):
    # Each verb has two subject orders, first A then B.
    # Success is scored independently for each of the two questions.
    hit = (pred==gold).reshape(8,2,2,2)  # pair, verb, actor order, role
    collapsed = (pred[np.arange(32)&~1]==gold).reshape(8,8)
    scores = dict(matches=int(((pred>=0)&(pred==text)).sum()),rows=int(hit.sum()),
                  cells=hit.sum((0,2)).T.tolist(),panels=int(hit.reshape(8,8).all(1).sum()),
                  role_pairs=int(hit.all(3).sum()),reversal_pairs=int(hit.all(2).sum()),
                  ties=int((pred<0).sum()),collapsed_panels=int(collapsed.all(1).sum()))
    require(scores["collapsed_panels"]==0 and scores["rows"]==scores["matches"],
            "order control or teacher")
    return scores


def color(entry,c,step,gold,text,vocab,probe):
    ix = np.array([g*32+4*c+j for g in range(8) for j in (0,2,1,3)])
    require(entry["archive"]==ix.tolist() and np.array_equal(gold[ix^2],gold[ix,::-1]),
            (step,c,"archive order"))
    pred,_,values = winners(entry["top"],(32,2),vocab)
    require(np.array_equal(torch.from_numpy(values).bfloat16().double().numpy(),values),
            (step,c,"non-BF16 logits"))
    scores = recount(pred,gold[ix],text[ix])
    require(entry["scores"]==scores,(step,c,"score disagreement",scores))
    loss = entry["loss"]
    require(math.isfinite(loss) and loss>=-1.e-5,(step,c,"KL"))
    passed = (scores["matches"]>=48 and min(map(min,scores["cells"]))>=9 and
              scores["panels"]>=1 and loss<probe["initial"]["loss"])
    require(entry["passed"] is passed,(step,c,"acquisition floor"))
    if c==0 and step in (0,128):
        old = probe["initial" if step==0 else "terminal"]
        require(abs(loss-old["loss"])<=1.e-5 and
                all(scores[k]==old[k] for k in ("matches","rows","cells","panels")),
                (step,"F643 acquisition replay"))
    return dict(scores=scores,loss=loss,passed=passed)


def pooled(colors):
    return {k:np.sum([r["scores"][k] for r in colors],axis=0).tolist() for k in colors[0]["scores"]}


def trajectory(out,gold,text,vocab,probe):
    history = []
    for step,file in GRID.items():
        row = load(out/file)
        require(row["step"]==step and len(row["colors"])==8,(step,"color coverage"))
        colors = [color(item,c,step,gold,text,vocab,probe) for c,item in enumerate(row["colors"])]
        history.append(dict(step=step,colors=colors,unused=pooled(colors[1:])))
    passed_steps = [r["step"] for r in history if r["colors"][0]["passed"]]
    first = next(iter(passed_steps),None)
    passed = all(r["colors"][0]["passed"] and
                 r["colors"][0]["scores"]["panels"]>r["colors"][0]["scores"]["collapsed_panels"]
                 for r in history[-2:])
    return history,first,passed


def run(qwen,prior,prefix,teacher,out,spec):
    from .acquire import sources
    torch.set_num_threads(1)
    gate = verify(out,spec)
    old = sources(prior,prefix,teacher)
    run = load(out/"run.json")
    replay = load(out/"replay.json")
    names = ("qualification.json","step128.pt","final.pt",*GRID.values())
    files = hashed(out,names)
    require(run["files"]==files and replay["run_sha256"]==digest(out/"run.json") and
            replay["identical"] is True and run["frozen"] is True,"capture or replay hashes")
    require(gate["files"]=={k:files[k] for k in ("start.json","step128.json","step128.pt")},
            "preflight captures")
    require(gate["proof"]==hashed(teacher,("qualification.json","audit.json","stride.json")) and
            gate["reader"]==run["reader"]==old["reader"] and gate["train"]==old["train"],
            "source manifest")
    gold,text,vocab,ref = reference(qwen,prior,prefix,teacher,old)
    history,first,passed = trajectory(out,gold,text,vocab,ref["probe"])
    require(run["first"]==first and run["passed"] is passed,"first crossing or terminal decision")

    start = initial(prior)
    anchor = checkpoint(out/"step128.pt",128,start)
    final = checkpoint(out/"final.pt",1024,anchor)
    hashes = dict(initial=state_hash(start),step128=state_hash(anchor),final=state_hash(final))
    prior_fit = load(prefix/"fit.json")
    require(hashes["initial"]==gate["initial_hash"]==run["initial_hash"]==
            prior_fit["intact"]["initial_sha256"]==prior_fit["damaged"]["initial_sha256"] and
            hashes["step128"]==gate["saved_hash"] and
            hashes["final"]==run["final_hash"]==replay["final_hash"],"projection states")

    require(run["blocks"][0]==gate["block"] and
            abs(gate["block"]["first_gradient"]-ref["probe"]["first_gradient"])<1.e-5,
            "acquisition block")
    positions = 0
    width = 8+len(old["suffix_ids"][0])
    for s,t,b in zip(STEPS[:-1],STEPS[1:],run["blocks"],strict=True):
        require(b["start"]==s and b["end"]==t and b["positions"]==(t-s)*32*width and
                0<b["seconds"]<math.inf and 0<b["first_gradient"]<math.inf,(s,t,"update block"))
        positions += b["positions"]
    files.update(hashed(out,("run.json","replay.json")))
    report = dict(files=files,spec_sha256=digest(spec),states=hashes,training_positions=positions,
                  reference=ref,history=history,requests=64*8*len(history),first=first,passed=passed)
    save(out/"audit.json",report)
    print("F646 verified",report["requests"],"training decisions, first",first,"passed",passed)
    return report


if __name__=="__main__":
    if len(sys.argv)!=7:
        sys.exit("usage: python -m e5_memory.acquire_audit QWEN PRIOR PREFIX TEACHER OUT SPEC")
    run(*map(Path,sys.argv[1:]))
