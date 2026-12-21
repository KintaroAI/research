"""Tasks 00255–56. Independently reconstruct the online input and read frozen forecasts."""
import argparse
from functools import cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import shift_check as C
from folio_check import require
import wm_measures as W

CYCLE = np.array([2,7,10,3,13,8,4,0,15,6,11,1,14,5,9,12],np.uint8)
NEXT = np.empty(16,np.uint8)
NEXT[CYCLE] = np.roll(CYCLE,-1)
STEPS = (0, 96000, 192000, 480000, 720000, 959500, 960000, 963000, 972000, 1008000,
         1056000, 1104000, 1152000, 1200000, 1202000, 1206000)
TAPE = "ff181d1a357aa435017f49db2899d8402478a79766c8b60aa8591cbb9a388711"


def pages(rule, grid):
    seq = [grid]
    for _ in range(15):
        last = seq[-1]
        seq.append(np.roll(last,1,axis=-1) if rule=="A" else NEXT[last])
    return np.stack(seq)


def letters(rule):
    current = C.grids()
    moves = pages(rule,current)
    offset = np.arange(-23,9)[None,:]+np.arange(7)[:,None]
    seq = moves[offset//7].transpose(0,2,1,3)
    past, future = seq[:,:,:24], seq[:,:,24:]
    require(not np.any(np.all(future[:,:,6:7]==past, axis=-1)), "Target leaked in history")
    alternative = NEXT[current] if rule=="A" else np.roll(current,1,axis=-1)
    return past, future, current, moves[1], alternative


def identity(grid):
    # First put letter a at the start, then compare all sixteen substitution phases.
    candidates = pages("D",grid)
    rows = np.arange(16)[:,None]
    cols = (np.argmin(candidates,axis=1)[:,None] + np.arange(16)) % 16
    return min(map(bytes,candidates[rows,cols]))


def inputs(other, solo):
    if solo:
        return [(other,j) for j in range(192)]
    plan = []
    for j in range(960):
        plan.extend([("A",2*j), (other,j)])
    return plan + [("A",1920+j) for j in range(480)] + [(other,960+j) for j in range(12)]


def training(folder, other, solo, tape, model):
    plan = inputs(other, solo)
    times = (0,48000,96000) if solo else STEPS
    info = json.loads((folder/"info.json").read_text())
    for key, value in dict(seed=1, prior_updates=0, saves=list(times), mode="Pixels",
                           tests=[other] if solo else ["A",other], base_sha256=C.F.SHA256,
                           model=model.cfg, lr=3.e-5, initial_sha256=C.F.INITIAL,
                           frames_sha256=TAPE if other=="Discs" else None,
                           cycle=CYCLE.tolist() if other=="D" else None).items():
        require(info[key]==value,f"Wrong {key}")
    with np.load(folder/"training.npz") as f:
        rows = np.arange(times[-1])
        np.testing.assert_array_equal(f["starts"],rows[rows%500<=468],strict=True)
        losses,hashes=f["losses"],f["sha256"]
    require(losses.shape==(len(plan)*469,2) and losses.dtype==np.float32
            and np.isfinite(losses).all() and (losses>=0).all(),"Bad training trace")
    require(hashes.shape==(len(plan),32) and hashes.dtype==np.uint8,"Bad input hashes")
    boards = {identity(b) for b in C.grids()}
    require(len(boards)==128,"Evaluation shuffles overlap")
    previous = None
    stream = hashlib.sha256()
    for i,(rule,j) in enumerate(plan):
        if rule=="Discs":
            window=tape[j*500:(j+1)*500]
        else:
            board = np.random.default_rng([241 if rule=="A" else 255,1,j]).permutation(16).astype(np.uint8)
            key = identity(board)
            require(key not in boards,"A training orbit overlaps another board")
            boards.add(key)
            window = np.repeat(C.pixels(pages(rule,board)),7,axis=0)[np.arange(500)%112]
        require(hashlib.sha256(window).digest()==hashes[i].tobytes(),f"Input mismatch {i}")
        if 500*i in times:
            weights, previous = C.checkpoint(folder,"Pixels",500*i,0,stream.hexdigest(),previous)
            torch.nn.utils.vector_to_parameters(weights,model.predictor.parameters())
            C.F.loss_probe(model, window[:32].copy(), losses[469*i])
        stream.update(window)
    C.checkpoint(folder,"Pixels",times[-1],0,stream.hexdigest(),previous)
    print(folder.name, "verified",len(plan),"episodes and",len(losses),"optimizer updates",flush=True)
    return times


def restore(folder,t,model):
    weights=C.F.load(folder/f"{t}.pt")["weights"]
    torch.nn.utils.vector_to_parameters(weights,model.predictor.parameters())


def glyphs(folder,rule,model,times,rows):
    past,future,last,correct,other = letters(rule)
    truth, base, alternative = C.IDS[future], C.IDS[last], C.IDS[other]
    controls = dict(correct=C.IDS[correct],copy=base,opposite=alternative)
    require(set(rows)=={*controls,"optical",*(f"forecast_{t}" for t in times)}, "Missing glyph source")
    for name,ids in controls.items():
        answers = np.broadcast_to(ids[None,:,None],truth.shape)
        control = dict(external=(answers,np.ones_like(answers,bool)))
        require(C.summary(truth,base,alternative,control)==rows[name],f"Wrong {rule} {name}")
    hits = {}
    start = None
    for t in (None,*times):
        optical = t is None
        name = "optical" if optical else f"forecast_{t}"
        if not optical:
            restore(folder,t,model)
        answers=C.archive(folder/f"{rule}_{name}.npz","Pixels",model,future if optical else past,optical)
        ids, clear=answers["external"]
        if t==0:
            start = dict(external=ids[:,:,6].copy())
        require(C.summary(truth,base,alternative,answers,start)==rows[name],f"Wrong {rule} {name}")
        if not optical:
            hit=ids[:,:,6]==truth[:,:,6]
            hits[t]=(hit,hit & clear[:,:,6])
    return hits,truth[:,:,6]


@cache
def recordings():
    cfg=json.loads((Path(__file__).parent/"configs/W1_discs.json").read_text())["env"]
    return [W.Exam(dict(cfg,renew=0),seed=s) for s in (1001,3001,3002,3003)]


def check_metric(frames,record):
    totals = {k:np.zeros(3) for k in ("food","poison")}
    for block,exam in zip(np.split(frames,4),recordings(),strict=True):
        e,s=exam.regular()
        metrics=W.hold_summary(*W.read_things(exam,e,s+7,block[:,None]))
        for k in totals:
            v=metrics[k]
            part=record[k]["recordings"][str(exam.seed)]
            n=v["n"]
            require(part==dict(n=n,hits=round(v["held"][0]*n),misses=round(v["lost"][0]*n),
                               held=v["held"][0],lost=v["lost"][0]),f"Bad {k} reading")
            totals[k]+=[n,part["hits"],part["misses"]]
    for k,total in totals.items():
        row=record[k]
        np.testing.assert_array_equal(total,[row["n"],row["hits"],row["misses"]])
        for field in ("held","lost"):
            require(abs(row[field]-sum(r[field] for r in row["recordings"].values())/4)<1.e-12,
                    "Unequal recording weights")


@torch.inference_mode()
def motion(folder,model,times,rows):
    movies=[]
    for exam in recordings():
        e,s=exam.regular()
        movies.append(exam.frames[e[:,None],s[:,None]+np.arange(-23,9)])
    clips=np.concatenate(movies)
    check_metric(clips[:,23],rows["copy"])
    check_metric(clips[:,-1],rows["correct"])
    sample=np.arange(7,1024,32)
    for tick in (None,*times):
        stage="optical" if tick is None else f"forecast_{tick}"
        if tick is not None:
            restore(folder,tick,model)
        with np.load(folder/f"Discs_{stage}.npz") as save:
            images=save["pixels"]
            require(images.shape==(1024,8,64,64) and images.dtype==np.uint8,"Bad motion archive")
        x=clips[sample,24:] if tick is None else clips[sample,:24]
        z=model.codes(torch.from_numpy(x))
        if tick is not None:
            z=z[:,-1:] + model.predictor.ahead_block(z)
        pixels=(model.paint(z)*255).round().clamp(0,255).numpy()
        error=np.sqrt(((pixels-images[sample])**2).mean())
        require(error<(0.25 if tick is None else 1.0),f"Replay error {stage} {error}")
        check_metric(images[:,7],rows[stage])
        print("Discs",stage,"verified counts, sampled replay RMSE",round(float(error),5),flush=True)


def paired(hits, target, t):
    x,cx=hits["A"][t]
    y,cy=hits["D"][t]
    same=x & y
    valid=target["A"]!=target["D"]

    def block(index):
        result = {}
        for key,mask in (("all", np.ones_like(x,bool)), ("disagree",valid)):
            use = mask[index]
            nums = [int(v[index][use].sum()) for v in (x,y,same,cx & cy)]
            result[key] = dict(zip(("A","D","both","both_clear"),nums), total=int(use.sum()))
        whole = np.count_nonzero(same[index],axis=-1)
        result["all"].update(frame_total=whole.size,both_frames=int((whole==16).sum()))
        return result

    return dict(**block(slice(None)),ages={str(i):block(i) for i in range(7)})


def rate(kind,rows,name):
    reading=rows[kind][name]
    if kind=="Discs":
        return 100*reading["food"]["held"]
    return 100*reading["plus7"]["external"]["correct"]/14336


def boundary(kind,rows):
    baseline = 0 if kind=="Discs" else 6.25
    return 10+max(baseline,rate(kind,rows,"copy"),rate(kind,rows,"forecast_0"))


def check_arm(out, other, solo, model, tape, score):
    folder=out/("Solo" if solo else "Run")
    times=training(folder,other,solo,tape,model)
    tests=[other] if solo else ["A",other]
    require(score["tests"]==tests and score["saves"]==list(times),"Bad exam selection")
    rows=score["results"]
    require(set(rows)==set(tests),"Missing scores")
    hits, targets = {}, {}
    for kind in tests:
        if kind=="Discs":
            motion(folder,model,times,rows[kind])
        else:
            hits[kind],targets[kind]=glyphs(folder,kind,model,times,rows[kind])
    checks={}
    for t in times:
        key=f"forecast_{t}"
        values={k: rate(k,rows,key) for k in tests}
        ok={k: v>=boundary(k,rows)-1.e-12 for k,v in values.items()}
        for k in hits:
            gain=float(hits[k][t][1].mean()-hits[k][0][1].mean())
            ok[k]=ok[k] and gain>=.02
        item=dict(pct=values,acquired=ok)
        if len(hits)==2:
            pair=paired(hits,targets,t)
            d=pair["disagree"]
            fraction=d["both"]/d["total"]
            item.update(pairs=pair,reliable=all(ok.values()) and fraction>=.25,
                        strong=min(values.values())>=70 and fraction>=.60)
        checks[str(t)]=item
    require(score["checkpoints"]==checks,"Mismatch in checkpoint reads or acquisition")
    return checks


def check(out,other,vision,tape):
    C.F.require(W.HOLD==2,"Changed motion tolerance")
    model=C.F.initial(vision)
    frames=None
    if other=="Discs":
        frames=np.load(tape,mmap_mode="r")
        require(frames.shape==(500000,64,64) and frames.dtype==np.uint8
                and hashlib.sha256(frames).hexdigest()==TAPE,"Changed training tape")
    summary=json.loads((out/"summary.json").read_text())
    check_arm(out,other,True,model,frames,summary["Solo"])
    checks=check_arm(out,other,False,model,frames,summary["Run"])
    threshold=boundary(other,summary["Run"]["results"])
    start=checks["960000"]["pct"][other]
    before=checks["959500"],checks["960000"]
    learned={k:all(c["acquired"][k] for c in before) for k in ("A",other)}
    eligible=learned[other]
    expected=dict(test=other,checks=[959500,960000],acquired=learned,
                  joint_acquired=all(learned.values()),floor_pct=threshold,pre_pct=start,away={},back={})
    if other=="D":
        for label in ("reliable","strong"):
            expected[label]=all(c[label] for c in before)
    for t in (1008000,1200000):
        val=checks[str(t)]["pct"][other]
        expected["away"][str(t-960000)] = dict(pct=val,drop_pp=start-val,
                  substantial=eligible and start-val>=10-1.e-12,lost=eligible and val<threshold-1.e-12)
    for t in (1202000,1206000):
        val=checks[str(t)]["pct"][other]
        expected["back"][str(t-1200000)] = dict(pct=val,recovered=eligible and val>=start-2-1.e-12)
    require(summary["decision"]==expected,"Retention decisions differ")
    print("Verified all episode hashes, optimizer clocks, sampled predictions, scores and decisions.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for option in ("out","vision","tape"):
        p.add_argument("--"+option,type=Path,required=option!="tape")
    p.add_argument("--other",choices=("D","Discs"),required=True)
    torch.set_num_threads(2)
    check(**vars(p.parse_args()))
