"""Task 00303. Rebuild the physical tapes, display clocks and decisions on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from alignment_check import glyphs
import cross_check as cross
from events_check import CANONICAL, imagine
import events_model
import folio_check as F
from folio_check import require
import interval_model
from shift_check import IDS, grids, pixels
from suffix_model import DIGESTS


FIXED = dict(Four=4,Six=6,Eight=8,Ten=10)
WORLDS = (*FIXED,"Alternating","Jitter")
METHODS = ("Raw","Two","One")


def starts():
    rng = np.random.default_rng(303)
    new = np.array([rng.permutation(16) for _ in range(64)],np.uint8)
    known = list(grids())
    for code,numbers in ((241,range(0,1920,2)),(255,range(192))):
        known.extend(np.random.default_rng([code,1,i]).permutation(16).astype(np.uint8)
                     for i in numbers)
    # Substitutions are fixed offsets in cycle rank. Normalize each rotation
    # at its first letter, then choose the smallest sequence of offsets.
    rank = np.argsort(cross.CYCLE)
    rotations = (np.arange(16)[:,None]+np.arange(16))%16
    def orbit(page):
        rows = rank[page][rotations]
        return min(map(bytes,((rows-rows[:,:1])%16).astype(np.uint8)))
    seen = {orbit(page) for page in known}
    fresh = {orbit(page) for page in new}
    require(len(fresh)==64 and not seen.intersection(fresh),"Board orbit overlap")
    require(len(np.unique(F.LETTERS[IDS],axis=0))==16,"Distinct letter IDs have identical pixels")
    return new


def schedule(key):
    if key in FIXED:
        blocks = np.full((64,9),FIXED[key])
    elif key=="Alternating":
        pair = np.array([[6,10,6,10,6,10,6,10,6],[10,6,10,6,10,6,10,6,10]])
        blocks = np.tile(pair,(256,1))
    elif key=="Jitter":
        blocks = np.random.default_rng([303,1]).choice([5,7,9],size=(512,9))
    else:
        raise ValueError("Unknown display schedule")
    widths = blocks[:,6]
    board = np.repeat(np.repeat(np.arange(64),len(blocks)//64),widths)
    ages = np.concatenate([np.arange(d) for d in widths])
    return board,np.repeat(blocks,widths,axis=0).astype(np.uint8),ages.astype(np.uint8)


def physical(intervals,age):
    """Play all nine intervals in frames. The current board is display number zero."""
    tape = np.empty((len(intervals),32),np.int8)
    for i,(widths,phase) in enumerate(zip(intervals,age,strict=True)):
        sequence = np.repeat(np.arange(-6,3),widths)
        t = int(widths[:6].sum())+int(phase)
        tape[i] = sequence[t-23:t+9]
    require((tape[:,23]==0).all(),"Wrong last display")
    return tape[:,:24],tape[:,24:]


def timing(history):
    """Two and One observe completed runs only. Frame equality also works for Discs."""
    n = len(history)
    require(history.shape[1]==24,"Expected 24 visible frames")
    period = np.zeros((3,n),np.uint8)
    missing = np.zeros((3,n),bool)
    jumps = np.full((3,n,8),-1,np.int8)
    overdue = np.zeros(n,bool)
    for i,x in enumerate(history):
        starts = np.r_[0,1+np.flatnonzero((x[1:]!=x[:-1]).reshape(23,-1).any(1))]
        widths = np.diff(starts)
        if len(starts)<3 or widths[-1]<4:
            continue
        width = widths[-1]
        both = len(starts)>=4 and widths[-2]==width
        active = slice(1 if both else 2,3)
        period[active,i] = width
        missing[2,i] = len(starts)==3
        # The next boundary is at least one frame in the future, even when overdue.
        held = 24-starts[-1]
        overdue[i] = both and held>width
        wait = max(0,width-held)
        jumps[active,i] = ([0]*wait+[1]*width+[2]*width)[:8]
    return period,missing,jumps,overdue


def observed(rule,starts,board,history,future):
    steps = cross.pages(rule,starts)
    x = steps[history,board[:,None]]
    require((x[:,-1]==starts[board]).all(),"A and D do not end on the same boards")
    # Since these displays are all distinct over the observed span, timing can
    # equivalently be read on the tape indices or the actual glyph frames.
    changes = (x[:,1:]!=x[:,:-1]).any(-1)
    np.testing.assert_array_equal(changes,history[:,1:]!=history[:,:-1])
    return x,IDS[steps[future,board[:,None]]]


@torch.inference_mode()
def forecasts(model,source,x,*,again=False):
    """Use the unmodified suffix comparison and each predictor's own rounded continuation."""
    loss,movies,second = [],[],[]
    z = model.codes(torch.from_numpy(x))
    for tick in DIGESTS:
        cross.restore(source/"Reduced",tick,model)
        prefix = z[:,3:4]+model.predictor.ahead_block(z[:,:4].contiguous())
        latent = (prefix-z[:,4:]).double().square().flatten(1).mean(1)
        diff = model.paint(prefix).double()-torch.from_numpy(x[:,16:]).double()/255
        loss.append(np.column_stack((latent,diff.square().flatten(1).mean(1))))
        pred = model.paint(z[:,5:]+model.predictor.ahead_block(z))
        movie = (pred*255).round().clamp(0,255).byte().numpy()
        movies.append(movie)
        if again:
            obs = imagine(x,movie[:,6])
            next_z = model.codes(torch.from_numpy(obs))
            y = model.paint(next_z[:,5:]+model.predictor.ahead_block(next_z))
            second.append((y[:,6]*255).round().clamp(0,255).byte().numpy())
    scores = np.stack(loss,1)
    if not again:
        return scores,np.stack(movies,1)
    current = np.repeat(x[:,None,-1],2,axis=1)
    changes = np.stack((current,np.stack(movies,1)[:,:,6],np.stack(second,1)),2)
    return scores,changes


def canonical(rule,starts,model,source):
    """Both the complete and three-display cases have just 64 distinct input tapes."""
    states = cross.pages(rule,starts)
    clips = np.stack([states[np.asarray(seq)[CANONICAL]].swapaxes(0,1)
                      for seq in ((-3,-2,-1,0),(-2,-2,-1,0))])
    loss,movies = zip(*(forecasts(model,source,pixels(x),again=True) for x in clips))
    images = np.stack(movies)
    return clips,np.stack(loss),images,glyphs(images)


def compare_inputs(history,clock,clips,board):
    """Compare the code under test and vm-00286 against independently rebuilt clips."""
    period,missing,jumps,overdue = clock
    for i in range(0,len(history),64):
        rows = np.arange(i,min(len(history),i+64))
        raw = pixels(history[rows])
        seen,fields = interval_model.observe(raw)
        for key,expected in (("period",period),("missing",missing),("jumps",jumps)):
            np.testing.assert_array_equal(fields[key],expected[:,rows])
        active = period[2,rows]>0
        ref = rows[active]
        book = clips[missing[2,ref].astype(int),board[ref]]
        np.testing.assert_array_equal(seen[active][:,CANONICAL],pixels(book))
        # The previous two-interval algorithm had no phase cap. It can request
        # more than two changes on an overdue history, outside its domain.
        keep = ~overdue[rows]
        parent,_,width,_,change = events_model.normalize(raw[keep])
        np.testing.assert_array_equal(width,period[1,rows[keep]])
        use = width>0
        np.testing.assert_array_equal(parent[~use],raw[keep][~use])
        np.testing.assert_array_equal(parent[use],pixels(clips[0,board[rows[keep][use]]]))
        np.testing.assert_array_equal(change[use],jumps[1,rows[keep][use]])


def validate(data,rule,board,history,clock,book,model,source):
    period,missing,jumps,overdue = clock
    clips,loss,events,labels = book
    for k,expected in (("period",period),("missing",missing),("jumps",jumps)):
        np.testing.assert_array_equal(data[rule+"_"+k],expected)
    require(data[rule+"_period"].dtype==np.uint8 and data[rule+"_missing"].dtype==bool
            and data[rule+"_jumps"].dtype.kind=="i","Invalid timing data")
    compare_inputs(history,clock,clips,board)
    scores,route,guesses,sample = (data[rule+"_"+k] for k in ("loss","route","guesses","sample"))
    n = len(board)
    require(scores.shape==(3,n,2,2) and np.isfinite(scores).all() and (scores>=0).all(),
            "Wrong comparison evidence")
    require(guesses.shape==(3,n,8,16) and guesses.dtype==np.uint8 and guesses.max()<=F.BLANK
            and sample.shape==(3,10,8,64,64) and sample.dtype==np.uint8,"Invalid selected forecasts")
    chosen = (scores[:,:,1].sum(-1)<scores[:,:,0].sum(-1)).astype(np.uint8)
    np.testing.assert_array_equal(chosen,route,strict=True)
    np.testing.assert_array_equal(glyphs(sample),guesses[:,:10])

    rows = np.r_[np.arange(10),np.linspace(10,n-1,54,dtype=int)]
    evidence,movies = forecasts(model,source,pixels(history[rows]))
    np.testing.assert_allclose(evidence,scores[0,rows],rtol=1e-5,atol=1e-8)
    selected = movies[np.arange(len(rows)),route[0,rows]]
    np.testing.assert_array_equal(selected[:10],sample[0],strict=True)
    np.testing.assert_array_equal(glyphs(selected),guesses[0,rows])

    for j in (1,2):
        active = period[j]>0
        for values in (scores,guesses):
            np.testing.assert_array_equal(values[j,~active],values[0,~active])
        ids = np.flatnonzero(active)
        kind = missing[j,ids].astype(int)
        source_rows = board[ids]
        np.testing.assert_allclose(scores[j,ids],loss[kind,source_rows],rtol=1e-5,atol=1e-8)
        indices = (kind[:,None],source_rows[:,None],route[j,ids,None],jumps[j,ids])
        np.testing.assert_array_equal(guesses[j,ids],labels[indices],strict=True)
        expected = sample[0].copy()
        early = ids<10
        expected[ids[early]] = events[tuple(part[early] for part in indices)]
        np.testing.assert_array_equal(expected,sample[j],strict=True)
    return guesses,route


def recount(trials,clock,intervals,future,j):
    period,missing,jumps,_ = clock
    covered = period[j]>0
    wrong = covered[:,None] & (jumps[j]!=future)
    correct = covered[:,None] & ~wrong
    missed = np.zeros(future.shape,np.int64)
    result = {}
    hits = []
    for expert,(rule,(guesses,route,truth)) in enumerate(zip(("A","D"),trials,strict=True)):
        match = guesses[j]==truth
        hits.append(match[:,6])
        missed += (~match).sum(-1)
        result[rule] = dict(horizons=match.sum((0,2)).tolist(),total=match[:,6].size,
                            choice=int((route[j]==expert).sum()))
    different = trials[0][2][:,6]!=trials[1][2][:,6]
    result["joint"] = dict(correct=int((different&hits[0]&hits[1]).sum()),total=int(different.sum()))
    result.update(mean=100*(1-missed.mean()/32),covered=int(covered.sum()),
                  wrong_period=int((covered&(period[j]!=intervals[:,6])).sum()),
                  missing=int(missing[j].sum()),wrong_timing=int(wrong.sum()),
                  misses_wrong_timing=int(missed[wrong].sum()),misses_right_timing=int(missed[correct].sum()),
                  misses_fallback=int(missed[~covered].sum()))
    return result


def decisions(results):
    """Use counts rather than rounded percentages at each inclusive threshold."""
    def gain(key,reference,points):
        a,b = results[key]["One"],results[key][reference]
        delta = sum(sum(a[r]["horizons"])-sum(b[r]["horizons"]) for r in ("A","D"))
        return delta*100>=points*16*a["A"]["total"]

    regular = gain("Ten","Two",5)
    for k in FIXED:
        new,old = (results[k][a]["joint"] for a in ("One","Two"))
        regular &= 100*new["correct"]>=95*new["total"]
        if k!="Ten":
            regular &= gain(k,"Two",-1) and 100*(new["correct"]-old["correct"])>=-new["total"]
    general = regular and all(gain(k,r,-2) for k in ("Alternating","Jitter") for r in ("Raw","Two"))
    return bool(regular),bool(general)


def motion(parent,stored):
    for exam in cross.recordings():
        e,s = exam.regular()
        history = exam.frames[e[:,None],s[:,None]+np.arange(-23,1)]
        require(not timing(history)[0].any(),"Timing correction fired on open motion")
    with np.load(parent/"Discs.npz",allow_pickle=False) as f:
        require(not f["period"].any(),"Parent motion was modified")
        winner = np.argmin(f["loss"].sum(-1),axis=1)
        frames = f["pixels"]
        np.testing.assert_array_equal(frames[0],frames[1])
    with np.load(parent/"routes.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["Discs"],np.tile(winner,(3,1)))
    cross.check_metric(frames[0,np.arange(len(winner)),winner],stored)
    prior = json.loads((parent/"summary.json").read_text())["results"]["Events"]["Discs"]
    require(stored==prior,"Motion changed from Raw fallback")


def check(out,vision,source,parent):
    torch.use_deterministic_algorithms(True)
    model = F.initial(vision)
    for tick,digest in DIGESTS.items():
        with (source/"Reduced"/f"{tick}.pt").open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==digest,"Wrong predictor")
    summary = json.loads((out/"summary.json").read_text())
    pages = starts()
    books = {w:canonical(w,pages,model,source) for w in ("A","D")}
    results = {}
    for key in WORLDS:
        with np.load(out/f"{key}.npz",allow_pickle=False) as f:
            data = dict(f)
        board,intervals,age = schedule(key)
        np.testing.assert_array_equal(data["starts"],pages,strict=True)
        np.testing.assert_array_equal(data["board"],board)
        np.testing.assert_array_equal(data["intervals"],intervals,strict=True)
        np.testing.assert_array_equal(data["age"],age,strict=True)
        history,future = physical(intervals,age)
        steps = interval_model.positions(intervals,age)
        np.testing.assert_array_equal(steps,np.column_stack((history,future)))
        clock = timing(history)
        trials = []
        for w in ("A","D"):
            visible,truth = observed(w,pages,board,history,future)
            direct = interval_model.pages(w,pages[board],steps)
            np.testing.assert_array_equal(direct[:,:24],visible)
            np.testing.assert_array_equal(IDS[direct[:,24:]],truth)
            guesses,route = validate(data,w,board,visible,clock,books[w],model,source)
            trials.append((guesses,route,truth))
        results[key] = {}
        for j,method in enumerate(METHODS):
            counts = recount(trials,clock,intervals,future,j)
            recorded = summary["results"][key][method]
            for field,value in counts.items():
                if field=="mean":
                    require(abs(value-recorded[field])<1e-10,"Wrong glyph accuracy")
                else:
                    require(value==recorded[field],f"Changed {key} {method} {field}")
            results[key][method] = counts
        print(key,len(board),"rows, normalized rollouts, choices and counts verified",flush=True)
    motion(parent,summary["Discs"])
    require(decisions(results)==(summary["regular"],summary["general"]),"Decision mismatch")
    print("Verified parent motion fallback and both transfer decisions",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","source","parent"):
        p.add_argument("--"+key,type=Path,required=True)
    check(**vars(p.parse_args()))
