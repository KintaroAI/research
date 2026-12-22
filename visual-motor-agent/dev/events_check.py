"""Task 00301. Audit the clock, autonomous continuations and all scored decisions on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from alignment_check import glyphs
import cross_check as cross
import folio_check as F
from folio_check import require
from shift_check import grids, IDS, pixels
from suffix_model import DIGESTS


METHODS = ("Hold","Events","OriginalChoice")
# At age three, physical offsets -23..0 belong to these four successive displays.
CANONICAL = 3+(np.arange(-23,1)+3)//7


def clock(history):
    """Find runs by equality. A negative deadline denotes a raw model forecast."""
    require(history.shape[1]==24,"Expected only observed frames")
    n = len(history)
    period,age = np.zeros((2,n),np.uint8)
    deadlines = np.full((n,8),-1,np.int8)
    normalized = history.copy()
    for i,clip in enumerate(history):
        changes = (clip[1:]!=clip[:-1]).reshape(23,-1).any(1)
        edges = np.r_[0,1+np.flatnonzero(changes),24]
        lengths = np.diff(edges)
        if len(lengths)<4 or lengths[-3]!=lengths[-2] or lengths[-2]<4:
            continue
        width = lengths[-2]
        period[i],age[i] = width,lengths[-1]-1
        normalized[i] = clip[edges[-5:-1][CANONICAL]]
        remaining = width-lengths[-1]
        require(remaining>=0,"Overdue change on a regular test clock")
        deadlines[i] = ([0]*remaining+[1]*width+[2]*width)[:8]
    return normalized,period,age,deadlines


def assemble(raw,last,first,second,deadlines):
    """Reconstruct all Hold and Events deadlines from three images or a raw forecast."""
    held = raw.copy()
    events = raw.copy()
    for j,change in enumerate(deadlines.T):
        same,advance,again = change==0,change>0,change==2
        held[same,:,j] = last[same,None]
        held[advance,:,j] = first[advance]
        events[:,:,j] = held[:,:,j]
        events[again,:,j] = second[again]
    return np.stack((held,events))


def imagine(normalized,prediction):
    """Shift one display. The only new pixels come from this predictor's rounded +7."""
    require(prediction.dtype==np.uint8 and prediction.shape==normalized[:,0].shape,
            "Expected the rounded candidate")
    pages = np.stack((normalized[:,12],normalized[:,19],normalized[:,23],prediction),1)
    return pages[:,CANONICAL]


def forecast(model,x):
    codes = model.codes(torch.from_numpy(x))
    y = codes[:,5:]+model.predictor.ahead_block(codes)
    first = (255*model.paint(y)[:,6]).round().clamp(0,255).byte().numpy()
    return first,codes


@torch.inference_mode()
def continuation(model,source,history,reference):
    """Run all 128 normalized boards through each expert twice, without a target input."""
    first,second = np.empty((2,128,2,64,64),np.uint8)
    for expert,tick in enumerate(DIGESTS):
        cross.restore(source/"Reduced",tick,model)
        for i in (0,64):
            s = slice(i,i+64)
            x = pixels(history[s])
            current,z = forecast(model,x)
            first[s,expert] = current
            second[s,expert] = forecast(model,imagine(x,current))[0]
            prefix = z[:,3:4]+model.predictor.ahead_block(z[:,:4].contiguous())
            latent = (prefix-z[:,4:]).double().square().flatten(1).mean(1)
            image = model.paint(prefix).double()-torch.from_numpy(x[:,16:]).double()/255
            loss = np.column_stack((latent,image.square().flatten(1).mean(1)))
            np.testing.assert_allclose(loss,reference["loss"][s,expert],rtol=1e-5,atol=1e-8)
    np.testing.assert_array_equal(first,reference["pixels"],strict=True)
    return first,second


def boards(rule,duration):
    cycle = cross.pages(rule,grids())
    tape = np.repeat(cycle[np.arange(-5,3)],duration,axis=0)
    start = 5*duration-23
    clips = np.concatenate([tape[i:i+32].swapaxes(0,1) for i in range(start,start+duration)])
    return clips[:,:24],IDS[clips[:,24:]]


def stream_history(actions,b):
    page = grids()[b]
    pages = [*cross.pages("D",page)[-4:],page]
    for a in actions:
        old = pages[-1]
        pages.append(cross.NEXT[old] if a else np.roll(old,1))
    tape = np.repeat(pages,7,axis=0)
    clips = np.lib.stride_tricks.sliding_window_view(tape,24,axis=0).swapaxes(1,2)
    return np.concatenate([clips[i:i+7*len(actions):7] for i in range(5,12)]),np.array(pages[5:])


def raw(parent,key,rows=slice(None)):
    """Read only vm-00284's original predictions and raw comparison losses."""
    with np.load(parent/(key+".npz"),allow_pickle=False) as f:
        fields = dict(loss=f["loss"][rows],pixels=f["pixels"][0,rows])
        for name in ("sample","guesses"):
            if name in f and rows==slice(None):
                fields[name] = f[name][0]
    return fields


def choices(loss):
    require(loss.shape==(len(loss),2,2) and loss.dtype==np.float32
            and np.isfinite(loss).all() and (loss>=0).all(),"Invalid comparison")
    return (loss[:,1].sum(1)<loss[:,0].sum(1)).astype(np.uint8)


def validate(data,history,original,canonical=None):
    """Each resampled input equals an actual seven-frame history at age three."""
    normalized,period,age,deadlines = clock(history)
    np.testing.assert_array_equal(data["period"],period,strict=True)
    np.testing.assert_array_equal(data["age"],age,strict=True)
    expected = original["loss"].copy()
    regular = period>0
    if canonical is not None:
        reference,loss = canonical
        rows = np.flatnonzero(regular)%len(reference)
        np.testing.assert_array_equal(normalized[regular],reference[rows],strict=True)
        expected[regular] = loss[rows]
    else:
        require(not regular.any(),"Unexpected motion regularity")
    np.testing.assert_array_equal(data["loss"],expected,strict=True)
    choice = choices(expected)
    return np.stack((choice,choice,choices(original["loss"]))),deadlines


def letters(data,original,history,deadlines,first,second):
    """Verify every candidate at +7, every glyph at +1..8 and the complete examples."""
    rows = np.arange(len(history))%128
    samples = np.arange(0,len(rows),128)
    last = history[:,-1]
    codes = assemble(original["guesses"],IDS[last],glyphs(first)[rows],glyphs(second)[rows],deadlines)
    images = assemble(original["pixels"][:,:,None],pixels(last),first[rows],second[rows],deadlines[:,6:7])
    movies = assemble(original["sample"],pixels(last[samples]),first[rows[samples]],
                      second[rows[samples]],deadlines[samples])
    np.testing.assert_array_equal(codes,data["guesses"],strict=True)
    np.testing.assert_array_equal(images[:,:,:,0],data["pixels"],strict=True)
    np.testing.assert_array_equal(movies,data["sample"],strict=True)
    np.testing.assert_array_equal(glyphs(data["pixels"]),data["guesses"][:,:,:,6])


def letter_counts(trials,duration):
    (a,ta),(d,td) = trials
    conflicts = ta[:,6]!=td[:,6]
    joint = (a[:,6]&d[:,6]&conflicts).reshape(duration,-1).sum(1)
    counts = conflicts.reshape(duration,-1).sum(1)
    result = dict(joint=dict(total=int(counts.sum()),correct=int(joint.sum()),
                             by_age=joint.tolist(),denominators=counts.tolist()))
    for name,hits in (("A",a),("D",d)):
        result[name] = dict(total=hits[:,6].size,correct=int(hits[:,6].sum()),
                            horizons=hits.sum((0,2)).tolist())
    result["mean"] = 100*(a.sum()+d.sum())/(a.size+d.size)
    return result


def feedback(initial,errors):
    """Use the most recent strict win before the current forecast, retaining ties."""
    a,d = errors[...,0],errors[...,1]
    result = np.empty(a.shape,np.uint8)
    result[...,0] = initial
    for j in range(1,a.shape[-1]):
        result[...,j] = np.where(a[...,j-1]==d[...,j-1],result[...,j-1],d[...,j-1]<a[...,j-1])
    return result


def stream(data,initial,reference,targets,actions):
    # All seven ages predict one change at +7. Compare both methods with the
    # original age-three forecasts for each of the 512 actual histories.
    frames = data["pixels"].reshape(2,7,512,2,64,64)
    np.testing.assert_array_equal(frames,np.broadcast_to(reference,frames.shape),strict=True)
    delta = reference.astype(np.int32)-pixels(targets)[:,None]
    costs = (delta**2).sum((-2,-1))
    path = feedback(initial.reshape(3,7,512)[:,:,0],np.broadcast_to(costs,(3,7,512,2)))
    misses = np.count_nonzero(glyphs(reference)!=IDS[targets][:,None],axis=-1)
    actual = misses[np.arange(512),path].sum(-1)
    ideal = misses[np.arange(512),actions].sum()
    return path.reshape(3,-1),np.stack((actual,np.full_like(actual,ideal)),axis=1)


def comparison(row,baseline):
    joint = row["7"]["joint"]
    passed = (100*joint["correct"]>=95*joint["total"] and
              abs(row["Discs"]["food"]["hits"]-baseline["Discs"]["food"]["hits"])*100<=2048 and
              row["Stream"]["misses"]<=baseline["Stream"]["misses"])
    for d in ("5","9"):
        now,old = row[d],baseline[d]
        passed &= (now["mean"]-old["mean"]>=5 and
                   100*(now["joint"]["correct"]-old["joint"]["correct"])>=-old["joint"]["total"])
    fast = row["5"]["joint"]
    require(sum(fast["denominators"][3:])==3810,"Wrong two-change denominator")
    hits = sum(fast["by_age"][3:])
    return dict(transfer=bool(passed),two=100*hits>=75*3810,hits=hits)


def check(out,vision,parent,source,crossing):
    torch.use_deterministic_algorithms(True)
    model = F.initial(vision)
    for tick,digest in DIGESTS.items():
        with (source/"Reduced"/f"{tick}.pt").open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==digest,"Wrong predictor")
    require(len(np.unique(F.LETTERS[IDS],axis=0))==16,"Pixel and glyph changes differ")
    summary = json.loads((out/"summary.json").read_text())
    rows = summary["results"]
    baseline = json.loads((parent/"summary.json").read_text())["results"]["Raw"]
    with np.load(out/"routes.npz",allow_pickle=False) as f:
        saved = dict(f)
    usage = {}

    def routes(key,path):
        np.testing.assert_array_equal(path,saved[key],strict=True)
        usage[key] = {m:np.bincount(p,minlength=2).tolist() for m,p in zip(METHODS,path,strict=True)}

    trials = {d:{m:[] for m in METHODS} for d in (5,7,9)}
    for rule in ("A","D"):
        ref = raw(parent,rule+"7",slice(384,512))
        standard = boards(rule,7)[0][384:512]
        first,second = continuation(model,source,standard,ref)
        for d in trials:
            key = rule+str(d)
            history,truth = boards(rule,d)
            original = raw(parent,key)
            with np.load(out/(key+".npz"),allow_pickle=False) as f:
                data = dict(f)
            path,deadlines = validate(data,history,original,(standard,ref["loss"]))
            routes(key,path)
            letters(data,original,history,deadlines,first,second)
            for j,method in enumerate(METHODS):
                guess = data["guesses"][min(j,1),np.arange(len(history)),path[j]]
                trials[d][method].append((guess==truth,truth))
            print(key,"autonomous predictions and all eight horizons matched",flush=True)
    for d,trial in trials.items():
        for method in METHODS:
            expected = letter_counts(trial[method],d)
            actual = rows[method][str(d)]
            for key in ("A","D","joint"):
                require(expected[key]==actual[key],"Wrong letter counts")
            require(abs(expected["mean"]-actual["mean"])<1e-10,"Wrong mean accuracy")

    blocks = []
    for recording in cross.recordings():
        e,s = recording.regular()
        blocks.append(recording.frames[e[:,None],s[:,None]+np.arange(-23,1)])
    original = raw(parent,"Discs")
    with np.load(out/"Discs.npz",allow_pickle=False) as f:
        data = dict(f)
    path,_ = validate(data,np.concatenate(blocks),original)
    routes("Discs",path)
    for k in ("pixels","sample"):
        np.testing.assert_array_equal(data[k],np.stack([original[k]]*2),strict=True)
    cross.check_metric(original["pixels"][np.arange(len(path[0])),path[0]],baseline["Discs"])
    require(all(rows[m]["Discs"]==baseline["Discs"] for m in METHODS),"Motion results changed")

    with np.load(crossing/"rapid_short.npz",allow_pickle=False) as f:
        actions,index = f["actual"][1],f["index"][1]
        require(f["base"][1,0]==1 and actions.shape==(512,),"Wrong stream opening")
    with np.load(crossing/"cache.npz",allow_pickle=False) as f:
        openings = f["boards"][index]
    totals = np.zeros((3,2,7),np.int64)
    for b in range(4):
        key = f"Stream{b}"
        history,targets = stream_history(actions,b)
        original = raw(parent,key)
        s = slice(1536,2048)
        np.testing.assert_array_equal(history[s,-1],openings[b])
        with np.load(out/(key+".npz"),allow_pickle=False) as f:
            data = dict(f)
        initial,deadlines = validate(data,history,original,(history[s],original["loss"][s]))
        require((deadlines[:,6]==1).all(),"Unexpected number of transitions")
        path,counts = stream(data,initial,original["pixels"][s],targets,actions)
        routes(key,path)
        totals += counts
    for method,(counts,ideal) in zip(METHODS,totals,strict=True):
        require(rows[method]["Stream"]==dict(misses=int(counts.sum()),by_age=counts.tolist(),
                                            informed=ideal.tolist()),"Stream scores disagree")
    comparisons = {m:comparison(rows[m],baseline) for m in METHODS}
    require(usage==summary["usage"] and set(usage)==set(saved),"Wrong copy usage or route keys")
    require(comparisons==summary["comparison"],"Wrong transfer or two-change test")
    events = comparisons["Events"]
    require(summary["advance"]==(events["transfer"] and events["two"]),"Wrong decision")
    print("Verified raw fallback, all stream choices, usage, counts and decisions")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","parent","source","crossing"):
        p.add_argument("--"+k,type=Path,required=True)
    check(**vars(p.parse_args()))
