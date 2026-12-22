"""Task 00292. Interleave the same frozen episodes under changing dwell times."""
import argparse
from pathlib import Path

import numpy as np

import band_data
from band_model import brighter_right, preference
from confirm_data import opposite
import draws_run
import hidden_data
from priming_audit import require
from priming_scores import _read
from stream_live import save
from stream_scores import targets


DRAWS, PERIOD, ROWS = 128,768,1536


def period(rng, rapid):
    """Equal exposure to both rules. Variable rapid dwells, 0 or more bursts per visit."""
    visits = 12 if rapid else 1
    widths = np.stack([20+2*rng.multinomial(192-10*visits,[1/visits]*visits)
                       for _ in range(2)],axis=1).ravel()
    rule = np.repeat(np.arange(len(widths))%2,widths).astype(np.uint8)
    slots = np.repeat(np.arange(len(widths)),(widths-8)//11)
    counts = np.bincount(rng.choice(slots,24,replace=False),minlength=len(widths))
    sizes = iter(rng.permutation([2]*12+[3]*12))
    noise = np.zeros(len(rule),bool)
    offset = 0
    for n,w in zip(counts,widths,strict=True):
        lengths = [next(sizes) for _ in range(n)]
        slack = w-sum(lengths)-8*(n+1)
        gaps = 8+rng.multinomial(slack,[1/(n+1)]*(n+1))
        for size,gap in zip(lengths,gaps[:-1],strict=True):
            offset += gap
            noise[offset:offset+size] = True
            offset += size
        offset += gaps[-1]
    require(offset == PERIOD and noise.sum() == 60,"Unbalanced period")
    return rule,noise


def calendar(seed):
    rng = np.random.default_rng([292,seed,1])
    rapid = (np.arange(4)+seed)%2 == 1
    truth,noise = map(np.concatenate,zip(*(period(rng,r) for r in rapid),strict=True))
    index = np.empty(len(truth),np.int32)
    for k in (0,1):
        index[truth == k] = (2*rng.permutation(ROWS//2)[:,None]+np.arange(2)).ravel()
    return dict(index=index,truth=truth,noise=noise,rapid=np.repeat(rapid,PERIOD))


def calibrate(live,seed):
    # Repeat the visual calibration only, with the previously recorded actual costs.
    n = band_data.CUTOFF
    prefix = dict(live,order=range(n))
    strips = band_data.strips(False,seed=10000+seed)[0,:n]
    _,_,state = draws_run.follow(prefix,strips,False,3)
    return state["band"]["counts"][0]


def cues(seed,row,counts):
    # Use paired training/test seeds in a disjoint part of vm-00276's RNG namespace.
    # The original held-out order is R, N, S after the 3328 familiar episodes.
    strips = band_data.strips(True,seed=10000+seed)
    idx = 3328 + ROWS*row["truth"].astype(int)+row["index"]
    sign = preference(counts)
    result = dict(counts=counts)
    for j,name in ((1,"right"),(2,"shuffled")):
        side = brighter_right(strips[j,idx])
        result[name] = np.full(len(side),-1,np.int8) if sign is None else (side == sign).astype(np.int8)
    return result


def source(reference):
    """The exact same input supports opposite labels. Only the displayed outcome changes."""
    with np.load(reference/"open_inputs.npz") as f:
        test = dict(f)
    with np.load(reference/"live_inputs.npz") as f:
        threshold = float(f["threshold"])
    for (r,rt),(n,nt) in zip(hidden_data.test("R",True),hidden_data.test("N",True),strict=True):
        require(np.array_equal(r,n) and (r[:,0,-2:] == 22).all(),"Different inputs")
        require(np.array_equal(opposite(rt),nt),"Incompatible targets")
    truth = targets()
    for j,stem in enumerate(("frozen","spare_Four_63000")):
        with np.load(reference/"pages"/(stem+".npz")) as p:
            require(np.array_equal(p["R"],p["N"]),"Paired forecasts differ")
            ids = _read(p["R"])
            for k,label in enumerate("RN"):
                hits = ids == truth[label]
                require(np.array_equal(hits,test["hits"][j,k*ROWS:(k+1)*ROWS]),"Altered hits")
                require((hits == (j == k)).all(),"Expected accurate complementary candidates")
    pair = slice(3328,3328+2*ROWS)
    require((test["match"][pair] == 0).all(),"Expected one ambiguous opening")
    duration = test["duration"][pair].reshape(2,ROWS)
    np.testing.assert_array_equal(duration[0],duration[1])
    costs = np.stack([test[k][pair] for k in ("frozen","spare")],axis=1)
    noisy = np.stack([test[k+"_bursts"][pair] for k in ("frozen","spare")],axis=1)
    flip = (costs != noisy).any(1)
    alternate = np.roll(costs,ROWS,axis=0)
    require(flip.sum() == 48 and np.isfinite(costs).all(),"Incorrect reference evidence")
    np.testing.assert_allclose(noisy[flip],alternate[flip],atol=1.e-6,rtol=0)
    np.testing.assert_array_equal(noisy[flip] < threshold,alternate[flip] < threshold)
    require(np.array_equal(costs < threshold,np.arange(2)[None,:] == (np.arange(2*ROWS)//ROWS)[:,None]),
            "The two paths do not have opposite low-error regions")
    return dict(duration=duration[0],costs=costs,hits=test["hits"][:,:2*ROWS],threshold=threshold)


def prepare(out,reference):
    out.mkdir(parents=True,exist_ok=True)
    inputs = source(reference)
    live,_ = draws_run.inputs(reference)
    rows = []
    for seed in range(DRAWS):
        row = calendar(seed)
        row.update(cues(seed,row,calibrate(live,seed)))
        row["duration"] = inputs["duration"][row["index"]]
        rows.append(row)
    save(out/"source.npz",inputs)
    save(out/"stream.npz",{key:np.stack([r[key] for r in rows]) for key in rows[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","reference"):
        parser.add_argument("--"+key,type=Path,required=True)
    prepare(**vars(parser.parse_args()))
