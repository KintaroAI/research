"""Task 00299. Compare readouts on the same ordered 24-frame observations."""
import argparse
from pathlib import Path

import numpy as np

from alignment_scores import route, track
import cross_data as data
import cross_discs
from folio_eval import archive
from midpoint_model import NAMES, PERIODS, WORLDS, draw, pages
from priming_audit import require
from priming_scores import _read
from shift_check import IDS
from stream_live import save


def test_boards(out,d,rows,routes):
    answers = {}
    for w in ("A","D"):
        world = w+str(d)
        with np.load(out/(world+".npz")) as f:
            routes[world] = idx = route(f)
            g = f["guesses"][:,np.arange(len(idx)),idx]
        target = IDS[pages(w,d)[1].reshape(-1,8,16)]
        correct = g==target
        answers[w] = correct[:,:,6],target[:,6]
        for name,flags in zip(NAMES,correct,strict=True):
            counts = flags.sum((0,2)).tolist()
            rows[name][str(d)][w] = dict(total=target[:,6].size,correct=counts[6],horizons=counts)
    (a,ta),(b,tb) = answers["A"],answers["D"]
    different = ta!=tb
    for name,hits in zip(NAMES,a & b & different,strict=True):
        r = rows[name][str(d)]
        r["joint"] = dict(total=int(different.sum()),correct=int(hits.sum()),
                          by_age=hits.reshape(d,-1).sum(1).tolist(),
                          denominators=different.reshape(d,-1).sum(1).tolist())
        r["mean"] = 100*(sum(r["A"]["horizons"])+sum(r["D"]["horizons"]))/(16*r["A"]["total"])


def motion(out,rows,routes):
    with np.load(out/"Discs.npz") as f:
        routes["Discs"] = idx = route(f)
        frames = f["pixels"][:,np.arange(len(idx)),idx]
    for name,images in zip(NAMES,frames,strict=True):
        rows[name]["Discs"] = cross_discs.score(np.broadcast_to(images[:,None],(len(images),8,64,64)))


def stream(out,crossing,rows,routes):
    boards,actual = draw(crossing)
    losses = np.zeros((4,2,7),np.int64)
    for b in range(4):
        key = "Stream"+str(b)
        with np.load(out/(key+".npz")) as f:
            first = route(f).reshape(7,512)[:,0]
            images = f["pixels"].reshape(4,7,512,2,64,64)
        idx = np.empty((4,7,512),np.uint8)
        current = data.render(boards[b,4:-1])
        truth = IDS[boards[b,5:]]
        for j in range(4):
            for age in range(7):
                y = images[j,age]
                selected = track(y,current,first[age])
                idx[j,age] = selected
                g = _read(y.reshape(-1,64,64)).reshape(512,2,16)
                miss = (g!=truth[:,None]).sum(-1)
                losses[j,0,age] += miss[np.arange(512),selected].sum()
                losses[j,1,age] += miss[np.arange(512),actual].sum()
        routes[key] = idx.reshape(4,-1)
    for name,(auto,ideal) in zip(NAMES,losses,strict=True):
        rows[name]["Stream"] = dict(misses=int(auto.sum()),by_age=auto.tolist(),informed=ideal.tolist())


def familiar(row,ref):
    diff = np.subtract(row["7"]["joint"]["by_age"],ref["7"]["joint"]["by_age"])
    food = row["Discs"]["food"]["hits"]-ref["Discs"]["food"]["hits"]
    return bool(diff[0]>=.3*1907 and diff[1:].sum()>=-.01*11442 and abs(food)<=.01*2048
                and row["Stream"]["misses"]<ref["Stream"]["misses"] and row["7"]["mean"]>ref["7"]["mean"])


def transfer(row,raw):
    for key in ("5","9"):
        current,base = row[key],raw[key]
        gain = current["joint"]["correct"]-base["joint"]["correct"]
        if current["mean"]-base["mean"]<5 or gain<-.01*base["joint"]["total"]:
            return False
    return True


def score(out,crossing,parent):
    routes,counts = {},{}
    rows = {k:{str(d):{} for d in PERIODS} for k in NAMES}
    for d in PERIODS:
        test_boards(out,d,rows,routes)
    motion(out,rows,routes)
    stream(out,crossing,rows,routes)
    for key in WORLDS:
        with np.load(out/(key+".npz")) as f:
            counts[key] = int((f["period"]>0).sum())
    for key in ("A","D","Discs"):
        w = key+"7" if key!="Discs" else key
        with np.load(parent/(key+".npz")) as old,np.load(out/(w+".npz")) as new:
            for field in ("copies","loss"):
                np.testing.assert_array_equal(old[field],new[field],strict=True)
            for field in ("pixels","sample")+(("guesses",) if key!="Discs" else ()):
                np.testing.assert_array_equal(old[field][:2],new[field][:2],strict=True)
    require(rows["Raw"]["7"]["joint"]["total"]==13349,"Wrong conflict mask")
    known,novel = {},{}
    for name,base in (("Middle","Raw"),("Combined","Alignment")):
        known[name] = all(familiar(rows[name],rows[ref]) for ref in ("Raw",base))
        novel[name] = known[name] and transfer(rows[name],rows["Raw"])
    save(out/"routes.npz",routes)
    archive(out/"summary.json",dict(results=rows,detected=counts,familiar=known,transfer=novel),False)
    for k,r in rows.items():
        print(k,[(d,round(r[d]["mean"],3),r[d]["joint"]["correct"]) for d in ("5","7","9")],
              r["7"]["joint"]["by_age"],r["Stream"],flush=True)
    print("Familiar",known,"transfer",novel,"detected",counts)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","crossing","parent"):
        p.add_argument("--"+key,type=Path,required=True)
    score(**vars(p.parse_args()))
