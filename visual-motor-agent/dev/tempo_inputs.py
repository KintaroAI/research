"""Task 00320. Compare overlapping forecasts at matched and unfamiliar display speeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

import cadence_tape as tapes
import cross_check as C
import cross_data as data
import envelope_inputs as E
from folio_train import initial
from keys_model import chunks
from priming_audit import require
from shift_train import M
from spread_inputs import feature
from stream_live import save
from suffix_model import costs, predict
from trace_train import original

N = 112
CONDITIONS = ("Random 7",*(f"{n} age {t}" for n in (7,6,8) for t in range(n)),
              *(f"Jitter {i+1}" for i in range(7)))


def schedules():
    age = np.zeros((len(CONDITIONS),N),np.uint8)
    durations = np.full((*age.shape,10),7,np.uint8)
    age[0] = np.random.default_rng([320,1]).integers(7,size=N)
    j = 1
    for n in (7,6,8):
        for a in range(n):
            durations[j],age[j] = n,a
            j += 1
    for k in range(7):
        rng = np.random.default_rng([320,2,k])
        durations[j] = rng.choice([5,7,9],size=(N,10))
        age[j] = rng.integers(0,durations[j,:,0].astype(int))
        j += 1
    return durations,age


def sample_boards():
    rng = np.random.default_rng(320)
    return np.array([rng.permutation(16) for _ in range(2*N)],np.uint8)


def validate(boards):
    known = list(C.C.grids())
    for w,n in (("A",5720),("D",8432)):
        known.extend(data.grid(w,i) for i in range(n))
    for w,j,n in E.VISITS:
        if w!="Discs":
            known.extend(data.grid(w,i) for i in range(j,j+n))
    for seed,count in ((303,64),(304,224)):
        rng = np.random.default_rng(seed)
        known.extend(rng.permutation(16).astype(np.uint8) for _ in range(count))
    for stream,n in ((E.handoff_run,8),(E.transition_inputs,32),(E.radius_inputs,64)):
        known.extend(stream.initial(i) for i in range(n))
    ids = {C.identity(x) for x in known}
    for x in boards:
        key = C.identity(x)
        require(key not in ids,"Repeated board orbit")
        ids.add(key)


def letters(boards,durations,age):
    require((age<durations[:,0]).all() and (durations.sum(1)>=age+38).all(),"Invalid schedule")
    until = durations.cumsum(1)-age[:,None]
    turns = (np.arange(38)[None,:,None]>=until[:,None,:]).sum(-1)[...,None]
    a = np.take_along_axis(boards[:N,None,:],(np.arange(16)-turns)%16,axis=2)
    d = data.substitute(boards[N:,None,:],turns)
    return data.render(np.concatenate([a,d]))


def motion():
    config = tapes.make_config(tapes.environments()["discs"],auto_reset=True)
    sim = tapes.make_world(1,config,seed=320)
    frames = np.empty((N,38,64,64),np.uint8)
    action = np.zeros((1,3))
    for t in range((N-1)*500+38):
        item = sim.observe() if t==0 else sim.step(action)[0]
        i,j = divmod(t,500)
        if j<38:
            frames[i,j] = item["image"][0,...,0]
    return frames


@torch.inference_mode()
def probe(job):
    i,vision,discs,out = job
    torch.use_deterministic_algorithms(True)
    if i<0:
        frames = np.load(out/"motion.npy")
    else:
        duration,age = schedules()
        frames = letters(sample_boards(),duration[i],age[i])
    state,_ = original(discs,960000)
    codec,net = initial(vision,"cpu")
    M.bind(state["weights"],net.parameters())
    hashes = np.stack([np.frombuffer(hashlib.sha256(x).digest(),np.uint8) for x in frames])
    features,loss = [],[]
    for b in chunks(frames):
        values = []
        for j in range(7):
            x = b[:,j:j+32].contiguous()
            context = codec.codes(x[:,:24])
            if j==0:
                features.append(feature(context.numpy()))
            y = codec.codes(x[:,24:])
            values.append(costs(*predict(codec,net,context),y,x[:,24:]).numpy())
        loss.append(np.stack(values,1))
    return hashes,np.concatenate(features),np.concatenate(loss)


def run(out,vision,discs,workers):
    out.mkdir(parents=True,exist_ok=True)
    boards = sample_boards()
    validate(boards)
    durations,age = schedules()
    clips = motion()
    if (out/"motion.npy").exists():
        np.testing.assert_array_equal(clips,np.load(out/"motion.npy"),strict=True)
    else:
        np.save(out/"motion.npy",clips)
    print("Validated board orbits and collected 112 motion clips",flush=True)
    rows = []
    jobs = [(i,vision,discs,out) for i in range(-1,len(CONDITIONS))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outputs = pool.map(probe,jobs)
        shared = next(outputs)
        for name,part in zip(CONDITIONS,outputs,strict=True):
            rows.append([np.concatenate((a,b)) for a,b in zip(part,shared,strict=True)])
            print(name,"probes ready",flush=True)
    hashes,features,loss = map(np.stack,zip(*rows))
    require(np.isfinite(loss).all() and (loss>=0).all(),"Invalid probe")
    np.testing.assert_allclose(np.linalg.norm(features,axis=2),1,rtol=1.e-12)
    save(out/"inputs.npz",dict(boards=boards,durations=durations,age=age,sha256=hashes,
                               features=features,loss=loss))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
