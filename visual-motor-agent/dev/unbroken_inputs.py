"""Task 00321. Observe the same 48k frames from two starts with no reset on changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import cadence_tape as tapes
import cross_data as data
from folio_eval import archive
from folio_train import initial
from priming_audit import require
import shared_vision
from shift_train import M
from stream_live import save
from suffix_model import costs,predict
import tempo_inputs
from trace_train import original

LENGTH,PIECES = 48000,16
D,DISCS,A = 0,1,2
STABLE,RAPID,MOTION = 0,1,2
STARTS = (0,3000)


def actions(i,seed=321):
    phase = int(np.random.default_rng([seed,i,1]).integers(7))
    rng = np.random.default_rng([seed,i,2])
    rules,speeds = np.empty((2,357),np.uint8)
    j,r,p = 0,(A if i%2==0 else D),(STABLE if i%4<2 else RAPID)
    while j<len(rules):
        end = j+int(rng.integers(48,81) if p==STABLE else rng.integers(8,17))
        rules[j:end],speeds[j:end] = r,p
        j,r,p = end,A-r,1-p
    return phase,rules,speeds


def display(i,board,seed=321,interrupt=False):
    phase,rules,speeds = actions(i,seed)
    if interrupt:
        require(i==0 and (rules[19:22]==A).all(),"Pulse must interrupt a stable A run")
        rules[20],speeds[20] = D,RAPID
    d = np.r_[0,np.cumsum(rules==D,dtype=np.int64)]
    a = np.arange(len(d))-d
    pages = data.substitute(board[(np.arange(16)-a[:,None])%16],d[:,None])
    ix = (phase+np.arange(2500))//7
    frames = data.render(pages)[ix]
    labels = rules[np.maximum(ix-1,0)]
    pace = speeds[np.maximum(ix-1,0)]
    return frames,labels,pace,phase,rules


def movie(seed=321):
    boards = np.array([np.random.default_rng([seed,i,0]).permutation(16) for i in range(PIECES)],np.uint8)
    groups = [boards,tempo_inputs.sample_boards()]
    if seed!=321:
        groups.append(np.array([np.random.default_rng([321,i,0]).permutation(16)
                                for i in range(PIECES)],np.uint8))
    tempo_inputs.validate(np.concatenate(groups))
    config = tapes.make_config(tapes.environments()["discs"],auto_reset=True)
    sim = tapes.make_world(1,config,seed=seed)
    frames = np.empty((LENGTH,64,64),np.uint8)
    labels = np.full(LENGTH,DISCS,np.uint8)
    pace = np.full(LENGTH,MOTION,np.uint8)
    phase = np.empty(PIECES,np.uint8)
    rules = np.empty((PIECES,357),np.uint8)
    null = np.zeros((1,3))
    for i,board in enumerate(boards):
        sl = slice(3000*i,3000*i+2500)
        frames[sl],labels[sl],pace[sl],phase[i],rules[i] = display(i,board,seed)
        for j in range(500):
            obs = sim.observe() if i==j==0 else sim.step(null)[0]
            frames[3000*i+2500+j] = obs["image"][0,...,0]
    return frames,dict(boards=boards,phase=phase,actions=rules,labels=labels,pace=pace)


@torch.inference_mode()
def encode(vision,frames,n=LENGTH):
    model = shared_vision.load("cpu",folder=vision)
    chunks = []
    for i in range(0,n,384):
        ix = np.arange(i,i+384)[:,None]+np.arange(4)
        chunks.append(model.codes(torch.from_numpy(frames[ix%LENGTH]))[:,0].numpy())
    return np.concatenate(chunks)


@torch.inference_mode()
def probe(job):
    out,vision,discs,indices = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frames = np.load(out/"frames.npy",mmap_mode="r")
    clips = np.load(out/"clips.npy",mmap_mode="r")
    base,_ = original(discs,960000)
    model,net = initial(vision,"cpu")
    M.bind(base["weights"],net.parameters())
    batches = []
    for batch in indices:
        idx = batch*64+np.arange(64)[:,None]
        codes = torch.from_numpy(clips[(idx+4*np.arange(8))%LENGTH])
        target = torch.from_numpy(frames[(idx+np.arange(24,32))%LENGTH])
        batches.append(costs(*predict(model,net,codes[:,:6]),codes[:,6:],target).numpy())
    return np.concatenate(batches)


def run(out,vision,discs,workers,seed=321):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    frames,record = movie(seed)
    archive(out/"frames.npy",frames,False)
    save(out/"stream.npz",record)
    print("Observed 48k frames",flush=True)
    clips = encode(vision,frames)
    require(clips.shape==(LENGTH,64,4,4) and np.isfinite(clips).all(),"Invalid clips")
    archive(out/"clips.npy",clips,False)
    print("Encoded every four-frame start",flush=True)
    # Each row depends only on its own 32 consecutive frames. The consumer omits
    # all rows crossing the start of its order and never receives a later row.
    parts = np.array_split(np.arange(LENGTH//64),workers)
    jobs = [(out,vision,discs,indices) for indices in parts]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        loss = np.concatenate(list(pool.map(probe,jobs)))
    require(loss.shape==(LENGTH,2) and np.isfinite(loss).all() and (loss>=0).all(),"Invalid probe errors")
    archive(out/"loss.npy",loss,False)
    print("Predicted 48k individual windows",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    run(**vars(p.parse_args()))
