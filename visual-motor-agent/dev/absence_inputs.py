"""Task 00332. An uninterrupted A / motion continuation of vm-00315."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

import cadence_tape as tapes
import cross_data
from folio_eval import archive
from folio_train import initial
from priming_audit import require
from shift_train import M
import shared_vision
from stream_live import save
from suffix_model import costs, predict
import tempo_inputs
from trace_train import original
from unbroken_inputs import A, DISCS

SEED = 332
BLOCKS, PERIOD, LETTERS = 80, 3000, 2500
LENGTH = BLOCKS * PERIOD
SAVES = (0, 500, 3000, 6000, 12000, 24000, 48000, 96000, 120000,
         144000, 168000, 192000, 216000, LENGTH)
CHECKPOINTS = tuple(sorted(SAVES + (1000,)))
FRAMES = "18fffa1e9cadc757c5fbc0a67c93b937b283a615930d1e2504afbe6ddadecbb1"
CHECKPOINT = "9798d55543131412a6e9162f9f51739bf21e0fad700506aadb350c3146bb353a"
SELECTION = "758eacb0234a5059be7b0343b39c56b6e77fbc932f2c6194ac212d134155fdfe"
ROUTER = "b4f991fd6fc9e878be5e2f7b37e956acaa82b300e22027436e5b94b7d6c30197"
CAL = "8af4a6bc0d879883fd18c8d6a3815aa1e524047dbd86b946dc25641347129ec5"
KEYS = "1be86646016ddcb1e7c3cf0882cac579b6943b6f9f5e09fbccc785915479df39"


def verify(path, digest):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"Wrong input {path}")
    return path


def boards(seed, count):
    return np.array([np.random.default_rng([seed,i,0]).permutation(16)
                     for i in range(count)], np.uint8)


def shift(board, phase):
    steps = (np.arange(LETTERS) + int(phase)) // 7
    # Sixteen shifts return the original board.
    pages = board[(np.arange(16) - np.arange(16)[:,None]) % 16]
    return cross_data.render(pages)[steps % 16]


def continuation(prior):
    old = np.load(verify(prior/"frames.npy", FRAMES), mmap_mode="r")
    require(old.shape == (48000,64,64) and old.dtype == np.uint8, "Missing opening history")
    frames = np.empty((31+LENGTH,64,64), np.uint8)
    frames[:31] = old[-31:]
    pages = boards(SEED,BLOCKS)
    tempo_inputs.validate(np.concatenate([tempo_inputs.sample_boards(), boards(321,16),
                                          boards(324,16), pages]))
    phases = np.array([np.random.default_rng([SEED,i,1]).integers(7)
                       for i in range(BLOCKS)], np.uint8)
    labels = np.full(LENGTH, DISCS, np.uint8)
    config = tapes.make_config(tapes.environments()["discs"],auto_reset=True)
    sim = tapes.make_world(1,config,seed=SEED)
    null = np.zeros((1,3))
    for i,(page,phase) in enumerate(zip(pages, phases, strict=True)):
        offset = PERIOD*i
        frames[31+offset:31+offset+LETTERS] = shift(page,phase)
        labels[offset:offset+LETTERS] = A
        for t in range(LETTERS, PERIOD):
            obs = sim.observe() if i==0 and t==LETTERS else sim.step(null)[0]
            frames[31+offset+t] = obs["image"][0,...,0]
    return frames, dict(boards=pages,phase=phases,labels=labels)


@torch.inference_mode()
def encode(job):
    out,vision,batches = job
    torch.use_deterministic_algorithms(True)
    codec = shared_vision.load("cpu",folder=vision)
    frames = np.load(out/"frames.npy",mmap_mode="r")
    parts = []
    for b in batches:
        starts = np.arange(384*b,min(384*(b+1),len(frames)-3))
        x = torch.from_numpy(frames[starts[:,None]+np.arange(4)])
        parts.append(codec.codes(x)[:,0].numpy())
    return np.concatenate(parts)


@torch.inference_mode()
def probe(job):
    out,vision,discs,batches = job
    torch.use_deterministic_algorithms(True)
    frames = np.load(out/"frames.npy",mmap_mode="r")
    clips = np.load(out/"clips.npy",mmap_mode="r")
    state,_ = original(discs,960000)
    codec,net = initial(vision,"cpu")
    M.bind(state["weights"], net.parameters())
    parts = []
    for b in batches:
        ix = b*64 + np.arange(64)[:,None]
        z = torch.from_numpy(clips[ix+4*np.arange(8)])
        target = torch.from_numpy(frames[ix+np.arange(24,32)])
        parts.append(costs(*predict(codec,net,z[:,:6]),z[:,6:],target).numpy())
    return np.concatenate(parts)


def run(out,vision,discs,prior,workers):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    frames,record = continuation(prior)
    prepare(out,vision,discs,workers,frames,record,LENGTH)


def prepare(out,vision,discs,workers,frames,record,length):
    """Encode one continuous recording with the previous 31 frames attached."""
    require(len(frames)==length+31, "Invalid recording length")
    archive(out/"frames.npy",frames,False)
    save(out/"stream.npz",record)
    print("Generated", length, "new frames after 31 observed frames",flush=True)
    require(1<=workers<=64 and length%64==0,"Unexpected worker count or length")
    batches = np.array_split(np.arange((length+28+383)//384),workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        clips = np.concatenate(list(pool.map(encode, [(out,vision,b) for b in batches])))
        require(clips.shape==(length+28,64,4,4) and np.isfinite(clips).all(),"Invalid clips")
        archive(out/"clips.npy",clips,False)
        print("Encoded",len(clips),"four-frame starts",flush=True)
        batches = np.array_split(np.arange(length//64),workers)
        loss = np.concatenate(list(pool.map(probe, [(out,vision,discs,b) for b in batches])))
    require(loss.shape==(length,2) and np.isfinite(loss).all() and (loss>=0).all(),"Invalid loss")
    archive(out/"loss.npy",loss,False)
    print("Scored",len(loss),"completed examples with the frozen predictor",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","prior"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=32)
    run(**vars(parser.parse_args()))
