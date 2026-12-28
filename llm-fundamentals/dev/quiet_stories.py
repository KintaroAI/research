"""F133. Blinded single-reader learning on paired story streams."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

import matched_text as mt
from twice_learn import job, F128, read, save, fingerprint

TRIALS, N, OFFSET = 12, 16384, 4068
CONDITIONS = ('Plain', 'Gradual')
SHARDS = {
    10: 'fac43c8bc11e6eb47fe689be299b94804e09840fe8e50e4036f955b7ce71dac4',
    11: '7928b0c108b48160627509bfadb282cf6edbdbeff804daf4a03fe68e407fbb89',
    12: '00f60f559c3ad1f233bc92b4a6c457555dc4764721cc7ca4938748cc6a746ade',
    13: '59342e8ad2467ff74b9cedf6bc037fcb6ae80b145254d23575308ec840cb13ef',
    14: 'f9b48ed1802e1ded06b0cb0c0d42b55a821f35a0ebaf4b63d114c25bf4b9bb94',
    15: '987a64878139d8daae6df56c9056d477f58edcf993d42c2c2d145c4ae7f335fa',
    16: '8c0cdcb2a12095ec92af107e4cf812a2d05fdc0145dca6c95ba44b4177fa3d57',
    17: 'daedfc6a899da434010856a43f1b2ab5847489c67584d7dfa41096f692abb4cb',
}


def material(prior, rng):
    assert mt.digest((prior/'data.json').read_bytes()) == F128
    seen = set()
    with np.load(prior/'data.npz') as data:
        assert {k:mt.digest(data[k].tobytes()) for k in data} == read(prior/'data.json')['sha256']
        for key in ('pretrain','tests','Fresh','Control'):
            for row in data[key]:
                seen.update(job.fragments(bytes(row)))
        plays = data['Fresh'][OFFSET:OFFSET+8192][data['fresh_labels'][:8192]]
    assert plays.shape == (2048,129)
    rows, index, rejected = [], [], 0
    for shard, digest in SHARDS.items():
        file = mt.FILES['data03'][0].with_name(f'data{shard:02}.json')
        blob = file.read_bytes()
        assert mt.digest(blob) == digest
        for i,story in enumerate(json.loads(blob)):
            if story['source'] != mt.TAGS['H']:
                continue
            raw = mt.normalize(story['story'])
            if len(raw)<129:
                continue
            t = int(rng.integers(len(raw)-128))
            row = raw[t:t+129]
            pieces = set(job.fragments(row))
            if not seen.isdisjoint(pieces):
                rejected += 1
                continue
            seen.update(pieces)
            rows.append(row)
            index.append((shard,i,t))
            if len(rows)==TRIALS*N:
                break
        print(shard,len(rows),'stories,',rejected,'rejected')
        if len(rows)==TRIALS*N:
            break
    assert len(rows)==TRIALS*N
    ix = rng.permutation(len(rows))
    plain = np.frombuffer(b''.join(rows),np.uint8).reshape(-1,129)[ix]
    return plain.reshape(TRIALS,N,129), np.asarray(index,np.int32)[ix], plays, rejected


def insert(plain,plays,trial):
    rng = np.random.default_rng(1332800+trial)
    change = np.zeros(N,bool)
    for block in range(8):
        slots = rng.choice(1024,32+64*block,replace=False)
        change[OFFSET+1024*block+slots] = True
    out = plain.copy()
    out[change] = plays[rng.permutation(len(plays))]
    return out, change


def run(prior,root,trial,stream,source):
    job.te.configure()
    torch.set_num_threads(1)
    name = f'{trial:02}-{stream}'
    folder = root/(name+'.writing')
    folder.mkdir()
    # Only the ordered byte rows enter the fit. No test or alarm inputs.
    rows = torch.tensor(np.load(root/(name+'.npy')),dtype=torch.long)
    start = prior/'initial'/('02','03')[trial%2]/'Early'/'Single'
    state = job.load(start/'00000.pt')
    assert fingerprint(state)==read(start/'state.json')['fingerprints']['0']
    learner = job.restore(state,1)
    assert learner[2]==[32768]
    costs = np.empty((N,128),np.float32)
    stamps = {}
    now = monotonic()
    for i,row in enumerate(rows):
        loss,chosen = job.step(learner,row,'Single',None,None)
        assert chosen==0 and learner[2]==[32769+i]
        costs[i] = loss[:,0]
        if i+1 in (OFFSET, OFFSET+128, OFFSET+8192, N):
            snap = job.model_state(*learner)
            stamps[str(i+1)] = fingerprint(snap)
            torch.save(snap,folder/f'{i+1:05}.pt')
            print(name,i+1,round(monotonic()-now,2),flush=True)
    np.save(folder/'loss.npy',costs)
    save(folder/'state.json',dict(source=source,torch=str(torch.__version__),
                                   trial=trial,seed=2702+trial%2,stamps=stamps))
    folder.rename(root/name)


def main(prior,root,jobs):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require CPU with assertions')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=job.DEV,text=True).strip()
    root.mkdir(parents=True,exist_ok=False)
    plain,addresses,plays,rejected = material(prior,np.random.default_rng(1332701))
    np.save(root/'addresses.npy',addresses)
    hashes = {}
    for trial,rows in enumerate(plain):
        mixed,changed = insert(rows,plays,trial)
        assert np.array_equal(changed,np.any(rows!=mixed,axis=1))
        for stream,batch in zip(CONDITIONS,(rows,mixed),strict=True):
            name = f'{trial:02}-{stream}'
            hashes[name] = mt.digest(batch.tobytes())
            np.save(root/(name+'.npy'),batch)
    save(root/'data.json',dict(hashes=hashes,rejected=rejected))
    with ProcessPoolExecutor(max_workers=jobs,mp_context=get_context('spawn')) as pool:
        for task in as_completed([pool.submit(run,prior,root,t,s,source)
                                  for t in range(TRIALS) for s in CONDITIONS]):
            task.result()


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
