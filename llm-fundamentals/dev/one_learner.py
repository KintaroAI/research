"""F111. Continue exactly one temporary F109 learner after the 64th update."""
from pathlib import Path
import json
import subprocess
import sys
import time
import numpy as np
import torch

import learning_routes as lr
from learning_routes import eb, te

ARMS = ('Most','Least')
PROBES = (64,256,1024,4096,16384,65536)
ENDS = tuple(sorted(set(PROBES).union(range(4096,65537,4096))))
DATA = dict(train='a0dc78867cfdaa07303eb0139d5765ed2cc7b8e4b636a7a1cb5d2d5bb8a6cd78',
            test='49f60c6c1a743a28bf3a66a67f7a6649d62e7f766640a5d3454306d242c45c95',
            offsets='00c2cc80bff4e2df749f5491e4ca9e4285a9827fa475eeaa5ae9e0472a92b0ed')


def select(winner):
    assert winner.shape == (64,) and np.all((winner >= 0) & (winner < 4))
    n = np.bincount(winner,minlength=4)
    return dict(Most=int(n.argmax()),Least=int(n.argmin()))


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def branch(folder):
    info = json.loads((folder/'state.json').read_text())
    assert info['end']==64 and info['provenance']['data']==DATA
    ctx=info['provenance']
    assert ctx['gpu']==torch.cuda.get_device_name() and ctx['order']==folder.parent.name
    assert (ctx['seed'],ctx['torch'],ctx['cuda'])==(eb.SEED,str(torch.__version__),torch.version.cuda)
    for filename,digest in ctx['code'].items():
        assert te.digest(Path(__file__).with_name(filename).read_bytes())==digest,filename
    with np.load(folder/'Table.npz') as z:
        counts = np.bincount(z['winner'],minlength=4)
        np.testing.assert_array_equal(z['prefix'].sum(2,dtype=np.float64).argmin(1),z['winner'])
        np.testing.assert_array_equal(counts,info['arms']['Table']['counts'])
        ids = select(z['winner'])
    state = load(folder/'Table.pt')
    prior = info['arms']['Table']['fingerprints']
    selected = {a:eb.returns.restore([state[j]],eb.SEED) for a,j in ids.items()}
    for a,j in ids.items():
        assert eb.fingerprints(selected[a])=={k:[v[j]] for k,v in prior.items()}
    return ids, selected


def advance(models,rows,start,end):
    """The same child predicts and receives feedback at every step in the block."""
    assert start%64==0 and end%64==0 and end>start
    losses = {a:np.empty((end-start,128),np.float32) for a in ARMS}
    seconds = {a:[] for a in ARMS}
    for lo in range(start,end,64):
        for a in (ARMS if lo//64%2 else ARMS[::-1]):
            torch.cuda.synchronize()
            begin = time.monotonic()
            for i in range(lo,lo+64):
                losses[a][i-start] = lr.update(models[a],0,rows[i])
            torch.cuda.synchronize()
            seconds[a].append(time.monotonic()-begin)
        if (lo+64)%2048 == 0:
            print('At',lo+64,'elapsed in segment',round(sum(map(sum,seconds.values())),2),flush=True)
    return losses,seconds


def snapshot(out,end,models,tests,provenance,base,log=None):
    staging = out/(f'{end:05}'+'.writing')
    staging.mkdir()
    info = dict(end=end,provenance=provenance,arms={})
    for a in ARMS:
        stamps = eb.fingerprints(models[a])
        d = info['arms'][a] = dict(fingerprints=stamps)
        torch.save(eb.fork.model_state(*models[a]),staging/(a+'.pt'))
        if end in PROBES:
            observed = lr.inspect(models[a][0],tests)[:,:,0]
            if end==64:
                original=np.load(base/'00064/Table-test.npy',mmap_mode='r')
                np.testing.assert_array_equal(observed,original[:,:,provenance['chosen'][a]])
            np.save(staging/(a+'-test.npy'),observed)
            assert stamps == eb.fingerprints(models[a])
        if log:
            loss,seconds = log
            np.save(staging/(a+'.npy'),loss[a])
            d.update(seconds=sum(seconds[a]),stream=float(loss[a][:,32:].mean(dtype=np.float64)/np.log(2)))
        print(a,end,stamps['steps'][0],d.get('stream'),d.get('seconds'),flush=True)
    (staging/'state.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    staging.rename(out/f'{end:05}')


def fit(base,out,order):
    if not __debug__:
        raise RuntimeError('Assertions required')
    te.configure()
    with np.load(base/'data.npz') as z:
        assert {k:te.digest(z[k].tobytes()) for k in z.files} == DATA
        train,test = (torch.tensor(z[k],device='cuda',dtype=torch.long) for k in ('train','test'))
    d=base/order
    assert order in ('SG','GS') and train.shape==(65536,129) and test.shape==(3072,129)
    chosen,models=branch(d/'00064')
    dev=Path(__file__).resolve().parent
    deps={Path(m.__file__).resolve() for m in list(sys.modules.values())
          if getattr(m,'__file__',None) and Path(m.__file__).resolve().parent==dev}
    meta=dict(source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=dev,text=True).strip(),
              code={p.name:te.digest(p.read_bytes()) for p in sorted(deps)},chosen=chosen,
              order=order,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
              cuda=torch.version.cuda,data=DATA,seed=eb.SEED)
    print('F111',order,chosen,meta['source'],flush=True)
    folder=out/order
    folder.mkdir(parents=True,exist_ok=True)
    given=[n for n in ENDS if (folder/f'{n:05}/state.json').is_file()]
    assert given==list(ENDS[:len(given)])
    if not given:
        snapshot(folder,64,models,test,meta,d)
        start=64
    else:
        start=given[-1]
        check=folder/f'{start:05}'
        prev=json.loads((check/'state.json').read_text())
        assert prev['end']==start and {**prev['provenance'],'source':meta['source']}==meta
        for a in ARMS:
            models[a]=eb.returns.restore(load(check/(a+'.pt')),eb.SEED)
            assert eb.fingerprints(models[a])==prev['arms'][a]['fingerprints']
    for end in ENDS:
        if end<=start:
            continue
        before={a:models[a][2][0] for a in ARMS}
        log=advance(models,train,start,end)
        assert all(models[a][2][0]==before[a]+end-start for a in ARMS)
        snapshot(folder,end,models,test,meta,d,log)
        start=end


if __name__=='__main__':
    fit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
