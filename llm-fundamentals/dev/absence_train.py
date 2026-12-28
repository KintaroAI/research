"""F109. Continue F107's four Table learners through a long one-source absence."""
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import torch

from absence_text import checked, STEPS
import learning_routes as lr
from learning_routes import eb, te, fr

ARMS = ('Free', 'Table')
POINTS = (0,64,256,1024,4096,16384,STEPS)
# Write complete segments only. Smaller initial blocks align with the early tests.
ENDS = tuple(sorted(set(POINTS).union(range(4096,STEPS+1,4096))))
P, BLOCK = 32, 64


def initial(tree,fixed,base,order):
    _,_,selector,_,_ = lr.load(tree,fixed,order)
    state = torch.load(checked(base,order+'/Table.pt'), map_location='cpu', weights_only=True)
    ref = json.loads(checked(base,order+'/summary.json').read_bytes())
    with np.load(checked(base,order+'/Table.npz')) as z:
        prior = z['test'][-1]
    return state, ref['arms']['Table']['checkpoints']['4096'], selector, prior


def tick(models, arm, selector, row, prefix):
    eligible,_ = lr.choose_pair(arm, prefix, selector, False)
    winner, raw = lr.compete(models[0],row[:P+1],eligible)
    loss = lr.update(models,winner,row)
    return winner, raw, loss


def block(train, text, start, end, arms, selector):
    assert 0<=start<end<=len(train) and start%BLOCK==end%BLOCK==0
    logs = {k:dict(winner=[],prefix=[],loss=[],seconds=[]) for k in ARMS}
    for first in range(start,end,BLOCK):
        for arm in (ARMS if first//BLOCK%2==0 else ARMS[::-1]):
            log = logs[arm]
            torch.cuda.synchronize()
            began = time.monotonic()
            for i in range(first, first+BLOCK):
                winner,cost,loss = tick(arms[arm],arm,selector,train[i],text[i,:P+1])
                log['winner'].append(winner)
                log['prefix'].append(cost)
                log['loss'].append(loss)
            torch.cuda.synchronize()
            log['seconds'].append(time.monotonic()-began)
        if (first+BLOCK)%1024==0:
            print('Update',first+BLOCK,'elapsed in segment',
                  round(sum(sum(r['seconds']) for r in logs.values()),1),flush=True)
    return logs


def save(folder, end, arms, test, logs, provenance, reference):
    """Rename after all arms and their complete optimizer states have been stored."""
    staging = folder/(f'{end:05}'+'.writing')
    dest = folder/f'{end:05}'
    staging.mkdir()
    report = dict(end=end, provenance=provenance, arms={})
    for arm,models in arms.items():
        stamp = eb.fingerprints(models)
        entry = report['arms'][arm] = dict(fingerprints=stamp)
        if logs is not None:
            r = logs[arm]
            np.savez(staging/(arm+'.npz'),**r)
            entry.update(counts=np.bincount(r['winner'],minlength=4).tolist(),
                         stream=float(np.array(r['loss'])[:,P:].mean(dtype=np.float64)/np.log(2)),
                         seconds=sum(r['seconds']))
        if end in POINTS:
            losses = lr.inspect(models[0],test)
            assert losses.shape==(3072,128,4) and eb.fingerprints(models)==stamp
            if not end:
                # Original probes were recorded on the 4090. Require close per-excerpt
                # means across devices and the same prefix decisions on these probes.
                old = losses[:len(reference)]
                means = lambda v:v.mean(1,dtype=np.float64)
                np.testing.assert_allclose(means(old),means(reference),rtol=0,atol=.000005)
                choices = lambda x:x[:,:P].sum(1,dtype=np.float64).argmin(1)
                np.testing.assert_array_equal(choices(old),choices(reference))
                entry['max_initial_difference']=float(np.max(np.abs(means(old)-means(reference))))
            np.save(staging/(arm+'-test.npy'),losses)
        torch.save(eb.fork.model_state(*models),staging/(arm+'.pt'))
        print('Saved',arm,end,stamp['steps'],entry.get('stream'),entry.get('seconds'),flush=True)
    (staging/'state.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    staging.rename(dest)


def restore_pair(state,expected):
    arms={arm:eb.returns.restore(state,eb.SEED) for arm in ARMS}
    assert all(eb.fingerprints(v)==expected for v in arms.values())
    assert len({p.data_ptr() for nets,_,_ in arms.values() for net in nets
                for p in net.parameters()})==sum(1 for nets,_,_ in arms.values()
                                                  for net in nets for p in net.parameters())
    return arms


def fit(tree,fixed,base,out,order):
    if not __debug__:
        raise RuntimeError('Run with assertions')
    te.configure()
    assert order in ('SG','GS')
    text_hashes=json.loads((out/'data.json').read_text())['hashes']
    with np.load(out/'data.npz') as z:
        text,probes=z['train'],z['test']
        assert all(te.digest(z[k].tobytes())==text_hashes[k] for k in z.files)
    assert text.shape==(STEPS,129) and probes.shape==(3072,129)
    state,expected,selector,ref=initial(tree,fixed,base,order)
    folder=out/order
    folder.mkdir(exist_ok=True)
    dev=Path(__file__).resolve().parent
    local={Path(m.__file__).resolve() for m in list(sys.modules.values())
           if getattr(m,'__file__',None) and Path(m.__file__).resolve().parent==dev}
    provenance=dict(order=order,seed=eb.SEED,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                    cuda=torch.version.cuda,cutoff=float(selector[1]),data=text_hashes,
                    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=dev,text=True).strip(),
                    code={p.name:te.digest(p.read_bytes()) for p in sorted(local)})
    print('Training',order,provenance['gpu'],provenance['source'],flush=True)
    train=torch.tensor(text,device='cuda',dtype=torch.long)
    test=torch.tensor(probes,device='cuda',dtype=torch.long)
    present=[end for end in ENDS if (folder/f'{end:05}'/'state.json').is_file()]
    assert present==list(ENDS[:len(present)])
    if not present:
        arms=restore_pair(state,expected)
        np.savez(folder/'table.npz',train=fr.table_cost(selector[0],text[:,:P+1]),
                 test=fr.table_cost(selector[0],probes[:,:P+1]))
        save(folder,0,arms,test,None,provenance,ref)
        start=0
    else:
        start=present[-1]
        path=folder/f'{start:05}'
        saved=json.loads((path/'state.json').read_text())
        if {k:v for k,v in provenance.items() if k!='source'}!={k:v for k,v in
                saved['provenance'].items() if k!='source'}:
            raise ValueError('Resume requires identical code, data and device')
        arms={}
        for arm in ARMS:
            state=torch.load(path/(arm+'.pt'),map_location='cpu',weights_only=True)
            arms[arm]=eb.returns.restore(state,eb.SEED)
            assert eb.fingerprints(arms[arm])==saved['arms'][arm]['fingerprints']
        print('Resuming at',start,flush=True)
    for end in ENDS:
        if end<=start:
            continue
        before={k:np.array(v[2]) for k,v in arms.items()}
        logs=block(train,text,start,end,arms,selector)
        for k,v in arms.items():
            np.testing.assert_array_equal(v[2],before[k]+np.bincount(logs[k]['winner'],minlength=4))
        save(folder,end,arms,test,logs,provenance,ref)
        start=end


if __name__=='__main__':
    fit(*map(Path,sys.argv[1:5]),sys.argv[5])
