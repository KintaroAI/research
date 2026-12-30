"""F405. Rank closed halves and open a single selected passage per query."""
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

import bitdepth_wire
import traverse_path as path
import trit_wire

WIDTHS = (2,16,128,1024,16384)
CUTS = (1,16,128)
ARMS = ('Three','Hybrid','Shuffled')
READS = ('Chosen','Damaged','GivenHalf')


def classes(cue):
    """Earliest matching address and number of occurrences per question."""
    _,first,j,n = np.unique(cue,axis=0,return_index=True,return_inverse=True,return_counts=True)
    return first[j.ravel()],n[j.ravel()]


def order(values,index):
    slots = torch.arange(values.shape[1],device=values.device)
    observed = values.gather(1,index[:,None])
    return 1+((values>observed)|((values==observed)&(slots<index[:,None]))).sum(1)


@torch.no_grad()
def rank(query,key,widths):
    """One scan supplies all smaller nested banks. Only the audit ranks use target addresses."""
    assert len(query)==4*len(key) and widths[-1]==len(key)
    assert all(len(key)%k==0 and k%2==0 for k in widths) and len(key)<65536
    device = query.device
    keys = key.double().T
    assert torch.isfinite(keys).all() and torch.isfinite(query).all()
    columns = [torch.arange(w,device=device) for w in widths]
    archive = torch.empty(len(query),len(widths),3,device=device,dtype=torch.int32)
    start = 0
    for chunk in query.double().split(512):
        stop = start+len(chunk)
        scores = chunk@keys
        expected = torch.arange(start,stop,device=device)//4
        for j,w in enumerate(widths):
            base = expected//w*w
            z = scores if w==len(key) else scores.gather(1,base[:,None]+columns[j])
            winner = z.argmax(1)+base
            true_rank = order(z,expected-base)
            bad_rank = order(z,(expected+w//2)%w)
            archive[start:stop,j] = torch.stack([winner,true_rank,bad_rank],-1)
        start = stop
    return archive.cpu().numpy().astype('<u2')


def heads(tree,net,wire,cue,label):
    if label=='Three':
        root = bitdepth_wire.unpack(wire,3,'cuda')
    else:
        root = trit_wire.unpack(wire.reshape(-1,96),'Hybrid','cuda')
    keys = path.fixed_keys(net,root,0).reshape(-1,path.KEY)
    query = path.fixed_keys(net,path.queries(tree,cue),3)
    assert keys.shape==(len(wire)*2,path.KEY) and query.shape==(len(wire)*8,3,path.KEY)
    return keys,query


@torch.no_grad()
def open_path(tree,net,wire,label,half,query):
    """Read from just the chosen packet, using the remaining two query keys."""
    assert label in ('Three','Hybrid') and len(half)==len(query)==8*len(wire)
    assert half.min()>=0 and half.max()<2*len(wire)
    parts = []
    for start in range(0,len(half),4096):
        sl = slice(start,start+4096)
        selected = np.asarray(half[sl],dtype='i8')
        n = len(selected)
        index = torch.as_tensor(selected,device='cuda')
        row = torch.arange(n,device='cuda')
        if label=='Three':
            root = bitdepth_wire.unpack(wire[selected//2],3,'cuda')
            x = path.compose(tree,root,4).reshape(n,2,2,256)[row,index%2]
        else:
            x = trit_wire.unpack(wire.reshape(-1,96)[selected],'Hybrid','cuda')
        logs = []
        for d in (1,2):
            z = path.logits(net,x,d,query[sl,d]).squeeze(1)
            logs.append(z)
            pick = z.argmax(-1)
            index = index*2+pick
            x = path.compose(tree,x,4-d).reshape(n,2,2,256)[row,pick]
        leaves = path.compose(tree,x,1).reshape(n,2,2,256)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            answer = torch.cat([tree.read(y).argmax(-1) for y in leaves[:,1].contiguous().split(256)])
        parts.append((index,answer,torch.stack(logs,1)))
    loc,words,scores = [torch.cat(v).cpu().numpy() for v in zip(*parts,strict=True)]
    assert np.isfinite(scores).all()
    return loc.astype('<u2'),words.astype('<u2'),scores


def lookup(ranks,widths,unique):
    rows = {}
    for j,w in enumerate(widths):
        s = ranks[:,j]
        assert (s[:,1:]<=w).all() and s[:,1:].min()>=1
        row = {}
        for cutoff in CUTS:
            right = s[:,1]<=cutoff
            row[str(cutoff)] = dict(all=int(right.sum()),unique=int(right[unique].sum()),
                                    damaged=int((s[:,2]<=cutoff).sum()))
        rows[str(w)] = row
    return rows


def measure(loc,pred,cue,truth,unique):
    assert len(loc)==len(truth)==len(cue) and loc.min()>=0 and loc.max()<len(cue)
    correct = loc==np.arange(len(cue))
    valid = (cue[loc]==cue).all(-1)
    hits = pred==truth
    exact = hits.all(-1)
    joint = correct&exact
    record = dict(found=int(correct.sum()),quote=int(valid.sum()),exact=int(exact.sum()),
                  joint=int(joint.sum()),ids=int(hits.sum()),found_unique=int(correct[unique].sum()),
                  joint_unique=int(joint[unique].sum()),same_story=int((loc//8==np.arange(len(loc))//8).sum()))
    return record,joint


def compare(hit,available):
    delta = np.column_stack([
        hit['Hybrid16'].astype(int)-hit['HybridBad16'],
        hit['HybridChosen'].astype(int)-hit['HybridDamaged'],
        hit['Hybrid16'].astype(int)-hit['Three16'],
        hit['HybridChosen'].astype(int)-hit['ThreeChosen'],
        hit['Hybrid16'].astype(int)-hit['Shuffled16']])
    by_story = delta.reshape(-1,8,delta.shape[1]).mean(1)
    rng = np.random.default_rng(4051)
    n = len(by_story)
    draws = np.concatenate([by_story[rng.integers(n,size=(100,n))].mean(1) for _ in range(50)])
    bands = np.vstack([by_story.mean(0),np.quantile(draws,[.025,.975],axis=0)]).T
    labels = ('Damage16','DamageJoint','Three16','ThreeJoint','Shuffled16')
    pairs = dict(zip(labels,bands.tolist(),strict=True))
    checks = dict(half=bool(hit['Hybrid16'].mean()>=.25),
                  joint=bool(hit['HybridChosen'].sum()>=.10*available),
                  margin_half=pairs['Damage16'][1]>0,margin_joint=pairs['DamageJoint'][1]>0)
    return dict(paired=pairs,checks=checks,decision='success' if all(checks.values()) else 'negative')
