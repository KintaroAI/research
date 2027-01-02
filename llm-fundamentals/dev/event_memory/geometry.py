"""F669. Score same-event paraphrases and their minimal reversals on supplied roots."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .common import LENGTHS, cells, configure, dump, gate, sha
from .roles import data

SEED = 669
TOL = 1e-8
FILES = {
    'study16.npz': '86d356350e660ba33e171b60d7bf42dae97b8345354ce28cc37dd2724c62d169',
    'study32.npz': '21e2267a2fbaf11f0459ee5da8d6086b4419544524472de71b80ed6e0e478208',
    'study64.npz': '7ae9c3cc39759170b8e088fc1ff062d5f302054bf70fe1d247fe04cc99294301',
    'study8.npz': '88bcdd627dc70e5b7317cc0218a239934ed53681a5689ae34ba401d1648bef75',
    'train16.npz': '35182b35998a38afee7313d48ba42ef05d20d83c38dc22a7d3c7a4076ab2055d',
    'train32.npz': 'fbef9dc05cc3cdf8505433ad49f2fdda29750d9e4f688665b592508de5f38f67',
    'train64.npz': '6fd1186aad78811414d70bafd0d4b599f82f7c2dc829b464e98219505d7cba31',
    'train8.npz': '4bede4ac9362fb31608675316c9f9fb3882ed62844f5b5ff5fe647d887e1c6b7',
}


def verify(roots):
    for name,digest in FILES.items():
        assert sha(roots/name) == digest, name


class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(512),nn.Dropout(.1),nn.Linear(512,256),
                                    nn.GELU(),nn.Linear(256,64))

    def forward(self,x):
        return F.normalize(self.layers(x),dim=-1)


def batch(rng, lengths, count=128):
    # draw distinct unordered actor pair + object IDs. Two directions per group.
    ids = rng.choice(320*8,count,replace=False)
    start = 0
    picked = np.empty(count,dtype=np.int64)
    levels = rng.integers(len(lengths),size=count)
    for i,n in enumerate(lengths):
        groups = n//(8*320*8)
        sel = levels==i
        picked[sel] = start+8*(ids[sel]*groups + rng.integers(groups,size=sel.sum()))
        start += n
    idx = picked + 2*rng.integers(4,size=count)
    return (idx[:,None]+np.arange(2)).reshape(-1)


def margins(keys):
    n = len(keys)
    i = np.arange(n)
    # compare only the two directions of one target wording
    same = (i//16)*16 + 4*((i%16)<4) + i%4
    def diff(j):
        result = []
        for s in range(0,n,4096):
            b = slice(s,s+4096)
            v = keys[b].astype('f8')
            p = keys[j[b]].astype('f8')
            q = keys[j[b]^1].astype('f8')
            result.append(np.sum(v*(p-q),axis=1))
        return np.concatenate(result)
    return diff(i^2),diff(same),diff(same^2)


def normalized(x):
    z = x.reshape(len(x),-1).astype('f4')
    z /= np.linalg.norm(z,axis=1,keepdims=True).clip(1e-12)
    return z


def check(roots,out,spec):
    out.mkdir(exist_ok=False,parents=True)
    verify(roots)
    obs = []
    for k,row in data(roots,'study').items():
        obs.append(('sha',str(k),2,1))
        y = row['y']
        assert np.array_equal(y,y[np.arange(len(y))^2])
        assert np.array_equal(y[:,::-1],y[np.arange(len(y))^1])
        for label,ids in [('role',y[:,0]),('mention',np.where(row['template']%2,y[:,2],y[:,0]))]:
            margin = margins(np.eye(32)[ids])[0]
            obs.append(('perfect',f'{k}_{label}',len(margin)//4,(margin>TOL).reshape(-1,4).all(1).mean()))
        const = margins(np.ones((len(y),1)))[0]
        assert (const==0).all()
    obs.append(('tie','constant',len(const),(const==0).mean()))
    train = data(roots,'train')
    lengths = [len(row['y']) for row in train.values()]
    labels = np.concatenate([row['y'] for row in train.values()])
    idx = batch(np.random.default_rng(SEED), lengths)
    assert np.array_equal(labels[idx],labels[idx^2])
    obs.append(('unique','batch',128,len(np.unique(labels[idx],axis=0))/256))
    dump(out/'setup.json',dict(config=configure(SEED),files=FILES))
    gate(out,spec,obs)


@torch.no_grad()
def project(net,x):
    net.eval()
    out = torch.cat([net(v) for v in x.split(4096)]).cpu().numpy()
    net.train()
    return normalized(out)


def train(trainset, study, method, out):
    configure(SEED)
    lengths = [len(row['y']) for row in trainset.values()]
    x = torch.as_tensor(np.concatenate([row['root'] for row in trainset.values()]),
                        device='cuda',dtype=torch.float32).flatten(1)
    tests = {k:torch.tensor(v['root'],device='cuda').float().flatten(1) for k,v in study.items()}
    net = Project().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
    rng = np.random.default_rng(SEED)
    target = torch.arange(256,device='cuda')
    traces = {}
    for step in range(1,8001):
        idx = torch.as_tensor(batch(rng,lengths),device='cuda')
        left = net(x[idx])
        right = net(x[idx if method=='copy' else idx^2])
        sim = left @ right.T / .07
        loss = (F.cross_entropy(sim,target)+F.cross_entropy(sim.T,target))/2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (500,2000,8000):
            pred = {k:project(net,v) for k,v in tests.items()}
            exact = {k:float((margins(p)[0]>TOL).reshape(-1,4).all(1).mean()) for k,p in pred.items()}
            traces[step] = dict(last_loss=float(loss.detach()),quartets=exact)
            print(method,step,traces[step])
    torch.save(net.state_dict(),out/f'{method}.pt')
    dump(out/f'{method}.json',traces)
    return pred


def spread(keys):
    # Different unordered actor pairs. Each panel has the same rows per pair.
    assert len(keys)%96==0
    shift = len(keys)//96
    other = (keys*np.roll(keys,shift,axis=0)).sum(1)
    z = keys.astype('f8')
    z -= z.mean(0)
    val = np.linalg.eigvalsh(z.T@z).clip(0)
    p = val/val.sum()
    return dict(dimension=keys.shape[1],other=float(other.mean()),
                rank=float(np.exp(-p@np.log(p.clip(1e-30)))),variance=float(val.sum()/len(z)))


def scores(row,k,keys):
    diff,same,opp = margins(keys)
    table = {}
    for s,t in cells(k,row['family'],row['pos']):
        table[s] = dict(count=int(t.sum()),correct=int((diff[t]>TOL).sum()),
                        quartets=int((diff[t]>TOL).reshape(-1,4).all(1).sum()),
                        same=int((same[t]>TOL).sum()),opposite=int((opp[t]>TOL).sum()),
                        ties=int((np.abs(diff[t])<=TOL).sum()),margin=float(diff[t].mean()))
    return table,(diff>TOL).reshape(-1,4).all(1)


def evaluate(study,keys,out):
    result,diagnostics = {},{}
    for k,row in study.items():
        table = result[k] = {}
        metrics = diagnostics[k] = {}
        solved = {}
        for arm,z in keys[k].items():
            table[arm],solved[arm] = scores(row,k,z)
            metrics[arm] = spread(z)
            print(k,arm,table[arm]['all'])
        p,c = solved['pair'],solved['copy']
        changes = (p.astype(int)-c).reshape(96,-1).mean(1)
        samples = np.random.default_rng(SEED).choice(changes,(2000,96)).mean(1)
        metrics.update(gained=int((p&~c).sum()),lost=int((c&~p).sum()),
                       interval=np.quantile(samples,[.025,.975]).tolist())
    tests = {f'gain_{k}':d['interval'][0]>0 for k,d in diagnostics.items()}
    for k,where in ((8,'seen'),(64,'new')):
        for f in range(4):
            v = result[k]['pair'][f'f{f}_{where}']
            threshold = (.90 if f<2 else .75) if k==8 else .70
            tests[f'{k}_{f}'] = v['quartets']*4/v['count']>=threshold
    dump(out/'results.json',result)
    dump(out/'geometry.json',diagnostics)
    dump(out/'decision.json',dict(passed=all(tests.values()),checks=tests))


def run(cmd,roots,out,spec):
    if cmd=='check':
        return check(roots,out,spec)
    assert sha(spec)==json.loads((out/'qualification.json').read_text())['spec_sha256']
    verify(roots)
    study = data(roots,'study')
    if cmd=='fit':
        trainset = data(roots,'train')
        z = {k:{'raw':normalized(row['root'])} for k,row in study.items()}
        for arm in ['copy','pair']:
            pred = train(trainset,study,arm,out)
            for k,v in pred.items():
                z[k][arm]=v
        for k,keys in z.items():
            np.savez(out/f'keys{k}.npz',**keys)
        return evaluate(study,z,out)
    assert cmd=='audit'
    from .geo_audit import audit
    configure(SEED)
    for arm in ['copy','pair']:
        net = Project().cuda()
        net.load_state_dict(torch.load(out/f'{arm}.pt',map_location='cpu',weights_only=True))
        for k,row in study.items():
            v = project(net,torch.tensor(row['root'],device='cuda').float().flatten(1))
            assert np.array_equal(v,np.load(out/f'keys{k}.npz')[arm])
    audit(roots,out)


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))
