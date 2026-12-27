"""F104. Replay two matched row schedules, optionally supplying a frozen parent's state."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

import verse_model as v
from verse_model import torch, np, F, nn

MANIFEST = '10d88a851fc55d496ad05d08009e8b5bf1085f6522725d039829aa68f345968f'
PAIRS = tuple(a+suffix for suffix in ('','_self','_parent') for a in ('compete','random'))


def validate(src):
    raw = (src/'SHA256SUMS').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==MANIFEST
    files = {name:h for h,name in (line.split() for line in raw.decode().splitlines())}
    for name in ('data.npz','base48-5000.pt','split-train.npz','pair-train.npz','draws.npz',
                 'solo48-10000.pt','pair-10000.pt','split-7500.pt','pair.mix-real.npz','solo48-real.npz'):
        assert hashlib.sha256((src/name).read_bytes()).hexdigest()==files['./'+name]


def assignments(src):
    parts = []
    for phase in ('split','pair'):
        with np.load(src/f'{phase}-train.npz') as a:
            assert np.array_equal(a['win'],a['cost'].argmin(-1))
            parts.append(a['win'])
    win = np.concatenate(parts)
    assert win.shape==(5000,25) and ((win==0)|(win==1)).all()
    shuffled = np.random.default_rng(2943).permuted(win,axis=1)
    assert np.array_equal(shuffled.sum(1),win.sum(1))
    return dict(compete=win,random=shuffled)


def parent_model(src,device):
    net,_ = v.load(src/'base48-5000.pt',device)[0]
    return net.eval().requires_grad_(False)


@torch.no_grad()
def message(parent,x):
    h = parent.embed(x)+parent.pos.weight[:x.size(1)]
    for i in range(3):
        h = parent.core[i](h)
    return h


def logits(net,x,link=None,info=None):
    if link is None:
        return net(x)
    h = net.core[0](net.embed(x)+net.pos.weight[:x.size(1)])
    if info is None:
        info = F.layer_norm(h.detach(),(net.d,))
    h = net.core[1](h+link(info))
    return net.core[3](net.core[2](h))


def connect(base,mode):
    group = []
    for net,opt in base:
        opt.param_groups[0]['lr'] = .0003
        link = None
        if mode:
            link = nn.Linear(net.d,net.d,bias=False,device=net.pos.weight.device)
            nn.init.zeros_(link.weight)
            opt.add_param_group(dict(params=list(link.parameters()),lr=.0003))
        group.append((net,opt,link))
    return group


def restore(path,device):
    entries = torch.load(path,weights_only=True,map_location='cpu')
    base = []
    for e in entries:
        net = v.Writer(48).to(device)
        net.load_state_dict(e['model'])
        base.append((net,v.optimizer(net)))
    group = connect(base,entries[0]['link'] is not None)
    for (_,opt,link),e in zip(group,entries):
        if link is not None:
            link.load_state_dict(e['link'])
        opt.load_state_dict(e['opt'])
    return group


def tick(group,x,w,info=None):
    picked = []
    for j,(net,opt,link) in enumerate(group):
        z = logits(net,x[:,:-1],link,info)
        loss = F.cross_entropy(z.transpose(1,2),x[:,1:],reduction='none')
        hit = w==j
        if not hit.any():
            continue
        opt.zero_grad(set_to_none=True)
        selected = loss[hit].mean()
        picked.append(selected.detach()*hit.sum())
        selected.backward()
        opt.step()
    return sum(picked)/len(w)


def train(src,out,name,phase):
    device = 1 if phase==1 else 0
    torch.cuda.set_device(device)
    torch.manual_seed(2701)
    schedule,_,mode = name.partition('_')
    parent = parent_model(src,'cuda') if mode=='parent' else None
    frozen = {k:x.clone() for k,x in parent.state_dict().items()} if parent else None
    start = 5000 if phase==1 else 7500
    end = start+2500
    if phase==1:
        root = v.load(src/'base48-5000.pt','cuda')
        group = connect(v.fork(root,2932),mode)
    else:
        group = restore(out/f'{name}-7500.pt','cuda')
    with np.load(out/'schedule.npz') as f:
        w = torch.tensor(f[schedule][start-5000:end-5000],device='cuda')
    rows = v.get_data(src,'cuda')['train'][start:end]
    start_time = time.monotonic()
    loss = []
    for i,(row,choice) in enumerate(zip(rows,w),1):
        info = message(parent,row[:,:-1]) if parent else None
        loss.append(tick(group,row,choice,info))
        if i%500==0:
            value = torch.stack(loss[-500:]).mean().item()
            assert np.isfinite(value)
            print(name,start+i,'training nats',round(value,5),flush=True)
    if parent:
        assert all(torch.equal(frozen[k],p) for k,p in parent.state_dict().items())
    entries = [dict(model=net.state_dict(),opt=opt.state_dict(),link=link.state_dict() if link else None)
               for net,opt,link in group]
    torch.save(entries,out/f'{name}-{end}.pt')
    logs = dict(name=name,phase=phase,device=torch.cuda.get_device_name(),
                counts=w.flatten().bincount().tolist(),seconds=time.monotonic()-start_time,
                updates=[int((w==i).any(1).sum()) for i in (0,1)],parent_frozen=bool(parent))
    v.dump(out/f'{name}-{end}.json',logs)
    np.save(out/f'{name}-{end}-nats.npy',torch.stack(loss).cpu().numpy())
    print('finished',logs,flush=True)


def train_all(src,out):
    validate(src)
    out.mkdir(exist_ok=True,parents=True)
    np.savez(out/'schedule.npz',**assignments(src))
    # F103 used a 4090 for 16-24M and a 3090 for 24-32M. Pipeline two devices.
    for i in range(len(PAIRS)+1):
        jobs = []
        for phase in (1,2):
            k = i-phase+1
            if 0<=k<len(PAIRS):
                cmd = [sys.executable,'-Bu',__file__,str(src),str(out),'worker',PAIRS[k],str(phase)]
                jobs.append(subprocess.Popen(cmd))
        if any([p.wait() for p in jobs]):
            raise SystemExit('training failed')


if __name__=='__main__':
    src,out = map(Path,sys.argv[1:3])
    action = sys.argv[3]
    if action=='train':
        train_all(src,out)
    elif action=='worker':
        train(src,out,sys.argv[4],int(sys.argv[5]))
    elif action=='score':
        from duet_score import run
        validate(src)
        run(src,out)
    else:
        raise ValueError(action)
