"""F00022. Byte prediction with a competitive hidden layer, keeping active width fixed."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch import nn
from torch.nn import functional as F


D, T, BATCH, ACTIVE, EVAL, SEED = 128, 128, 16, 200, 65536, 2701
BASE = Path(__file__).resolve().parent
SHAKESPEARE = BASE.parent / '00001-karpathy-gpt-local' / 'input.txt'
STORIES = BASE / 'data' / 'tinystories' / 'TinyStories_all_data'
FILES = {
    'A': '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed',
    'data00': 'f70e719a1dc8c4a0108cf88007abaff4665716d5191759a6c93200ba71b10074',
    'data02': '921d4c2efcb313dccc34d6795833672d37cf35505dddc8c332e98d24b8eff2b0',
}
CHECKS = {'A': [64, 256, 768, 1536], 'B': [1, 8, 32, 128, 512, 2048]}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def model_hash(net):
    h = hashlib.sha256()
    for key, tensor in net.state_dict().items():
        h.update(key.encode())
        h.update(tensor.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def story_bytes(name):
    raw = (STORIES / (name + '.json')).read_bytes()
    if digest(raw) != FILES[name]:
        raise ValueError('Unexpected TinyStories shard ' + name)
    return b'\n\n'.join(s.encode() for item in json.loads(raw) if (s := item['story'].strip()))


def read_data(device):
    words = SHAKESPEARE.read_bytes()
    if digest(words) != FILES['A']:
        raise ValueError('Tiny Shakespeare checksum mismatch')
    split = int(len(words) * .9)
    train = {'A': words[:split], 'B': story_bytes('data02')}
    probe = {'A': words[split:split+EVAL+1], 'B': story_bytes('data00')[:EVAL+1]}
    # Probe slices are position-disjoint. Exact duplicate blocks are checked separately.
    meta = {}
    def tensor(raw):
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device)
    for key in train:
        assert len(probe[key]) == EVAL+1
        meta[key] = dict(train=digest(train[key]), probe=digest(probe[key]),
                         train_bytes=len(train[key]), probe_targets=EVAL)
    return {k:tensor(v) for k,v in train.items()}, {k:tensor(v).unfold(0,T+1,T).long()
           for k,v in probe.items()}, meta


def starts(num_bytes, steps, seed):
    """Permute target blocks, recycling only after the last complete block."""
    rng = torch.Generator().manual_seed(seed)
    n = (num_bytes - 1)//T
    assert n > 0
    order = torch.cat([torch.randperm(n, generator=rng)
                       for _ in range(math.ceil(steps*BATCH/n))])[:steps*BATCH]
    return order.view(steps, BATCH)*T


def streams(train, seed=SEED, checks=CHECKS):
    return {k:starts(len(train[k]), checks[k][-1], seed+i).to(train[k].device)
            for i,k in enumerate(['A','B'])}


class Competitive(nn.Module):
    def __init__(self, bank, group):
        super().__init__()
        if group:
            assert bank >= ACTIVE and bank % group == 0 and ACTIVE % group == 0
        else:
            assert bank == ACTIVE
        self.bank, self.group = bank, group
        self.up = nn.Linear(D, bank, bias=False)
        self.down = nn.Linear(bank, D, bias=False)
        nn.init.normal_(self.up.weight, std=.02)
        nn.init.normal_(self.down.weight, std=.02 / math.sqrt(6))

    def activate(self, x, route=None):
        a = F.gelu(self.up(x))
        if self.group:
            grouped = a.unflatten(-1, (-1, self.group))
            if route is None:
                # Routing is discrete. The winners still receive the normal task gradient.
                score = grouped.detach().square().mean(-1)
                route = score.topk(ACTIVE // self.group, sorted=False).indices
            keep = a.new_zeros(grouped.shape[:-1]).scatter_(-1, route, 1)
            a = (grouped * keep.unsqueeze(-1)).flatten(-2)
        a = a * torch.rsqrt(a.square().sum(-1, keepdim=True)/ACTIVE + 1e-8)
        return a, route

    def forward(self, x, route=None):
        a, route = self.activate(x, route)
        return self.down(a), route


class Block(nn.Module):
    def __init__(self, mid=None):
        super().__init__()
        self.ln, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.out = nn.Linear(D, 3*D, bias=False), nn.Linear(D,D,bias=False)
        self.ff = mid or nn.Sequential(nn.Linear(D,4*D), nn.GELU(), nn.Linear(4*D,D))
        for layer in (self.qkv, self.out, *([] if mid else [self.ff[0],self.ff[-1]])):
            nn.init.normal_(layer.weight, std=.02 / (math.sqrt(6) if layer in
                            (self.out, None if mid else self.ff[-1]) else 1))
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self,x,route=None):
        b,t,d = x.shape
        q,k,v = self.qkv(self.ln(x)).view(b,t,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.out(y.transpose(1,2).reshape(b,t,d))
        if isinstance(self.ff, Competitive):
            y, route = self.ff(self.ln2(x),route)
        else:
            y = self.ff(self.ln2(x))
        return x+y, route


class Model(nn.Module):
    def __init__(self, bank, group, seed=SEED):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(256,D)
        nn.init.normal_(self.embed.weight, std=.02)
        self.pos = nn.Parameter(.02*torch.randn(T,D))
        # Create shared layers with the same seed before varying the bank size.
        self.first, self.last = Block(), Block()
        self.norm = nn.LayerNorm(D)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+100)
            ff = Competitive(bank,group)
        self.mid = Block(ff)

    def forward(self,ids,forced=None):
        x = self.embed(ids) + self.pos[:ids.size(1)]
        x,_ = self.first(x)
        x, route = self.mid(x,forced)
        x,_ = self.last(x)
        return F.linear(self.norm(x),self.embed.weight), route


def losses(logits,tgt):
    return F.cross_entropy(logits.flatten(0,1), tgt.reshape(-1), reduction='none')


def traffic(counts):
    p = counts.double()/counts.sum()
    top = p.topk(math.ceil(len(p)/100)).values
    entropy = -p[p>0].mul(p[p>0].log()).sum()
    return dict(seen=(counts>0).double().mean().item(),effective=entropy.exp().item()/len(p),
                top_share=top.sum().item())


@torch.no_grad()
def evaluate(net, batch, forced=None, capture=False):
    net.eval()
    routes, bits, hits = [], [], []
    ff = net.mid.ff
    counts = None
    if ff.group:
        counts = torch.zeros(ff.bank//ff.group, dtype=torch.long, device=batch.device)
    for i, data in enumerate(batch.split(BATCH)):
        override = None if forced is None else forced[i*BATCH:(i+1)*BATCH]
        logits, rt = net(data[:,:-1], override)
        y = data[:,1:]
        bits.append(losses(logits,y).view(y.shape).mean(1)/math.log(2))
        hits.append((logits.argmax(-1)==y).sum())
        if rt is not None:
            if capture:
                routes.append(rt)
            # Integer scatter avoids the synchronization of CUDA bincount on every batch.
            ids = rt.reshape(-1)
            counts.scatter_add_(0,ids,torch.ones_like(ids))
    per_block = torch.cat(bits)
    report = dict(bpb=per_block.double().mean().item(), acc=sum(hits).item()/per_block.numel()/T,
                  traffic=None if counts is None else traffic(counts))
    return report,counts,(torch.cat(routes) if routes else None),per_block


@torch.no_grad()
def compare_routes(net, probe, old):
    current,_,routes,_ = evaluate(net,probe,capture=True)
    fixed = evaluate(net,probe,forced=old)[0]
    bank = net.mid.ff.bank//net.mid.ff.group
    # Count intersections per byte without depending on topk order.
    same = 0
    for x,y in zip(old.split(4),routes.split(4)):
        selected = x.new_zeros((*x.shape[:2],bank),dtype=torch.bool).scatter_(-1,x,True)
        same += selected.gather(-1,y).sum().item()
    return dict(now_bpb=current['bpb'], old_routes_bpb=fixed['bpb'], keep=same/old.numel())


def checkpoint(out, name, stage, net, opt, step):
    torch.save({'model':net.state_dict(), 'optimizer':opt.state_dict(),
                'step':step, 'stage':stage},out/(name+'-'+stage+'.pt'))


def make_record(net,probe,phase,step,out,arm):
    a,ca,_,blocks_a = evaluate(net,probe['A'])
    b,cb,_,blocks_b = evaluate(net,probe['B'])
    overlap=None
    if ca is not None:
        assert ca.sum().item()==cb.sum().item()==EVAL*ACTIVE//arm['group']
        overlap=torch.minimum(ca,cb).sum().item()/ca.sum().item()
    snap=dict(phase=phase, step=step,A=a,B=b,overlap=overlap)
    if not all(math.isfinite(r['bpb']) for r in [a,b]):
        raise ValueError('Nonfinite probe')
    arm['records'].append(snap)
    torch.save(dict(A=blocks_a.cpu(), B=blocks_b.cpu(), counts_a=None if ca is None else ca.cpu(),
                    counts_b=None if cb is None else cb.cpu()),
               out/f"{arm['name']}-{phase}{step}.pt")
    print(f"{arm['name']:12s} {phase}{step:04d} {a['bpb']:.5f} {b['bpb']:.5f}",flush=True)
    return snap


def optimizer(net,lr=.001):
    return torch.optim.AdamW(net.parameters(),lr=lr,betas=(.9,.99),weight_decay=0,fused=True)


def train_step(net, opt, data, step, lr=.001):
    net.train()
    for g in opt.param_groups:
        g['lr']=lr*min(1.,step/64)
    opt.zero_grad(set_to_none=True)
    logits,_=net(data[:,:-1])
    loss = losses(logits,data[:,1:]).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def fit(name, bank, group, train, probe, order, out, seed):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net=Model(bank,group,seed).cuda()
    arm=dict(name=name,bank=bank,group=group,params=sum(p.numel() for p in net.parameters()),
             status='complete',records=[],forced=None,initial=model_hash(net))
    opt=optimizer(net)
    phases=['B'] if name=='Fresh' else ['A','B']
    global_step=0
    make_record(net,probe,phases[0],0,out,arm)
    old=None
    train_seconds=0.
    start=time.perf_counter()
    offsets=torch.arange(T+1,device='cuda')
    for phase in phases:
        torch.cuda.synchronize()
        prev=time.perf_counter()
        for step,idx in enumerate(order[phase].unbind(),1):
            data=train[phase][idx[:,None]+offsets].long()
            global_step+=1
            loss=train_step(net,opt,data,global_step)
            if step in CHECKS[phase]:
                assert math.isfinite(float(loss))
                torch.cuda.synchronize()
                train_seconds+=time.perf_counter()-prev
                snap=make_record(net,probe,phase,step,out,arm)
                if step=={'A':256,'B':512}[phase] and snap[phase]['bpb']>5.5:
                    arm['status']='failed early '+phase
                    break
                torch.cuda.synchronize()
                prev=time.perf_counter()
        checkpoint(out,name,phase,net,opt,global_step)
        if phase=='A' and arm['status']=='complete':
            if snap['A']['bpb']>3.5:
                arm['status']='failed acquisition'
            elif group:
                old=evaluate(net,probe['A'][:64],capture=True)[2]
                torch.save(old.cpu(),out/(name+'-routes.pt'))
        if arm['status']!='complete':
            break
    if old is not None and arm['status']=='complete':
        arm['forced']=compare_routes(net,probe['A'][:64],old)
    arm.update(seconds=time.perf_counter()-start,train_seconds=train_seconds,
               peak_mb=torch.cuda.max_memory_allocated()/2**20,final=model_hash(net))
    return arm


def configs(suite):
    if suite=='wide':
        return [('Groups100',20000,100),('Groups10',20000,10),('Singles',20000,1)]
    assert suite=='small'
    return [('Dense',200,0),('Groups100',2000,100),('Groups10',2000,10),('Singles',2000,1),
            ('Fresh',200,0)]


def configure():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)


def save_json(out,report):
    tmp=out/'summary.writing'
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(out/'summary.json')


def run(out,suite,seed=SEED):
    configure()
    train,probe,meta=read_data('cuda')
    order=streams(train,seed)
    out.mkdir(exist_ok=True,parents=True)
    label='20,000' if suite=='wide' else '2,000'
    report=dict(title='Shakespeare to TinyStories · '+label+' candidate units',suite=suite,seed=seed,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),data=meta,
                order={k:digest(t.cpu().numpy().tobytes()) for k,t in order.items()},
                source=digest(Path(__file__).read_bytes()),arms=[])
    if (out/'summary.json').exists():
        old=json.loads((out/'summary.json').read_text())
        assert {**old,'arms':[]} == report, 'Choose a clean output folder for a different run'
        report=old
    for i,(name,bank,g) in enumerate(configs(suite)):
        if i<len(report['arms']):
            assert report['arms'][i]['name']==name
            continue
        arm=fit(name,bank,g,train,probe,order,out,seed)
        if g:
            assert all(a['initial']==arm['initial'] for a in report['arms'] if a['bank']==bank)
        report['arms'].append(arm)
        save_json(out,report)
    print('Done',flush=True)


def verify(out,suite):
    configure()
    report=json.loads((out/'summary.json').read_text())
    train,probe,meta=read_data('cuda')
    order=streams(train,report['seed'])
    assert report['suite']==suite and report['data']==meta
    assert report['order']=={k:digest(t.cpu().numpy().tobytes()) for k,t in order.items()}
    assert len(report['arms'])==len(configs(suite))
    for arm,(name,bank,g) in zip(report['arms'],configs(suite)):
        assert (arm['name'],arm['bank'],arm['group'])==(name,bank,g)
        net=Model(bank,g,report['seed']).cuda()
        assert model_hash(net)==arm['initial']
        for phase in ['A','B']:
            points=[s for s in arm['records'] if s['phase']==phase]
            if not points:
                continue
            for snap in points:
                saved=torch.load(out/f"{name}-{phase}{snap['step']}.pt",map_location='cpu',weights_only=True)
                for k in ['A','B']:
                    assert len(saved[k])==EVAL//T
                    assert saved[k].double().mean().item()==snap[k]['bpb']
                    if g:
                        assert traffic(saved['counts_'+k.lower()].cuda())==snap[k]['traffic']
            state=torch.load(out/(name+'-'+phase+'.pt'),map_location='cuda',weights_only=True)
            net.load_state_dict(state['model'])
            assert state['step']==points[-1]['step']+(1536 if phase=='B' and name!='Fresh' else 0)
            for k in probe:
                actual=evaluate(net,probe[k])[0]
                assert actual==points[-1][k], (name,k,actual,points[-1][k])
            if g and arm['forced']:
                routes=torch.load(out/(name+'-routes.pt'),map_location='cuda',weights_only=True)
                if phase=='A':
                    assert torch.equal(evaluate(net,probe['A'][:64],capture=True)[2],routes)
                else:
                    assert compare_routes(net,probe['A'][:64],routes)==arm['forced']
        assert model_hash(net)==arm['final']
        print(name,'verified',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['run','verify','page'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--suite',default='small')
    args=p.parse_args()
    if args.action=='page':
        from tiny_expert_page import write_page
        write_page(args.out,json.loads((args.out/'summary.json').read_text()))
    elif args.action=='run':
        run(args.out,args.suite)
    else:
        verify(args.out,args.suite)


if __name__=='__main__':
    main()
