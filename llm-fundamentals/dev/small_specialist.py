"""F00031. A complete byte Transformer for the price of the private low-rank path."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import tiny_experts as te
import private_path as pp
from continue_private import batches
from repeat_scores import sensitivity


class SmallBlock(nn.Module):
    def __init__(self, d=64, heads=2, inner=160, layers=2):
        super().__init__()
        self.heads = heads
        self.pre = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d,d,bias=False)
        self.post = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d,inner), nn.GELU(), nn.Linear(inner,d))
        for layer in (self.qkv,self.out,self.ff[0],self.ff[2]):
            scale = math.sqrt(2*layers) if layer in (self.out,self.ff[2]) else 1.
            nn.init.normal_(layer.weight, std=.02/scale)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self,x):
        b,t,d = x.shape
        queries = self.qkv(self.pre(x)).view(b,t,3,self.heads,d//self.heads)
        q,k,v = queries.permute(2,0,3,1,4).unbind()
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.out(y.transpose(1,2).reshape(b,t,d))
        return x+self.ff(self.post(x))


class Tiny(nn.Module):
    def __init__(self, seed=te.SEED, d=64, heads=2, inner=160, layers=2):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(256,d)
        nn.init.normal_(self.embed.weight,std=.02)
        self.pos = nn.Parameter(.02*torch.randn(te.T,d))
        self.layers = nn.Sequential(*(SmallBlock(d,heads,inner,layers) for _ in range(layers)))
        self.norm = nn.LayerNorm(d)

    def forward(self, ids):
        x = self.layers(self.embed(ids)+self.pos[:ids.size(1)])
        return F.linear(self.norm(x),self.embed.weight),None


@torch.inference_mode()
def bpb(net, batch):
    net.eval()
    values = []
    for seq in batch.split(te.BATCH):
        logits,_ = net(seq[:,:-1])
        loss = te.losses(logits,seq[:,1:]).view(-1,te.T)
        values.append(loss.mean(1)/math.log(2))
    result = torch.cat(values).double().mean().item()
    assert math.isfinite(result)
    return result


def compare(rows, small):
    control, adapter = rows
    gap = small['records'][-1]['B']['bpb'] - adapter['records'][-1]['B']['bpb']
    ref = dict(parent_n=1022976, arms=[control,small])
    qualified = pp.decision(ref)
    cost = max(x['old'] for x in small['decision']['gaps'].values())
    return dict(beat_rank11=-gap, useful=gap<=-.05 and cost<=.03,
                quality_and_size=bool(qualified), end=gap>.10)


def run(a, lr=.001, base=None):
    te.configure()
    verify = a.action == 'verify'
    parent = pp.load_parent(a.source,'cuda')
    original = pp.original_scores(parent)
    data, probe, hashes = te.read_data('cuda')
    order = batches(len(data['B']))[:8192]
    long = json.loads((a.long/'summary.json').read_text())
    assert long['parent'] == te.model_hash(parent) and long['data'] == hashes
    references = {2048:long['initial'], **{p['step']:p['arms'] for p in long['points']}}
    assert sorted(references) == [2048,4096,8192]
    assert references[2048][0] == json.loads((a.ref/'summary.json').read_text())['arms'][0]
    assert references[2048][1] == json.loads((a.small/'summary.json').read_text())['arms'][-1]
    repeats = json.loads((a.long/'sensitivity.json').read_text())
    masks = {k:np.ones(te.EVAL, dtype=bool) for k in 'AB'}
    for k, ranges in repeats['ranges']['fixed'].items():
        for start,end in ranges:
            masks[k][start:end]=False
    regular = {k:(probe[k],probe[k][:,1:].byte().cpu().numpy().tobytes()) for k in 'AB'}
    visits = {k:v for k,v in original.items() if k.startswith('512-')}
    net = Tiny().cuda()
    opt = te.optimizer(net, lr)
    private = sum(p.numel() for p in net.parameters())
    assert private <= 100320
    report = dict(model='Tiny', private=private, seed=te.SEED, records=[], points=[],
                  parent=long['parent'], initial=te.model_hash(net), data=hashes,
                  order=te.digest(order.numpy().tobytes()), script=te.digest(Path(__file__).read_bytes()),
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    if base is not None:
        prior = json.loads((base/'summary.json').read_text())
        for k in ('model','private','initial','order','seed','parent','data'):
            assert report[k] == prior[k]
        report['peak_lr'] = lr
        report['paired'] = prior['records']
    a.out.mkdir(exist_ok=True, parents=True)
    if not verify and (a.out/'summary.json').exists():
        raise FileExistsError('Use a clean output directory')
    order = order.cuda()
    offsets = torch.arange(te.T+1,device='cuda')
    previous = 0
    for step in [0,1,8,32,128,512,2048,4096,8192]:
        path = a.out/f'Tiny-{step}.pt'
        if verify:
            state = torch.load(path,map_location='cuda',weights_only=True)
            assert state['step'] == step
            net.load_state_dict(state['model'])
        else:
            for i, idx in enumerate(order[previous:step].unbind(),previous+1):
                seq = data['B'][idx[:,None]+offsets].long()
                loss = te.train_step(net,opt,seq,i,lr)
                if i % 256 == 0:
                    assert torch.isfinite(loss)
            torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(),step=step),path)
        previous = step
        snap = {k:dict(bpb=bpb(net,probe[k])) for k in probe}
        snap.update(step=step, model=te.model_hash(net))
        report['records'].append(snap)
        print(step, snap['A']['bpb'],snap['B']['bpb'], flush=True)
        if step == 512 and snap['B']['bpb']>3.0:
            report['stop'] = 'failed to learn'
            break
        if step not in references:
            continue
        arm = dict(name='Tiny', status='complete', private=private, records=[snap],
                   mixed=pp.mixed_scores(net,original))
        decision = compare(references[step],arm)
        clean = sensitivity(net,arm,regular,masks,repeats['ranges']['mixed'],visits)
        refs = repeats['scores'][str(step)]
        clean['full_gap'] = clean['fixed']['B'] - refs['Full']['fixed']['B']
        clean['adapter_gap'] = clean['fixed']['B'] - refs['Rank11']['fixed']['B']
        clean['mixed_gap'] = max(v['B'] - refs['Full']['mixed'][k]['B'] for k,v in clean['mixed'].items())
        clean['old_cost'] = max(v['A'] - v['old'] for v in clean['mixed'].values())
        report['points'].append(dict(step=step, decision=decision, clean=clean, small=arm,
                                     comparisons=[dict(name=r['name'], private=r['private'],
                                                        records=[r['records'][-1]], mixed=r['mixed'])
                                                  for r in references[step]]))
        print(step, decision, flush=True)
        if decision['end']:
            report['stop'] = 'fell behind'
            break
    report.setdefault('stop','limit')
    assert te.model_hash(parent) == report['parent']
    if verify:
        saved = json.loads((a.out/'summary.json').read_text())
        if base is None and saved['script'] == "895d6a2da774f8cbea5b9c2f84c8a2feb37748d27292d072ee13cbcdeaa4d81a":
            # The archived default-rate run predates the optional rate argument.
            report['script'] = saved['script']
        assert report == saved
    else:
        te.save_json(a.out,report)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['run','verify','page'])
    for key in ('source','small','ref','long','out'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    if args.action=='page':
        from specialist_page import render
        render(args.out)
    else:
        run(args)
