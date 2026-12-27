"""F104. Separate development calibration, rolling prediction and actual writing."""
import json
import math
from pathlib import Path

import duet as d
from duet import v,torch,np


def forecast(group, x, parent=None, intervention=None):
    info = d.message(parent,x) if parent is not None and intervention!='muted' else None
    if intervention=='wrong':
        info = info.roll(1,0)
    return torch.stack([d.logits(net,x,link if intervention!='muted' else None,info)
                        for net,_,link in group],-2)


def surprise(logits,y,temp=1.):
    p = torch.softmax(logits/temp,-1).mean(-2)
    return -torch.log2(p.gather(-1,y.unsqueeze(-1)).squeeze(-1).double())


def calibrate(logits,y):
    # No test targets in the temperature choice.
    grid = np.arange(140,261)/200
    value = torch.stack([surprise(logits,y,float(t)).mean() for t in grid])
    return float(grid[value.argmin().item()])


def measure(group,parent,data,info,out,name,end):
    archive = {}
    for key in ('dev','test'):
        rows = data[key]
        z = torch.cat([forecast(group,b[:,:-1],parent)[:,32:] for b in rows.split(128)])
        y = rows[:,33:]
        if key=='dev':
            info['temperature'] = calibrate(z,y)
        info[key] = surprise(z,y).mean().item()
        info[key+'_calibrated'] = surprise(z,y,info['temperature']).mean().item()
        archive[key+'_logits'] = z.cpu().numpy()
        archive[key+'_ids'] = y.cpu().numpy()
    if end==10000:
        states = data['writing'].unfold(1,128,1)[:,:128]
        y = data['writing'][:,128:]
        archive['rolling_ids'] = y.cpu().numpy()
        for key in ('rolling','muted','wrong'):
            if key!='rolling' and not parent:
                continue
            z = torch.stack([forecast(group,x,parent,key)[:,-1] for x in states.unbind(1)],1)
            archive[key+'_logits'] = z.cpu().numpy()
    np.savez(out/f'{name}-{end}-scores.npz',**archive)
    if end==10000:
        return score_rows(archive,info)


def score_rows(archive,info):
    y = torch.from_numpy(archive['rolling_ids'])
    z = torch.from_numpy(archive['rolling_logits'])
    raw = surprise(z,y)
    curves = dict(raw=raw,calibrated=surprise(z,y,info['temperature']))
    if z.size(-2)==2:
        curves.update(left=surprise(z[:,:,:1],y),right=surprise(z[:,:,1:],y))
        a,b = curves['left'],curves['right']
        info.update(diversity=((a+b)*.5-raw).mean().item(),
                    best_individual_gain=min(a.mean(),b.mean()).item()-raw.mean().item(),
                    left_better=(a<b).double().mean().item())
    for k in ('wrong','muted'):
        if k+'_logits' in archive:
            curves[k] = surprise(torch.from_numpy(archive[k+'_logits']),y)
    for k in ('left','right','muted','wrong'):
        info[k] = None
    info.update({k:val.mean().item() for k,val in curves.items()})
    return {k:val.mean(1).numpy() for k,val in curves.items()}


def sample(group,parent,context,uniform,temp):
    draws = []
    seq = context
    for k in range(uniform.shape[1]):
        z = forecast(group,seq,parent)[:,-1]
        p = torch.softmax(z/temp,-1).mean(-2)
        cdf = p.double().cumsum(-1)
        cdf = cdf/cdf[:,-1:]
        char = (cdf<uniform[:,k:k+1]).sum(1,keepdim=True)
        seq = torch.cat((seq[:,1:],char),1)
        draws.append(p)
    return dict(ids=seq.cpu().numpy(),probs=torch.stack(draws,1).cpu().numpy())


def deltas(rows):
    """Change in mean BPC of first minus second. Negative favors first."""
    r = {n+'.'+k:y for n,dct in rows.items() for k,y in dct.items()}
    rng = np.random.default_rng(2944)
    draws = rng.integers(100,size=(4000,100))
    result = {}
    for i,x in r.items():
        result[i] = {}
        for j,y in r.items():
            if i==j:
                continue
            diff = x-y
            result[i][j] = [diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975]).tolist()]
    return result


def group_for(src,out,name,end):
    if name=='solo':
        group = [(net,opt,None) for net,opt in v.load(src/f'solo48-{end}.pt','cuda')]
    else:
        group = d.restore(out/f'{name}-{end}.pt','cuda')
    for net,_,link in group:
        net.eval().requires_grad_(False)
        if link:
            link.eval().requires_grad_(False)
    return group


@torch.no_grad()
def run(src,out,arms=('solo',*d.PAIRS)):
    torch.cuda.set_device(1)
    data = v.get_data(src,'cuda')
    with np.load(src/'draws.npz') as f, np.load(src/'data.npz') as a:
        uniform = torch.tensor(f['uniform'],device='cuda')
        alpha = a['alphabet']

    def decode(ids):
        return [bytes(alpha[t]).decode('ascii') for t in ids]

    observed = data['writing'].cpu().numpy()
    writing = dict(prompts=decode(observed[:,:128]),real=decode(observed[:,128:]),arms={})
    results = {}
    rows = {}
    for name in arms:
        parent = d.parent_model(src,'cuda') if name.endswith('_parent') else None
        entry = results[name] = {}
        for end in (7500,10000):
            info = {}
            group = group_for(src,out,name,end)
            scores = measure(group,parent,data,info,out,name,end)
            if end==7500:
                entry['early'] = info
            else:
                rows[name] = scores
                entry.update(info)
        for label in (('solo','calibrated') if name=='solo' else (name,)):
            temp = .8*(entry['temperature'] if label=='calibrated' else 1.)
            sampled = sample(group,parent,data['writing'][:,:128],uniform,temp)
            np.savez(out/(label+'-sample.npz'),**sampled)
            writing['arms'][label] = dict(text=decode(sampled['ids']),sample_temperature=temp)
        print(name,json.dumps(entry),flush=True)
    # The calibrated solo alias displays its deployed, temperature-adjusted score.
    results['calibrated'] = dict(results['solo'],raw=results['solo']['calibrated'])
    v.dump(out/'summary.json',dict(arms=results,contrasts=deltas(rows)))
    v.dump(out/'writing.json',writing)
