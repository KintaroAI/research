"""F104 post hoc. Vary the amount of matching history available to the frozen parent."""
from pathlib import Path
import json
import sys

import duet as d
from duet_score import group_for, surprise
from duet import torch,np,v


def splice(x,n):
    assert 0<=n<=x.shape[1]
    join = x.shape[1]-n
    return torch.cat([x.roll(1,0)[:,:join],x[:,join:]],1)


@torch.inference_mode()
def measure(src,out):
    d.validate(src)
    torch.cuda.set_device(1)
    parent = d.parent_model(src,'cuda')
    rows = v.get_data(src,'cuda')['writing']
    summary = json.loads((out/'summary.json').read_text())['arms']
    results = {}
    draw = np.random.default_rng(2948).integers(100,size=(4000,100))
    groups = {k:group_for(src,out,k,10000) for k in ('compete_parent','random_parent')}
    saved = {k:{} for k in groups}
    for n in (0,1,4,8,16,32,64,96,128):
        cost = {k:[] for k in groups}
        for i in range(128):
            x = rows[:,i:i+128]
            h = d.message(parent,splice(x,n))
            for name,group in groups.items():
                z = torch.stack([d.logits(net,x,link,h)[:,-1] for net,_,link in group],1)
                cost[name].append(surprise(z,rows[:,128+i]))
        for name in groups:
            saved[name][str(n)] = torch.stack(cost[name],1).cpu().numpy()
    for name,raw in saved.items():
        np.savez(out/f'{name}-history.npz',**raw)
        for n,ref in [('0','wrong'),('128','raw')]:
            np.testing.assert_allclose(raw[n].mean(),summary[name][ref],atol=1e-7)
        results[name] = {}
        for n,bits in raw.items():
            delta = (bits-raw['128']).mean(1)
            results[name][n] = dict(bpc=bits.mean(),extra=delta.mean(),
                             interval=np.quantile(delta[draw].mean(1),[.025,.975]).tolist())
            print(name,n,results[name][n])
    v.dump(out/'history.json',results)


if __name__=='__main__':
    measure(*map(Path,sys.argv[1:3]))
