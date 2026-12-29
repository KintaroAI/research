"""Decode only the completed pairs after a registered stop in a story experiment."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import story_sample as sampling
import story_view as view
from crossed_graph import write,digest


def pairs(out):
    seeds=[]
    for seed in (1461,1462):
        if all((out/f'{arm}-{seed}-final.pt').exists() for arm in ('Dense','Cross')):
            seeds.append(seed)
    assert seeds and seeds[0]==1461
    return seeds


def sample(out):
    torch.set_num_threads(2)
    result=dict(temperature=sampling.TEMP,max_bytes=sampling.N,fits={})
    for seed in pairs(out):
        for arm in ('Dense','Cross'):
            name=f'{arm}-{seed}'
            path=out/f'{name}-final.pt'
            m=sampling.Reader(arm).eval()
            m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            rows=sampling.generate(m.double())
            result['fits'][name]=dict(sha=digest(path),rows=rows)
            print(name,'ended',sum(r['stopped'] for r in rows),'max error',max(r['max_error'] for r in rows))
    write(out/'samples.json',result)


def page(out,title,note):
    template=view.PAGE
    if len(pairs(out))==1:
        template=template.replace('<option>1462</option>','')
    with patch.object(view,'PAGE',template):
        view.page(out,out/'comparison.html',False,title,note)


if __name__=='__main__':
    {'sample':sample,'page':page}[sys.argv[1]](Path(sys.argv[2]),*sys.argv[3:])
