"""F212. Inspect stored candidate scores without running a reader."""
from pathlib import Path
import json
import sys

import numpy as np


def inspect(archive,fixture):
    rows=json.loads((fixture/'setup.json').read_bytes())['rows'][256:512]
    assert len(rows)==256 and all(r['group']==i//128+2 for i,r in enumerate(rows))
    record=json.loads((archive/'verified.json').read_bytes())
    assert (archive/'scores.json').read_bytes()==(archive/'verified.json').read_bytes()
    ends=np.asarray([r['first']+len(r['pair'][0]) for r in rows])
    last=np.asarray([r['target']+len(r['pair'][0])-2 for r in rows])
    common=np.asarray([r['pair'][0][0]==r['pair'][1][0] for r in rows])
    result={}
    for gap,start in [('medium',0),('far',128)]:
        group=(np.arange(len(rows))//128)==start//128
        for label,selector in [('all',group),('same',group&common),('different',group&~common),
                               ('local_source',group&(ends<=256)),('search_source',group&(ends<=384)),
                               ('search_target',group&(last<384)),('late_target',group&(last>=384))]:
            key=gap+'_'+label
            stats=result[key]=dict(n=int(selector.sum()))
            for seed,methods in record['results'].items():
                stats[seed]={}
                for name in ['Dense',*sorted(set(methods)-{'Dense'})]:
                    item=methods[name]
                    v=np.asarray(item['scores'])[selector]
                    good=v.diagonal(axis1=1,axis2=2)
                    alt=v[:,:,::-1].diagonal(axis1=1,axis2=2)
                    hit=(good>alt).all(1)
                    if label=='all':
                        assert int(hit.sum())==item[gap]['both']
                    if name=='Dense':
                        ref=hit.copy()
                    stats[seed][name]=dict(hit=int(hit.sum()),overlap=int((hit&ref).sum()),
                                          bits=float(-good.mean()) if good.size else None,
                                          other_bits=float(-alt.mean()) if alt.size else None)
    return result


if __name__=='__main__':
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
