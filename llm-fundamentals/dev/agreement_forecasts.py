"""F116. Apply the ten frozen F112 states on CPU to a new sample."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from early_commitment import F112,allowed,check,forecasts,states,table_cost,te

SAMPLE = 'ccdd968fcdffa23abf474b2d19bff3bc82b0894565d65010cd2c8e126d350ccb'


def inputs(fixed,prior,out,order):
    assert order in ('SG','GS')
    check(prior,F112,[order+'.json'])
    prev = json.loads((prior/(order+'.json')).read_bytes())
    rows = np.load(out/'fresh.npy')
    assert rows.shape==(5120,129) and rows.dtype==np.uint8 and te.digest(rows.tobytes())==SAMPLE
    path = fixed/(order+'.npz')
    assert te.digest(path.read_bytes())==prev['table']
    with np.load(path) as z:
        table = (z['bi'],z['tri'])
        cutoff = z['cutoffs'][0,0]
    assert cutoff==prev['cutoff']
    return prev,rows,table


def run(fixed,base,single,prior,out,order):
    te.configure()
    prev,rows,table = inputs(fixed,prior,out,order)
    mask = allowed(table_cost(table,rows[:,:33]),prev['cutoff'])
    tokens = torch.tensor(rows,dtype=torch.long)
    hashes,values = [],[]
    for i,net in enumerate(states(base,single,order,prev)):
        before = te.model_hash(net)
        raw = forecasts(net,tokens)
        assert te.model_hash(net)==before and np.isfinite(raw).all() and raw.min()>=0
        hashes.append(te.model_hash(net.float()))
        values.append(raw)
        print(order,'checked frozen slot',i)
    loss = np.stack(values,axis=-1)
    assert hashes==prev['weights'] and loss.shape==(5120,128,10)
    meta = dict(order=order,hashes=hashes,data=SAMPLE,source=F112,
                table=prev['table'],limit=prev['cutoff'],device='cpu',precision='float64',
                torch=str(torch.__version__),mask=te.digest(mask.tobytes()),raw=te.digest(loss.tobytes()))
    np.savez(out/(order+'.npz'),nats=loss,eligible=mask)
    (out/(order+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print('F116 frozen',order,meta['raw'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(*map(Path,sys.argv[1:6]),sys.argv[6])
