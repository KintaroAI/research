"""F112 frozen inference on new passages. Reuse the exact F109/F111 development forecasts."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from flexible_routing import allowed, ft, hash_models, restore, table_cost, te
from one_learner import DATA, select

TABLE = {'SG':'c9a41916d50846eb5aeb5191a7fb5ecf7b0f324c3d3b4c99f7f4b85f4c38279b',
         'GS':'3d4903fb7d731292b05af13e1b6b79289a93e30d512bfe9c30924152e9418301'}
FRESH = '32b48c2b45845d4fff4e9cb04513221629409d1e346336272ee79b915d076ee7'


def state(path, step, env):
    info = json.loads((path/'state.json').read_text())
    assert info['end'] == step
    source = info['provenance']
    for k,v in env.items():
        assert source[k] == v, k
    for name,stamp in source['code'].items():
        assert te.digest(Path(__file__).with_name(name).read_bytes()) == stamp, name
    return info


def inputs(base, fixed, out, order):
    with np.load(base/'data.npz') as data:
        assert {k:te.digest(data[k].tobytes()) for k in data.files} == DATA
        dev = data['test']
    fresh = np.load(out/'fresh.npy')
    assert te.digest(fresh.tobytes()) == FRESH
    assert fresh.shape == (5120,129) and fresh.dtype == np.uint8
    path = fixed/(order+'.npz')
    assert te.digest(path.read_bytes()) == TABLE[order]
    with np.load(path) as f:
        price = table_cost((f['bi'],f['tri']), np.vstack((dev,fresh))[:,:33])
        limit = f['cutoffs'][0,0]
    with np.load(base/order/'table.npz') as old:
        np.testing.assert_array_equal(price[:3072],old['test'])
    with np.load(base/order/'00064/Table.npz') as first:
        np.testing.assert_array_equal(first['winner'],first['prefix'].sum(2,dtype=np.float64).argmin(1))
        chosen = select(first['winner'])
        counts = np.bincount(first['winner'],minlength=4).tolist()
    return fresh,allowed(price,limit),limit,chosen,counts


def read_forecasts(base, single, env, limit, chosen, counts):
    orders = base/env['order']
    early,late,alone = orders/'00000', orders/'65536', single/env['order']/'65536'
    table_env = dict(env,cutoff=limit)
    assert state(orders/'00064',64,table_env)['arms']['Table']['counts'] == counts
    nets, observed, stamps = [], [], []
    for folder,step,name in ((early,0,'Table'),(late,65536,'Table'),
                             (alone,65536,'Most'),(alone,65536,'Least')):
        info = state(folder, step, table_env if name == 'Table' else dict(env,chosen=chosen))
        restored = restore(folder/(name+'.pt'))
        models = info['arms'][name]['fingerprints']['models']
        assert len(restored) == (4 if name == 'Table' else 1)
        assert hash_models(restored) == models
        assert all(sum(w.numel()*w.element_size() for w in net.parameters()) == 562176*4
                   for net in restored)
        raw = np.load(folder/(name+'-test.npy'))
        assert raw.dtype == np.float32 and raw.shape == ((3072,128,4) if name == 'Table' else (3072,128))
        nets.extend(restored)
        observed.append(raw.reshape(3072,128,len(restored)))
        stamps.extend(models)
    return nets,np.concatenate(observed,axis=-1),stamps


def main(fixed,base,single,out,order):
    te.configure()
    env = dict(order=order,seed=2701,torch=str(torch.__version__),cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(),data=DATA)
    fresh,mask,limit,chosen,counts = inputs(base,fixed,out,order)
    nets,dev,stamps = read_forecasts(base,single,env,limit,chosen,counts)
    with torch.inference_mode():
        new = ft.inspect(nets,torch.tensor(fresh,dtype=torch.long,device='cuda'))
    assert hash_models(nets) == stamps
    losses = np.concatenate((dev,new))
    assert losses.shape == (8192,128,10) and np.isfinite(losses).all() and losses.min() >= 0
    info = dict(env,chosen=chosen,counts=counts,cutoff=limit,weights=stamps,table=TABLE[order],
                fresh=FRESH,raw=te.digest(losses.tobytes()),mask=te.digest(mask.tobytes()))
    np.savez(out/(order+'.npz'),nats=losses,eligible=mask)
    (out/(order+'.json')).write_text(json.dumps(info,indent=2)+'\n')
    print(order,env['gpu'],counts,chosen,info['raw'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(*map(Path,sys.argv[1:5]),sys.argv[5])
