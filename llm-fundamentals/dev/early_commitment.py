"""F114. Archive CPU double-precision forecasts with the exact ten F112 model states."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from commitment_text import F112,check
from flexible_routing import allowed,table_cost,te

SAMPLE = 'c45669776e28f006e9bf2c38bc8a12fa766c86c14e27c36f0c3539dc10a12cf4'


def states(base,single,order,prev):
    for path,step,arm in [(base,0,'Table'),(base,65536,'Table'),
                          (single,65536,'Most'),(single,65536,'Least')]:
        source = path/order/f'{step:05}'
        info = json.loads((source/'state.json').read_text())
        env = info['provenance']
        assert info['end']==step and env['order']==order and env['seed']==2701
        assert env['data']==prev['data']
        if arm!='Table':
            assert env['chosen']==prev['chosen']
        for filename,digest in env['code'].items():
            assert te.digest(Path(__file__).with_name(filename).read_bytes())==digest
        data = torch.load(source/(arm+'.pt'),map_location='cpu',weights_only=True)
        hashes = info['arms'][arm]['fingerprints']['models']
        for obj,stamp in zip(data,hashes,strict=True):
            net = te.Model(200,0,2701).eval().requires_grad_(False)
            net.load_state_dict(obj['model'])
            assert te.model_hash(net)==stamp
            yield net.double()


@torch.inference_mode()
def forecasts(net,rows):
    values = []
    for batch in rows.split(32):
        logits,_ = net(batch[:,:-1])
        assert logits.dtype==torch.float64 and logits.device.type=='cpu'
        values.append(te.losses(logits,batch[:,1:]).view(len(batch),128))
    return torch.cat(values).numpy()


def run(fixed,base,single,prior,out,order):
    te.configure()
    assert order in ('SG','GS')
    check(prior,F112,[order+'.json',order+'.npz','fresh.npy'])
    prev = json.loads((prior/(order+'.json')).read_text())
    rows = np.load(out/'fresh.npy')
    assert rows.shape==(5120,129) and rows.dtype==np.uint8 and te.digest(rows.tobytes())==SAMPLE
    path = fixed/(order+'.npz')
    assert te.digest(path.read_bytes())==prev['table']
    with np.load(path) as archive:
        scores = table_cost((archive['bi'],archive['tri']),rows[:,:33])
        cutoff = archive['cutoffs'][0,0]
        assert cutoff==prev['cutoff']
    mask = allowed(scores,cutoff)
    # Re-evaluate two F112 rows per confirmation group to check the CPU/GPU bridge.
    ids = np.r_[np.arange(0,5120,1024),np.arange(1023,5120,1024)]
    bridge = np.load(prior/'fresh.npy')[ids]
    inputs = torch.tensor(np.vstack((rows,bridge)),dtype=torch.long)
    with np.load(prior/(order+'.npz')) as f:
        targets = f['nats'][3072+ids]
    hashes,all_loss,errors = [],[],[]
    for idx,net in enumerate(states(base,single,order,prev)):
        before = te.model_hash(net)
        assert te.model_hash(net.float())==prev['weights'][idx]
        raw = forecasts(net.double(),inputs)
        assert te.model_hash(net)==before and np.isfinite(raw).all() and raw.min()>=0
        old = raw[len(rows):]
        np.testing.assert_allclose(old,targets[:,:,idx],rtol=2e-5,atol=5e-5)
        errors.append(float(np.abs(old-targets[:,:,idx]).max()))
        hashes.append(te.model_hash(net.float()))
        all_loss.append(raw[:len(rows)])
        print(order,'checked frozen slot',idx)
    loss = np.stack(all_loss,axis=-1)
    assert hashes==prev['weights'] and loss.shape==(5120,128,10)
    meta = dict(order=order,hashes=hashes,data=SAMPLE,source=F112,
                table=prev['table'],limit=cutoff,device='cpu',precision='float64',torch=str(torch.__version__),
                errors=errors,mask=te.digest(mask.tobytes()),raw=te.digest(loss.tobytes()))
    np.savez(out/(order+'.npz'),nats=loss,eligible=mask)
    (out/(order+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print('F114 frozen',order,meta['raw'],'largest F112 cross-check error',max(errors))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(*map(Path,sys.argv[1:6]),sys.argv[6])
