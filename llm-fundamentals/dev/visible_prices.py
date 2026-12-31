"""F493. Reprice the final 24 observed IDs on CPU using F258 in float32."""
import numpy as np
import torch
from torch.nn import functional as F

from subword_model import Reader
from visible_sources import SCOPES

BATCH = 32
TAIL = 24


def reader(folder):
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(4931)
    model = Reader()
    model.load_state_dict(torch.load(folder/'terminal.pt', weights_only=True, map_location='cpu'))
    return model.eval().requires_grad_(False)


def logits(model, text):
    return model(text[:,:-1], select=(slice(None),slice(-TAIL,None)))


@torch.no_grad()
def price(model, rows, reverse=False):
    assert rows.ndim == 2 and rows.shape[1] >= 32 and len(rows)%BATCH == 0
    assert (rows >= 0).all() and (rows < 10000).all()
    order = np.arange(len(rows))[::-1] if reverse else np.arange(len(rows))
    values = np.empty((len(rows),TAIL), dtype='f8')
    for ids in order.reshape(-1,BATCH):
        batch = torch.as_tensor(rows[ids].astype('i8'))
        z = logits(model,batch)
        assert z.shape == (BATCH,TAIL,10000)
        correct = z.gather(2,batch[:,-TAIL:,None]).squeeze(-1)
        values[ids] = (z.double().logsumexp(2)-correct.double()).numpy()/np.log(2.)
    assert np.isfinite(values).all() and (values >= 0).all()
    return values


@torch.no_grad()
def causality(model, text):
    x = torch.as_tensor(text[:BATCH].astype('i8'))
    z = logits(model, x)
    y = x[:,-TAIL:]
    expected = F.cross_entropy(z.double().flatten(0,1), y.flatten(), reduction='none').reshape_as(y)
    expected = expected.double().numpy()/np.log(2.)
    np.testing.assert_allclose(price(model,text[:BATCH]),expected,atol=1.e-12,rtol=0)
    mask = torch.arange(TAIL)[None,:] >= torch.arange(BATCH)[:,None]%TAIL
    changed = x.clone()
    changed[:,-TAIL:][mask] = (y[mask]+197)%10000
    after = logits(model,changed)
    past = torch.arange(TAIL)[None,:] <= torch.arange(BATCH)[:,None]%TAIL
    torch.testing.assert_close(z[past],after[past],atol=1e-6,rtol=0)
    assert (z[~past] != after[~past]).any()


def control(model, panels):
    pilot = panels['F476']
    visible = pilot['text'][:,64:96]
    causality(model,visible)
    causality(model,np.column_stack([pilot['correct'],visible]))
    def difference(actual, reference):
        delta = actual-reference[:, -TAIL:]
        mae = float(np.abs(delta).mean())
        med = float(np.median(np.abs(delta.sum(1))))
        assert mae < .10 and med < 1., (mae,med)
        return dict(mean_abs=mae, median_total_abs=med)
    tests, use = [], []
    for name,case in panels.items():
        for j,start in enumerate(range(0,len(case['text']),768)):
            s = slice(start, start+BATCH)
            q = case['text'][s,64:96]
            future = price(model,case['text'][s,64:])
            if name == 'F476':
                true = case['correct'][s]
                good = price(model,np.column_stack([true,q]))
                bad = price(model,np.column_stack([np.roll(true,1,axis=0),q]))
                gain = float((bad-good).mean())
                assert gain > 0.
                use.append(gain)
            for k in SCOPES:
                if k in case:
                    a = case[k]
                    seen = price(model,np.column_stack([a['ids'][s],q]))
                    tests.append(dict(name=name, scope=k, bank=j, seen=difference(seen,a['seen'][s]),
                                      recent=difference(future,a['recent'][s])))
    assert len(tests) == 28 and len(use) == 4
    return dict(numeric=tests, useful=use)


def evidence(model, visible, payloads, reverse):
    assert visible.shape[1] == 32
    result = dict(Alone=price(model,visible,reverse))
    for name, archive in payloads.items():
        assert archive.shape == (len(visible),64)
        full = np.column_stack((archive,visible))
        result[name+'Observed'] = price(model,full,reverse)
        result[name+'Evidence'] = (result['Alone']-result[name+'Observed']).sum(1)
    return result
