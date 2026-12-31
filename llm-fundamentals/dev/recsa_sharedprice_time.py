"""F546. Live RareKeys search and downstream reader costs for identical queries."""
from time import perf_counter

import numpy as np
import torch

import lexbank_index as index
import lexbank_panel as panel
import recsa_sharedprice_read as readers
import recsa_stream_read as old
from recsa_stream_bench import gpu
from recsa_utility_data import archive
from subword_common import fingerprint

eq = np.testing.assert_array_equal


def sample():
    rng = np.random.default_rng(5461)
    return np.stack([rng.choice(3072,64,replace=False) for b in range(2)])


def banks(path,writer):
    packet = archive(path,'sources')
    letters = writer.letters.cpu().numpy()
    for b in (0,1):
        text = panel.material(packet,b)
        keys = archive(path,f'b{b}-keys','key','v')
        ids = archive(path,f'b{b}-RareKeys','final')['final']
        yield text,index.Posting(text,letters),keys,ids


def live(writer,bank,q):
    text,lookup,keys,_ = bank
    v = old.encode(writer,q)
    pool = lookup.batch(q)['pool']
    ids = index.decide('RareKeys',q,None,None,pool,keys['key'],v)
    return (text[ids],old.cosine(keys['key'][ids],v)),v,ids


def verify_search(a,b,bank,ix,selection,v,ids):
    eq(v,bank[2]['v'][ix])
    eq(ids,bank[3][ix])
    eq(selection[0],a['records'][ix+3072*b])
    eq(selection[1],a['cosine'][ix+3072*b])


def qualify(a,path,writer):
    for b,bank in enumerate(banks(path,writer)):
        ix = sample()[b]
        x = bank[0][:512]
        key = old.combine(old.encode(writer,x[:,64:]),old.encode(writer,x[:,:64]))
        eq(key,bank[2]['key'][:512])
        answer = live(writer,bank,a['query'][ix+3072*b])
        verify_search(a,b,bank,ix,*answer)


def timed(models,bank,name,q,y):
    torch.cuda.synchronize()
    start = perf_counter()
    if name == 'Recent':
        search = (None,None)
        cut = start
    else:
        search,_,_ = live(models[1],bank,q)
        torch.cuda.synchronize()
        cut = perf_counter()
    record = readers.run(models,name,q,y,*search)
    torch.cuda.synchronize()
    end = perf_counter()
    return record['cost'],dict(reader=end-cut,search=cut-start,total=end-start)


def benchmark(a,path,models,traces):
    indices = list(banks(path,models[1]))
    rows = sample()
    log = dict(sample=rows.tolist(),rounds=[],uuid=gpu())
    names = readers.NAMES
    print('Beginning isolated timing.',flush=True)
    for j in range(-1,len(names)):
        order = names if j<0 else names[j:]+names[:j]
        assert gpu() == log['uuid']
        result = {}
        for name in order:
            result[name] = []
            for b,ix in enumerate(rows):
                question = 3072*b+ix
                q,y = a['query'][question],a['target'][question]
                score,row = timed(models,indices[b],name,q,y)
                saved = traces[name]['cost'][question]
                np.testing.assert_allclose(score,saved,rtol=0,atol=2.e-11)
                result[name].append(dict(**row,reference=fingerprint(saved)))
        assert gpu() == log['uuid']
        if j>=0:
            log['rounds'].append(dict(order=list(order),data=result))
        print('Timing round',j,flush=True)
    return log


def summarize(log):
    summary = {k:{} for k in readers.NAMES}
    for stage in ('reader','total','search'):
        values = {k:np.array([sum(x[stage] for x in r['data'][k]) for r in log['rounds']])
                  for k in readers.NAMES}
        for name,measure in values.items():
            assert (measure >= 0).all()
            out = summary[name][stage] = dict(low=float(measure.min()),high=float(measure.max()),
                                               median=float(np.median(measure)))
            if stage != 'search':
                for ref in ('Three','Quick','Pointer'):
                    ratio = measure/values[ref]
                    out['ratio' if ref == 'Three' else 'vs_'+ref] = float(np.median(ratio))
                out['faster'] = int((measure<values['Three']).sum())
    return summary
