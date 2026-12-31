"""F550. Live F370 to final forecast, changing only the posting implementation."""
import os
from time import perf_counter,time,sleep

import numpy as np
import torch

from lexbank_index import decide
from recsa_stream_bench import gpu
import recsa_stream_read as old
import recsa_sharedprice_read as reader
from subword_common import fingerprint

NAMES = ['Recent','PythonShared','NativeShared','PythonPointer','NativePointer','NativeThree']
eq = np.testing.assert_array_equal


def candidates(x,q,key,v,pool):
    ids = decide('RareKeys',q,None,None,pool,key,v)
    return ids,x[ids],old.cosine(key[ids],v)


def live(bank,name,models,ix,impl):
    q,y = bank['q'][ix],bank['y'][ix]
    method = name.removeprefix('Native').removeprefix('Python')
    torch.cuda.synchronize()
    start = perf_counter()
    if method == 'Recent':
        cut = start
        cos,records = None,None
    else:
        v = old.encode(models[1],q)
        pool = impl(q)['pool']
        ids,records,cos = candidates(bank['x'],q,bank['key'],v,pool)
        torch.cuda.synchronize()
        cut = perf_counter()
    score = reader.run(models,method,q,y,records,cos)['cost']
    torch.cuda.synchronize()
    stop = perf_counter()
    if method!='Recent':
        eq(v,bank['v'][ix])
        eq(ids,bank['final'][ix])
    ref = bank['ref'][method][ix]
    np.testing.assert_allclose(score,ref,atol=2.e-11,rtol=0.)
    return dict(total=stop-start,reader=stop-cut,search=cut-start,forecast=fingerprint(ref))


def measure(panels,indices,models):
    start_at = float(os.getenv('F550_EARLIEST_TIMER','0'))
    wait = max(0.,start_at-time())
    print('All banks matched. Timing delay in seconds',round(wait,2),flush=True)
    if wait:
        sleep(wait)
    log = dict(uuid=gpu(),rounds=[])
    print('Starting isolated timing.',flush=True)
    for j in range(-1,6):
        order = NAMES if j<0 else NAMES[j:]+NAMES[:j]
        assert gpu() == log['uuid']
        times = {}
        for key,banks in panels.items():
            rows = times[key] = {}
            for name in order:
                cells = rows[name] = []
                for b,a in enumerate(banks):
                    py,cpp = indices[key,b]
                    fn = py.batch if name.startswith('Python') else cpp.query
                    cells.append(live(a,name,models,a['sample'],fn))
        assert gpu() == log['uuid']
        if j>=0:
            log['rounds'].append(dict(order=order,data=times))
        print('Completed timing round',j,flush=True)
    return log


def summarize(log):
    results = {}
    for tag in ('478','542'):
        rows = results[tag] = {name:{} for name in NAMES}
        for stage in ('search','reader','total'):
            values = {k:np.array([sum(x[stage] for x in y['data'][tag][k])
                      for y in log['rounds']]) for k in NAMES}
            for name,v in values.items():
                base = values['PythonPointer' if name.endswith('Pointer') else 'PythonShared']
                rows[name][stage] = dict(low=float(v.min()),median=float(np.median(v)),high=float(v.max()),
                    ratio=float(np.median(v/base)),faster=int((v<base).sum()))
    return results


def verdict(results,builds):
    quality = {}
    for name,rows in results.items():
        n = rows['NativeShared']
        quality[name] = n['search']['ratio']<=.25 and n['total']['ratio']<=.5 and n['total']['faster']>=5
    storage = all(s['native']['storage']<=s['python']['storage'] for t in builds.values()
                  for s in (t['cold'],t['growth'][-1]))
    return dict(timing_pass=quality,space_pass=storage,
                decision='success' if all(quality.values()) and storage else 'negative')
