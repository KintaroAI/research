"""F443. Restore natural prehistory without changing the stored questions."""
from pathlib import Path

import numpy as np
import tokenizers

import timecheck_panel as original
from audit257 import digest, load
from audit329 import arrays
from width_panel import BLANK

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00431-subword-repfold.json'
GAPS = (0,32,96)
N = 3840
ELIGIBLE = 1396
eq = np.testing.assert_array_equal


def extend(paths):
    p = paths[376]
    old = arrays(p/'panel.npz')['active']
    records = load(p/'rows.json')['active']
    docs = original.read(original.SHARDS[376])
    tok = tokenizers.Tokenizer.from_file(str(paths[257]/'tokenizer.json'))
    pieces = [bytes.fromhex(v) for v in load(paths[257]/'pieces.json')]
    history = np.zeros((len(records),64),dtype='<u2')
    available = np.zeros(len(records),bool)
    for i in range(0,len(records),512):
        batch = records[i:i+512]
        words = tok.encode_batch_fast([docs[r['index']] for r in batch],add_special_tokens=False)
        for j,(r,x) in enumerate(zip(batch,words,strict=True),i):
            start = r['offset']
            ids = np.asarray(x.ids,dtype='<u2')
            eq(ids[start:start+288],old[j])
            if start > 64:
                text = b''.join(pieces[k] for k in ids[start-64:start+288])
                if not BLANK.search(text):
                    history[j] = ids[start-64:start]
                    available[j] = True
    assert available[:256].sum()==86 and available[256:2176].sum()==700
    assert available[2176:].sum()==696 and available[256:].sum()==ELIGIBLE
    return old,history,available


def records(active, history, eligible, gap):
    assert gap in GAPS
    if gap == 96:
        x = active[:,:128].copy()
        x[eligible] = np.column_stack((history[eligible],active[eligible,:64]))
        return x
    return active[:,32-gap:160-gap].copy()


def frame(packet,gap,b):
    active = packet['active']
    use = packet['eligible']
    asks = packet['query'][b]
    if gap==96:
        asks = asks[use[asks]]
    pool = records(active,packet['before'],use,gap)
    x = np.vstack((pool,packet['fill']))[packet['bank'][b]]
    return x, active[asks,160:256], asks


def labels(bank,asks):
    reverse = np.full(26496,-1,dtype='i4')
    reverse[bank] = np.arange(len(bank))
    return reverse[asks]


def known(packet,gap,asks):
    active,before,eligible = (packet[k] for k in ('active','before','eligible'))
    if gap==96:
        assert eligible[asks].all()
    context = np.column_stack((records(active,before,eligible,gap)[asks],active[asks,160:256]))
    assert context.shape == (len(asks),224)
    return context


def prepare(paths):
    (active,fill,plan), docs = original.restore(paths,376)
    src = paths[386]
    assert digest(src/'rows.json') == load(src/'source.json')['rows']
    reference = {r['doc'] for group in load(src/'rows.json').values() for r in group}
    assert len(reference)==27008 and docs.isdisjoint(reference)
    old,before,available = extend(paths)
    eq(active,old[256:])
    packet = dict(active=active,fill=fill,before=before[256:],eligible=available[256:],**plan)
    pilot = dict(active=old[:256],before=before[:256],eligible=available[:256])
    for gap in GAPS:
        ids = np.flatnonzero(packet['eligible']) if gap==96 else np.arange(N)
        presence = []
        for bank in range(2):
            x,q,asks = frame(packet,gap,bank)
            eq(np.sort(asks),ids)
            context = known(packet,gap,asks)
            eq(context[:,128:],q)
            source = labels(packet['bank'][bank],asks)
            take = source>=0
            eq(context[take,:128],x[source[take]])
            assert set(map(bytes,context[~take,64:128])).isdisjoint(map(bytes,x[:,64:]))
            presence.append(take[np.argsort(asks)])
            # Change all hidden and target IDs. The observed view and
            # every true earlier record must be unchanged for these questions.
            altered = active.copy()
            altered[asks,160-gap:160] = 9999
            altered[asks,256:] = 9998
            eq(known(dict(packet,active=altered),gap,asks),context)
        eq(presence[0],~presence[1])
    return packet,pilot
