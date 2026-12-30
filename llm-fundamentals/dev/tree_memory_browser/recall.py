"""Rebuild the earlier story browser from saved predictions. No model or network."""
import math
from pathlib import Path
import sys

import numpy as np

from site_core import HERE, checked, experiment, layout, read, require

F342 = '5ce5a14c4ecbfd0f7cc7738d72fa57f008118ae7cfb150e09152c6b94246610d'
F352 = '0f7df298d8545a9916bfd51e1e5d85ed8079b9503fe811cc3b59ed1883a8cae1'
METHODS = ('Grouped', 'Order', 'Sign', 'Float', 'Trigram')
eq = np.testing.assert_array_equal


def arrays(path, summary, name):
    with np.load(checked(path/(name+'.npz'), summary['raw'][name])) as data:
        return dict(data)


def joins(root, f348, chosen):
    """Independently reconstruct strict wins from all three observed suffix tensors."""
    p, s, h = experiment(root, 342, 'resume', F342)
    source = read(checked(p/'source.json', h['source']))
    starts = np.load(checked(p/'panel.npz', source['panel']))['trials'][512:]-512
    f, result, header = f348
    origin = read(checked(f/'source.json', header['source']))
    full = np.load(checked(f/'panel.npz', origin['panels']['source']))
    outcomes = []
    for name,folder,record,trial in [
            ('F342 · adjacent', p, s, starts),
            ('F348 · adjacent', f/'Adjacent', result['conditions']['Adjacent'], full['trials'][512:]-512),
            ('F348 · 32 missing', f/'Gap32', result['conditions']['Gap32'], full['trials'][512:]-512)]:
        eq(np.sort(trial),np.arange(8192))
        price = arrays(folder, record, 'signals')['price'][np.argsort(trial)]
        require(price.shape == (8192,4,96), 'Unexpected observed scores')
        row = dict(name=name, totals={})
        for n,k in ((1,'One'),(32,'First32'),(96,'Likelihood')):
            cost = price[:,:,:n].sum(-1)
            yes = cost[np.arange(8192), np.arange(8192)%4]
            wrong = cost[np.arange(8192)[:,None], (np.arange(8192)[:,None]+np.arange(1,4))%4].min(1)
            require(not (yes == wrong).any(), 'Unexpected top tie')
            found = int((yes < wrong).sum())
            if k in record['arms']:
                eq(record['arms'][k]['found'], found)
            if 'observed' in record:
                eq(record['observed'][k]['wins'], found)
            row['totals'][n] = dict(found=found)
            if folder != p:
                row['totals'][n]['examples'] = [
                    [float(yes[i]), float(wrong[i])] for i in chosen]
        outcomes.append(row)
    return outcomes


def membership(ranking):
    q = ranking['query'].ravel()
    eq(np.sort(q), np.repeat(np.arange(4096), 2))
    seen = []
    for records,ask in zip(ranking['bank'], ranking['query'], strict=True):
        eq(len(set(records)), len(records))
        seen.extend(np.isin(ask, records))
    seen = np.asarray(seen)
    rows = {}
    for key,mask in [('present',seen),('absent',~seen)]:
        loc = np.flatnonzero(mask)
        rows[key] = loc[np.argsort(q[loc])]
        eq(q[rows[key]],np.arange(4096))
    return rows


def method(path,s,ranking,size,key,controls,position):
    tag = str(size)+'-'+key
    model = s['banks'][str(size)]['methods'][key]
    pron = arrays(path,s,tag+'-choice')
    readout = arrays(path,s,tag+'-read')
    prior, suffix = controls
    ids = ranking['query'].ravel()
    row = np.arange(len(ids))
    records = ranking[key].reshape(-1,4)
    source = ranking['bank'][row[:,None]//ranking['query'].shape[1], records]
    truth = source == ids[:,None]
    price = pron['observed']
    cost = price.sum(-1)
    rank = cost.argmin(1)
    gain = (prior[ids]-price[row,rank,32:]).sum(1)
    accepted = gain > math.log2(size)
    eq(rank,pron['rank'])
    eq(accepted,pron['accepted'])
    np.testing.assert_allclose(gain,pron['gain'],atol=1e-10,rtol=0)
    selected = truth[row,rank]
    counts = {}
    for state,ix in position.items():
        a = model[state]
        found = truth.any(-1)
        correct = accepted & selected
        for field,flag in dict(found=found,before=truth[:,0],after=selected,
                               opened=accepted,correct=correct).items():
            eq(a[field],flag[ix].sum())
        metrics = {}
        for name in ('First','Price','Guard'):
            loss = readout['first' if name=='First' else 'priced'][ix]
            picked = accepted[ix] if name=='Guard' else np.ones(len(ix),dtype=bool)
            hit = truth[ix,0] if name=='First' else selected[ix] & picked
            measured = np.where(picked[:,None], loss, suffix)
            np.testing.assert_allclose(measured.mean(), a[name], atol=1e-11,rtol=0)
            saved = (suffix-measured).mean(1)
            metrics[name] = dict(bits=float(measured.mean()),opened=int(picked.sum()),
                                 correct=int(hit.sum()), help=int((saved > 0).sum()),
                                 hurt=int((saved < 0).sum()),rightHelp=int((hit & (saved > 0)).sum()),
                                 rightHurt=int((hit & (saved < 0)).sum()))
        counts[state] = dict(found=a['found'], before=a['before'], after=a['after'], methods=metrics)
    return dict(counts=counts, cost=cost, source=source, rank=rank, accepted=accepted, gain=gain,
                selected=selected, first=readout['first'], priced=readout['priced'])


def sample(m, ix, suffix):
    """Keep the first example by shuffled F348 arrival for each illustrative outcome."""
    categories = []
    for state in ('present','absent'):
        rows = ix[state]
        right = m['selected'][rows]
        opens = m['accepted'][rows]
        saved = (suffix-m['priced'][rows]).mean(1)
        if state == 'present':
            presets = [
                ('Right story helped', right & opens & (saved > 0)),
                ('Right story hurt', right & opens & (saved < 0)),
                ('Wrong story hurt', ~right & opens & (saved < 0)),
                ('Useful record refused', right & ~opens & (saved > 0))]
        else:
            presets = [
                ('False alarm hurt', opens & (saved < 0)),
                ('False alarm helped', opens & (saved > 0)),
                ('Refusal avoided harm', ~opens & (saved < 0))]
        for title,mask in presets:
            require(mask.any(), title)
            categories.append(dict(label=title,state=state,id=int(np.flatnonzero(mask)[0]),
                                   count=int(mask.sum())))
    return categories


def build(root):
    path, result, meta = experiment(root,352,'storybank',F352)
    prior = experiment(root,348,'gap',meta['f348'])
    origin = read(checked(prior[0]/'source.json', prior[2]['source']))
    f257,_,h = experiment(root,257,'corpus',meta['f257'])
    pieces = [bytes.fromhex(t) for t in read(checked(f257/'pieces.json',h['artifacts']['pieces.json']))]
    block = np.load(checked(prior[0]/'panel.npz',origin['panels']['source']))
    raw = block['windows'][block['arrival'][128:].ravel()]
    require(raw.shape == (8192,224),'Story alignment')
    reference = arrays(path,result,'reference')['prior']
    frozen = arrays(path,result,'read-reference')
    suffix = frozen['suffix']
    eq(suffix.shape,(4096,32))
    require(np.isfinite(suffix).all(), 'Missing forecast')
    def text(x):
        return b''.join(pieces[t] for t in x).decode('utf8',errors='replace')
    records, banks, examples = {}, {}, []
    for n in [6144,384]:
        rank = arrays(path,result,str(n)+'-ranking')
        ix = membership(rank)
        study = result['banks'][str(n)]
        np.testing.assert_allclose(study['suffix'],suffix.mean(),atol=1e-11,rtol=0)
        bank = banks[n] = dict(scores=int(study['internal']+study['leaves']), lookup={})
        for k in METHODS:
            m = method(path,result,rank,n,k,(reference,suffix),ix)
            if not examples:
                examples = sample(m,ix,suffix)
            item = dict(counts=m['counts'], trials=[])
            for example in examples:
                row = {}
                for state in ('present','absent'):
                    j = int(ix[state][example['id']])
                    candidates = m['source'][j].tolist()
                    for addr in candidates:
                        records[addr] = text(raw[addr,:64])
                    row[state] = dict(candidates=candidates,cost=m['cost'][j].tolist(),
                                      rank=int(m['rank'][j]),gain=float(m['gain'][j]),
                                      accepted=bool(m['accepted'][j]),first=m['first'][j].tolist(),
                                      priced=m['priced'][j].tolist())
                item['trials'].append(row)
            bank['lookup'][k] = item
    for ex in examples:
        i = ex['id']
        x = raw[i]
        tokens = [text([z]) for z in x[192:]]
        require(''.join(tokens) == text(x[192:]), 'A token cuts through a code point')
        ex.update(earlier=text(x[:64]),gap=text(x[64:96]),query=text(x[96:192]),
                  suffix=suffix[i].tolist(),tokens=tokens)
    joint = joins(root,prior,[x['id'] for x in examples])
    return dict(stories=examples, banks=banks, records=records, joins=joint, suffix=float(suffix.mean()))


if __name__ == '__main__':
    data = build(Path(sys.argv[1]))
    html = layout('When should memory stay closed?', 'F342 · F348 · F352',
                  (HERE/'recall.html').read_text(),data,(HERE/'recall.js').read_text())
    Path(sys.argv[2]).write_text(html,encoding='utf8')
