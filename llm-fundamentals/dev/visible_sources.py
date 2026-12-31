"""F493. Preserve original identifiers, payloads, winners and issued prices."""
import numpy as np

import lateaccess_data as prior
import pairread_data as bank
from silence_rule import read
from subword_common import HERE, digest, load

EXTRA = {
    476: ('tagtest', '45b65300023bcb5b6e85055cc36f2e58f7f423211e03a694586620f51c7446a0'),
    490: ('lateaccess', '268c4a43bd01d6f3076aeeb90560ca0829ddffe37006b4c89b1e35e2f3b6fe78'),
}
CASES = ('F476','P0G96','P1G96','Pair65536','Pair524288')
PRIMARY = ('P0G96','P1G96','Pair524288')
CUTS = prior.CUTS
SCOPES = prior.SCOPES
eq = np.testing.assert_array_equal


def paths(root):
    folders, text, _, cuts = bank.inputs(root)
    assert cuts == CUTS
    folders.update(prior.archives(root))
    for n,(stem,h) in EXTRA.items():
        d = folders[n] = root/f'exp_{n:05d}'/('001_'+stem)
        assert digest(d/'verified.json') == digest(d/'scores.json') == h
        proof = load(d/'verified.json')
        assert digest(d/'setup.json') == proof['setup']
        assert all(digest(HERE/(k+'.py')) == v for k,v in load(d/'setup.json')['code'].items())
        if n == 476:
            assert digest(d/'records.npz') == proof['raw']
        else:
            for name in CASES:
                assert digest(d/(name+'.npz')) == proof['raw'][name]
    return folders, text


def immediate(d):
    with np.load(d[476]/'records.npz') as z, np.load(d[483]/'records.npz') as f:
        winner = z['MissingRare8Slot']
        eq(winner, f['MissingSlot'])
        eq(z['loc'], f['Location'])
        eq(winner//1024,(np.arange(3072)//768)^1)
        slots = z['MissingRare8List']
        eq(slots,f['MissingIDs'])
        prices = f['MissingSeen']
        rank = prices.sum(2).argmin(1)
        eq(slots[np.arange(3072),rank],winner)
        archive = z['archive']
        chosen = dict(ids=archive[winner], seen=prices[np.arange(3072),rank],
                      right=winner == z['loc'], gap=f['MissingGap'])
        return dict(text=z['text'], correct=archive[z['loc']], Missing=chosen)


def omitted(d, panel):
    prefix = panel+'G96_'
    with np.load(d[486]/'records.npz') as z:
        archive, truth = z[panel+'archive'], z[panel+'loc']
        text = z[prefix+'text']
        eq(text[:,64:], z[panel+'window'][:,160:224])
        result = dict(text=text)
        for j,scope in enumerate(SCOPES):
            k = prefix+scope
            winner = z[k+'Slot']
            eq(winner//1024, (np.arange(3072)//768)^j)
            ids = 65536*np.arange(3072)+z[panel+'labels'][0,winner]
            seen = prior.cache(z,prefix,'Observed',ids)
            result[scope] = dict(ids=archive[winner], seen=seen, right=winner==truth, gap=z[k+'Gap'])
    return result


def pair(d, packet, blocks, n):
    candidates = []
    q = np.arange(1536)
    groups = packet['loc']//1024
    for b in (0,1):
        head = f'n{n}b{b}'
        with np.load(d[488]/(head+'-Pair.npz')) as z:
            k = z['index']
            order = z['winner']
            ids = z['ids'][q,k]
            eq(z['slots'][q,k], order)
            with np.load(d[479]/'records.npz') as full:
                eq(full[head+'Order'][order],ids)
            true = (groups == b) & (packet['loc']%1024 == ids)
            eq(blocks[b][ids[true]], packet['text'][true,:64])
            candidates.append(dict(ids=blocks[b][ids], seen=prior.bits(z['observed'][q,k]),
                                   right=true, gap=z['gap']))
    result = dict(text=packet['text'])
    for j,scope in enumerate(SCOPES):
        result[scope] = {k:np.stack([a[k] for a in candidates])[groups^j,q] for k in candidates[0]}
    return result


def reference(case, source, folder):
    with np.load(folder/(case+'.npz')) as z:
        for scope in SCOPES:
            if scope not in source:
                continue
            a = source[scope]
            eq(a['gap'],z[scope+'lead'])
            eq(a['right'],z[scope+'right'])
            assert a['right'].any() == (scope == 'Present')
            a.update(recent=z[scope+'recent'], candidate=z[scope+'candidate'])
            for p in ('Soft','Selective','Recalibrated'):
                cutoff = CUTS['old' if p=='Soft' else 'cut']
                w = np.where(a['gap'] > cutoff, .75, 0. if p=='Selective' else .0625)
                eq(w,z[scope+p+'Initial'])
                base = read(a['recent'],a['candidate'],w)
                eq(base['Gain'], z[scope+p+'Gain'])
                eq(base['Positions'], z[scope+p+'Positions'])
            assert a['ids'].shape == (len(source['text']),64)
            assert a['seen'].shape == a['recent'].shape == (len(a['ids']),32)


def inputs(root):
    folders, packet = paths(root)
    blocks = bank.pools(folders,packet)
    panels = dict(F476=immediate(folders))
    for panel in '01':
        panels[f'P{panel}G96'] = omitted(folders, panel)
    for n in (65536,524288):
        panels[f'Pair{n}'] = pair(folders,packet,blocks,n)
    assert tuple(panels) == CASES
    calibration = set(map(bytes,panels['F476']['text'][:,64:96]))
    assert len(calibration) == 3072
    for case,source in panels.items():
        if case != 'F476':
            assert calibration.isdisjoint(map(bytes,source['text'][:,64:96]))
        reference(case, source, folders[490])
    return folders,panels
