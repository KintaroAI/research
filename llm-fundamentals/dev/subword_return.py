"""F265. Construct disjoint transfers and score independent address and detail channels."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import re

import numpy as np

from audit257 import load
import subword_events as events


ARMS = ('Order','Consequence')
TRAIN = 'Sara Billy Daisy Buddy Ollie Lila Jen Leo Jim Joe Bella Mark'.split()
VALID = 'Ellie Johnny Jill Emily'.split()
HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00253-subword-consequence.json'
Q, R, D = events.Q, events.R, events.D
ROLES = ('donor','object','recipient')
SEED = 2651
BATCH = 256
CHECKS = (0,100,500,2000)


def sha(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def assemble(groups, pieces, tokenizer):
    """Tokenize every complete clause. Order and Consequence differ only in assignment."""
    lookup = {p:i for i,p in enumerate(pieces)}
    rows = {'Source':[], 'Order':[], 'Consequence':[]}
    strings = {k:[] for k in rows}
    for a,b,obj in groups:
        for t,(v,p) in enumerate(events.FRAMES):
            for giver,taker in ((a,b),(b,a)):
                first,last = (giver,taker) if t%2 == 0 else (taker,giver)
                phrases = {'Source':('Then',first,v,'the',obj,p,last),
                           'Order':('Later',first,'passed','the',obj,'to',last),
                           'Consequence':('Later',taker,'passed','the',obj,'to',giver)}
                for label,words in phrases.items():
                    strings[label].append(' '+' '.join(words)+'.')
                    row = [lookup[(' '+w).encode()] for w in words]+[lookup[b'.']]
                    rows[label].append(row)
    for label, expected in rows.items():
        encoded = tokenizer.encode_batch_fast(strings[label],add_special_tokens=False)
        for sentence,ids,item in zip(strings[label],expected,encoded,strict=True):
            assert item.ids == ids and len(ids) == 8
            assert b''.join(pieces[i] for i in ids) == sentence.encode()
        rows[label] = np.array(expected,dtype='<i8').reshape(len(groups),4,2,8)
    check_groups(rows)
    return rows


def check_groups(rows):
    x, order, consequence = (rows[k] for k in ('Source', *ARMS))
    assert x.shape == order.shape == consequence.shape
    assert x.shape[1:] == (4,2,8)
    assert np.all(order[..., [1,4,6]] == x[..., [1,4,6]])
    assert np.all(consequence == consequence[:, :1])
    assert np.all(consequence[:,::2] == order[:,::2,::-1])
    assert np.all(consequence[:,1::2] == order[:,1::2])
    assert (np.any(consequence != order,axis=-1).sum(axis=(1,2)) == 4).all()
    for orig, left, right in zip(x,order,consequence,strict=True):
        assert len(set(map(tuple,orig.reshape(8,8)))) == 8
        a,b = (Counter(map(tuple,m.reshape(8,8))) for m in (left,right))
        assert a == b and sorted(a.values()) == [4,4]


def overlap(data, pieces, inputs, cache):
    """Report literal overlap separately from the disjoint actor-pair check."""
    strings = {}
    for k,split in data.items():
        strings[k] = {label:{b''.join(pieces[t] for t in row).lstrip().lower()
                             for row in split[label].reshape(-1,8)}
                      for label in ('Source','Consequence')}
    result = {}
    # F260 already excluded report source hits. Check derived targets and other splits too.
    sources,_ = events._find_seen(cache,inputs)
    pattern = re.compile(rb'later (?=([a-z]+ passed the [a-z]+ to [a-z]+\.))')
    for part in inputs:
        returns, tail, h = set(), b'', sha256()
        with (cache/(part+'.bin')).open('rb') as f:
            while raw := f.read(8<<20):
                h.update(raw)
                block = tail+raw.lower()
                returns.update(b'later '+s for s in pattern.findall(block))
                tail = block[-128:]
        assert h.hexdigest() == inputs[part]['sha']
        result[part] = {k:dict(source=len(bank['Source'] & sources[part]),
                               future=len(bank['Consequence'] & returns))
                        for k,bank in strings.items()}
        assert result[part]['report']['source'] == 0
    return result


def build(f257,cache,report):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    groups = {'train':list(product(events.PEOPLE,TRAIN,events.OBJECTS)),
              'validation':list(product(events.PEOPLE,VALID,events.OBJECTS)),
              'report':report.groups}
    assert tuple(map(len,groups.values())) == (1152,384,527)
    seen = set()
    splits = {}
    for label, group in groups.items():
        pairs = {tuple(sorted((a,b))) for a,b,_ in group}
        assert not pairs & seen and all(a != b for a,b in pairs)
        seen.update(pairs)
        splits[label] = assemble(group,report.pieces,tok)
    assert len(seen) == 144+48+66
    np.testing.assert_array_equal(splits['report']['Source'],report.ids)
    meta = dict(ids={k:{label:sha(rows) for label,rows in bank.items()} for k,bank in splits.items()},
                pairs=len(seen), rows={k:len(g)*8 for k,g in groups.items()},
                overlap=overlap(splits,report.pieces,load(f257/'setup.json')['inputs'],cache))
    assert all(n == 0 for scans in meta['overlap'].values() for split in scans.values()
               for n in split.values()),meta['overlap']
    return splits,meta


def schedule():
    rng = np.random.default_rng(SEED)
    order = [rng.permutation(9216) for _ in range((2000+35)//36)]
    return np.concatenate(order).reshape(-1,BATCH)[:2000]


def values(wire):
    assert wire.ndim == 2 and wire.dtype == np.uint8 and wire.shape[1] == 1024
    x = np.ascontiguousarray(wire).view('<f2').astype('f4').reshape(-1,2,256)
    assert np.isfinite(x).all()
    assert np.max(abs(np.linalg.norm(x,axis=-1)-1)) < .001
    return x


def raw_fields(wire, calibration):
    x = values(wire).reshape(-1,4,2,2,256)
    c = values(calibration).mean(axis=0,dtype='f8')
    return dict(vectors=x,center=c)


def directions(raw):
    return (raw['vectors'].astype('f8')-raw['center']).reshape(-1,4,2,512)


def addresses(query, candidates):
    """Return archive offsets from key geometry alone. Physical direction zero breaks ties."""
    left = events._cos(query[:,Q,D], candidates[:,R,0])
    right = events._cos(query[:,Q,D], candidates[:,R,1])
    vote = events._compare(right-left)
    indices = 8*np.arange(len(query))[:,None]+2*R+(vote>0)
    return indices,vote


def grouped_hits(votes):
    """Win and tie counts for the two physical order strata, including by source frame."""
    hit = votes == (2*D-1)
    def stats(use):
        h, tied = hit[:,use], votes[:,use] == 0
        return dict(n=int(h.size),strict=float(h.mean()),tied=float(tied.mean()),
                    half_credit=float((h+.5*tied).mean()),
                    both_directions=float(h.reshape(-1,2).all(-1).mean()))
    return {name:dict(**stats(mask),frames=[stats(mask & (Q==i)) for i in range(4)])
            for name,mask in events.STRATA.items()}


def recovery(pred,truth):
    assert pred.shape == truth.shape and truth.shape[1:] == (4,2,8)
    hit = pred == truth
    exact = hit.all(-1)
    return dict(token=float(hit.mean()),exact=float(exact.mean()),
                first_actor=float(hit[...,1].mean()),last_actor=float(hit[...,6].mean()),
                both_actors=float((hit[...,1] & hit[...,6]).mean()),
                frame_direction=exact.mean(axis=0).tolist())


def pools(panel):
    """Group by the two roles held fixed. Require all donor, object and recipient choices."""
    y = panel.truth[:,0].reshape(-1,3)
    assert len(np.unique(y,axis=0)) == len(y)
    assert np.all(panel.truth == panel.truth[:,:1])
    options = {}
    use = np.ones(len(y),bool)
    for j,label in enumerate(ROLES):
        key = list(map(tuple,np.delete(y,j,axis=1)))
        bank = defaultdict(list)
        for i,k in enumerate(key):
            bank[k].append(i)
        size = len(np.unique(y[:,j]))-(1 if j==1 else 2)
        assert size > 0
        neighbors = np.zeros((len(y),size),dtype='i8')
        for i,k in enumerate(key):
            choices = [v for v in bank[k] if v != i]
            assert len(choices) <= size
            if len(choices) == size:
                neighbors[i] = choices
            else:
                use[i] = False
        options[label] = neighbors
    assert use.any()
    return use,options


def shortcuts(panel,raw):
    """Average half-credit over every one-role alternative before averaging queries."""
    use,options = pools(panel)
    x = directions(raw).transpose(1,0,2,3).reshape(4,-1,512)
    result = {}
    for label, neighbors in options.items():
        shards = []
        for q in range(4):
            for r in range(4):
                if q//2 == r//2:
                    continue
                right = events._cos(x[q,use],x[r,use])
                # Avoid a query by entire archive matrix, including in the diagnostics.
                comp = []
                for idx in neighbors[use].T:
                    wrong = events._cos(x[q,use],x[r,idx])
                    comp.append(events._compare(right-wrong))
                shards.append(np.stack(comp,axis=1))
        margin = np.concatenate(shards)
        result[label] = dict(half_credit=float(((margin+1)/2).mean(axis=1).mean()),
                             strict=float((margin>0).mean()),tied=float((margin==0).mean()),
                             alternatives=int(margin.shape[1]),queries=int(margin.shape[0]),
                             dropped=int(8*(~use).sum()))
    return result


def calibration(wire,center_wire,truth):
    raw = raw_fields(wire,center_wire)
    z = directions(raw)
    _,v = addresses(z,z)
    summary = grouped_hits(v)
    error = values(wire).astype('f8')-values(truth)
    return dict(mse=float(np.square(error).mean()),same_order=summary['same_order']['half_credit'],
                opposite_order=summary['opposite_order']['half_credit'],
                tied=summary['all']['tied'], keys=sha(wire), calibration=sha(center_wire))


def known(payload,splits):
    """The future oracle can see its target. It never produces training or search keys."""
    direct, optimal = {}, {}
    for k,bank in splits.items():
        direct[k] = {}
        for label,ids in bank.items():
            key = k+'_'+label
            assert len(values(payload[key])) == ids.size//8
            direct[k][label] = recovery(payload[key+'_read'],ids)
    for label in ARMS:
        item = direct['report'][label]
        assert np.min(item['frame_direction']) >= .99, (label,item)
        raw = raw_fields(payload['report_'+label],payload['text'])
        x = directions(raw)
        _,votes = addresses(x,x)
        optimal[label] = grouped_hits(votes)
        want = int(label == 'Consequence')
        assert optimal[label]['same_order']['strict'] == 1
        assert optimal[label]['opposite_order']['strict'] == want
        assert optimal[label]['all']['tied'] == 0
    assert direct['report']['Source']['exact'] == 1
    return dict(direct=direct,oracle=optimal)


def intervention(raw,archive,opened,keys_opened,detail_opened):
    """Archive rows are the isolated greedy decodes of each stored source packet."""
    z = directions(raw)
    ids,v = addresses(z,z)
    changed,v_swap = addresses(z,z[:,:,::-1])
    strict = v != 0
    assert np.array_equal(v_swap,-v)
    assert np.array_equal(changed,ids^strict.astype(np.int64))
    words = archive.reshape(-1,8)
    np.testing.assert_array_equal(opened,words[ids])
    np.testing.assert_array_equal(keys_opened,words[changed])
    np.testing.assert_array_equal(detail_opened,words[ids^1])
    return dict(queries=int(ids.size),strict=int(strict.sum()),ties=int((~strict).sum()),
                addresses_changed=int(np.sum(changed!=ids)),
                output_changed_on_key_swap=int(np.any(opened != keys_opened,axis=-1).sum()),
                output_changed_on_detail_swap=int(np.any(opened != detail_opened,axis=-1).sum()),
                address_sha=sha(ids), key_swap_address_sha=sha(changed))
