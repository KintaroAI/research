"""F269. Matched natural windows, evaluator-only indexing and reusable key scoring."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations
import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load
from subword_gallery import Panel, TOL, vote
from subword_holdout import BANK, context, repeats, safe


PANEL_SHA = '784863def2605595acfcc7643540f2cead8935b3f37f6eeb5cbc21ca520493d1'
PREVIEW_SHA = '18cc6ccd8e11a7382165754d4ad00b8c954e1568cc98a16ad0eac2fe769d28d2'
# One-based preview line numbers from F268, including the two initial pilots.
FLAGGED = {4,7,10,11,13,14,19,20,27,29,33,37,41,46,47,48,57,60,62,64,65}
STRICT = np.array([i for i in range(64) if i+3 not in FLAGGED | {56,58,66}])
PANELS = dict(full=np.arange(64), strict=STRICT)
# Store real examples first. The diagonal of each replacement bank points back
# to the original, yielding exactly four alternatives per context in total.
INTACT = np.arange(512).reshape(64,2,4)
NEUTRAL = INTACT+2048
FIXED = np.empty((64,2,4,4),dtype='i8')
DIAG = np.arange(4)
FIXED[:,:,DIAG,DIAG] = INTACT
FIXED[:,:,~np.eye(4,dtype=bool)] = np.arange(512,2048).reshape(64,2,12)
VIEWS = dict(intact=(INTACT, INTACT[:,:,None,:]), fixed=(INTACT,FIXED),
             neutral=(NEUTRAL, NEUTRAL[:,:,None,:]))


@dataclass
class Windows:
    panel: Panel
    positions: np.ndarray
    pilot: np.ndarray
    eligible: np.ndarray

    def archive(self):
        return dict(ids=self.panel.ids, pos=self.positions, pool=self.eligible, strict=STRICT,
                    intact=INTACT, fixed=FIXED, neutral=NEUTRAL)


def pool_mask(groups):
    """Keep a whole gallery only if all four contexts are eligible for this query."""
    contents = [[context(r) for r in group] for group in groups]
    bags = [[set.union(*row[4:]),set.union(*row[:4])] for row in contents]
    mask = np.zeros((64,2,4,64),dtype=bool)
    for i, group in enumerate(contents):
        for j in range(i%2,64,2):
            for k, terms in enumerate(group):
                mask[i,k//4,k%4,j] = terms.isdisjoint(bags[j][k//4])
    assert all(mask[i,:,:,i].all() for i in range(64))
    return mask


def build(f257, f268):
    assert digest(f268/'verified.json') == PANEL_SHA
    assert digest(f268/'review.txt') == PREVIEW_SHA
    record = load(f268/'verified.json')
    assert record == load(f268/'scores.json') and record['decision'] == 'success'
    assert record['setup'] == digest(f268/'setup.json')
    assert load(f268/'setup.json')['f257'] == digest(f257/'verified.json')
    old = load(f257/'setup.json')
    for name in ('pieces.json','tokenizer.json'):
        assert digest(f257/name) == old['artifacts'][name]
    pieces = [bytes.fromhex(h) for h in load(f257/'pieces.json')]
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    markers = np.array([pieces.index((' '+word).encode()) for word in BANK]).reshape(2,4)
    pet = pieces.index(b' pet')
    groups = record['pilot']+record['report']
    assert len(record['pilot']) == 2 and len(record['report']) == 64
    assert np.bincount(STRICT%2).tolist() == [20,20]
    all_docs, phrases = set(), set()
    for i, group in enumerate(groups):
        assert len(group) == 8
        for j,r in enumerate(group):
            assert r['doc'] not in all_docs and not phrases.intersection(repeats(r))
            all_docs.add(r['doc'])
            phrases.update(repeats(r))
            assert safe(r) and r['marker'] == BANK[j] and r['pos'] == (3,6)[(i+j//4)%2]
            assert r['ids'][r['pos']] == markers.ravel()[j]
            assert r['text'].encode() == b''.join(pieces[k] for k in r['ids'])
            assert tok.encode(r['text']).ids == r['ids']
    ids = np.full((2560,8),-1,dtype='i8')
    pos = np.empty(2560,dtype='i8')
    for i,group in enumerate(record['report']):
        for j,r in enumerate(group):
            rows = list(FIXED[i,j//4,j%4])+[NEUTRAL[i,j//4,j%4]]
            ids[rows] = r['ids']
            pos[rows] = r['pos']
            ids[rows,r['pos']] = [*markers[j//4],pet]
            assert np.array_equal(ids[8*i+j],r['ids'])
    assert ids.min() >= 0 and ids.max() < 10000
    texts = tuple(b''.join(pieces[k] for k in row).decode() for row in ids)
    for t,x in zip(texts,ids,strict=True):
        assert np.array_equal(tok.encode(t).ids,x)
    pool = pool_mask(record['report'])
    low = {key:int(pool[idx][...,idx].sum(axis=-1).min()) for key,idx in PANELS.items()}
    assert low == dict(full=15,strict=11)
    summary = dict(ids=sha256(ids).hexdigest(), holdout=PANEL_SHA, preview=PREVIEW_SHA,
                   strict_lines=(STRICT+3).tolist(), pool_min=low, pet=pet, docs=len(all_docs))
    pilot = np.array([r['ids'] for group in record['pilot'] for r in group])
    return Windows(Panel(ids,pieces,texts,summary),pos,pilot,pool)


def _draws(index):
    generator = np.random.default_rng(2691)
    return np.concatenate([generator.choice(np.flatnonzero(index%2==k),size=(5000,len(index)//2))
                           for k in (0,1)],axis=1)


DRAWS = {key:_draws(idx) for key,idx in PANELS.items()}


def interval(x, subset):
    """First average all related choices within each independent story episode."""
    values = np.asarray(x,dtype='f8').reshape(len(PANELS[subset]),-1).mean(axis=1)
    assert np.isfinite(values).all()
    ci = np.quantile(values[DRAWS[subset]].mean(axis=1),(.025,.975))
    return dict(estimate=float(values.mean()),ci95=ci.tolist())


def choices(sim, view='intact'):
    """Rows are episode, direction, query, donor context, candidate family.

    For learned keys, pass a 512 by 512 query-to-candidate similarity matrix
    in F268 report order. No original IDs or decoder labels enter the ranking.
    """
    left, right = VIEWS[view]
    return sim[left[:,:,:,None,None],right[:,::-1,None,:,:]]


def matched(scores, subset='full', tags=None, view='intact'):
    """The optional readout is from the selected messages, never the key itself."""
    ids = PANELS[subset]
    x = scores[ids]
    assert x.shape == (len(ids),2,4,4 if view == 'fixed' else 1,4)
    votes = vote(x.reshape(-1,4)).reshape(x.shape)
    matches = np.eye(4)[None,None,:,None,:]
    hits = (votes*matches).sum(axis=-1)
    out = dict(**interval(hits,subset), queries=len(ids)*8, comparisons=hits.size,
               strict=int((hits==1).sum()), ties=int((votes.max(axis=-1)<1).sum()),
               episodes=hits.mean(axis=(1,2,3)).tolist(),
               forward=float(hits[:,0].mean()), backward=float(hits[:,1].mean()),
               A4=float(hits[ids%2==0].mean()), A7=float(hits[ids%2==1].mean()),
               classes=hits.mean(axis=(0,1,3)).tolist(),
               directional_classes=hits.mean(axis=(0,3)).tolist())
    a,b = votes.mean(axis=(0,3))
    matrix = (a+b.T)/8
    rates = np.array([matrix[DIAG,perm].sum() for perm in permutations(range(4))])
    assert abs(rates[0]-out['estimate']) <= 1e-12
    out.update(mapping_rank=1+int((rates>rates[0]+TOL).sum()),
               mapping_ties=int((abs(rates-rates[0])<=TOL).sum()), mapping=rates.tolist())
    if tags is not None and view != 'neutral':
        candidates = VIEWS[view][1][ids,::-1]
        eligible = tags[candidates][:,:,None,:,:] == DIAG[None,None,:,None,None]
        for name, valid in [('decoded',eligible),('joint',eligible*matches)]:
            chosen = (valid*votes).sum(axis=-1)
            baseline = valid.mean(axis=-1)
            out[name] = dict(rate=float(chosen.mean()),uniform=float(baseline.mean()),
                             gain=interval(chosen-baseline,subset))
    return out


def mixed(sim, pool, subset):
    """Rank within all eligible opposite galleries with half-panel offset preserved."""
    ix = PANELS[subset]
    q = INTACT[ix,:,:,None,None]
    c = INTACT[ix].transpose(1,0,2)[None,::-1,None,:,:]
    eligible = pool[ix][...,ix]
    assert eligible.shape == (len(ix),2,4,len(ix))
    counts = eligible.sum(axis=-1)
    assert counts.min() >= 2
    x = np.where(eligible[...,None],sim[q,c],-np.inf).reshape(len(ix),2,4,-1)
    labels = np.arange(x.shape[-1])[None,None,None,:]%4 == DIAG[None,None,:,None]
    out = dict(min_galleries=int(counts.min()),median_galleries=float(np.median(counts)))
    for k in (1,5):
        threshold = np.partition(x,-k,axis=-1)[...,-k,None]
        assert np.isfinite(threshold).all()
        above = x > threshold+TOL
        tied = np.abs(x-threshold) <= TOL
        free = (k-above.sum(axis=-1,keepdims=True))/tied.sum(axis=-1,keepdims=True)
        weights = above+free*tied
        hits = (weights*labels).sum(axis=-1)/k
        out[f'p{k}'] = interval(hits,subset)
    return out


def evaluate(sim, pool, tags=None):
    """Evaluate intact-only keys [512,512], or all controlled edits [2560,2560]."""
    assert sim.shape in ((512,512),(2560,2560)) and np.isfinite(sim).all()
    views = VIEWS if len(sim)==2560 else ('intact',)
    scores = {view:choices(sim,view) for view in views}
    out = {}
    for key in PANELS:
        item = {v:matched(values,key,tags,v) for v,values in scores.items()}
        item['mixed'] = mixed(sim,pool,key)
        if 'neutral' in item:
            for control in ('fixed','neutral'):
                changes = np.array(item['intact']['episodes'])-item[control]['episodes']
                item['intact_minus_'+control] = interval(changes,key)
        out[key] = item
    return out


def paired(a, b):
    return {k:interval(np.array(a[k]['intact']['episodes'])-b[k]['intact']['episodes'],k)
            for k in PANELS}


def qualify():
    keys = np.tile(np.arange(4),128)
    perfect = (keys[:,None] == keys[None,:]).astype(float)
    correct = matched(choices(perfect),tags=keys)
    assert correct['forward'] == correct['backward'] == 1
    assert correct['joint']['gain']['estimate'] == .75
    bias = matched(choices(perfect),tags=np.zeros_like(keys))
    assert bias['decoded']['gain']['estimate'] == 0.
    ties = matched(choices(np.zeros_like(perfect)),tags=keys)
    assert ties['estimate'] == .25 and ties['ties'] == 512 and ties['joint']['gain']['estimate'] == 0
    assert matched(choices(np.roll(perfect,1,axis=1)))['estimate'] == 0
    return dict(oracle=1.,tied=.25,deranged=0.,constant_decode_gain=0.)
