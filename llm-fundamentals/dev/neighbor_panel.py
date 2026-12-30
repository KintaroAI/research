"""F290. Extend and regroup held F268 story windows, before loading a reader."""
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest,load
from natural_gallery import PANEL_SHA, PREVIEW_SHA, STRICT
from story_corpus import BASE,canonical
from subword_holdout import BANK,UNSAFE,stems,training_hits

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00278-subword-neighbors.json'
LEFT = ((4,3,2,1),(4,5,6,7,3,2))
ANIMAL = re.compile(r'\b(?:cats?|dogs?|rabbits?|horses?|kittens?|pupp(?:y|ies)|bunn(?:y|ies)|pon(?:y|ies))\b')
TAGS = ('intact','neutral','scramble','same','fixed0','fixed1','fixed2','fixed3',
        'name_match','name_rotate','name_constant')


def context(text):
    words = set(re.findall('[a-z]+',text.casefold()))-set(BANK)
    return set().union(*(stems(w) for w in words)),bool(words&UNSAFE)


def extensions(f268,bank,tok,pieces):
    candidates = {}
    shards = load(f268/'setup.json')['shards']
    assert set(shards)=={'data30.json','data31.json','data32.json'}
    for shard,h in shards.items():
        assert digest(BASE/shard)==h
        stories = load(BASE/shard)
        for i,group in enumerate(bank):
            for j,row in enumerate(group):
                if row['shard']!=shard:
                    continue
                text = stories[row['index']]['story'].strip()
                assert canonical(text).hex()==row['doc'] and row['marker']==BANK[j]
                enc = tok.encode(text)
                assert enc.ids[row['start']:row['start']+8]==row['ids']
                side = (i+j//4)%2
                assert row['pos']==(3,6)[side]
                for left in LEFT[side]:
                    start = row['start']-left
                    if start<0 or start+16>len(enc.ids):
                        continue
                    a,b = enc.offsets[start][0],enc.offsets[start+15][1]
                    if a and text[a-1].isalpha() and text[a].isalpha():
                        continue
                    if b<len(text) and text[b-1].isalpha() and text[b].isalpha():
                        continue
                    window = text[a:b]
                    ids = enc.ids[start:start+16]
                    if b''.join(pieces[k] for k in ids)!=window.encode():
                        continue
                    terms,bad = context(window)
                    if bad or ANIMAL.findall(window.lower())!=[BANK[j]]:
                        continue
                    candidates[i,j,left] = dict(src=i,j=j,left=left,ids=ids,text=window,
                                                 ctx=terms,doc=row['doc'],pos=row['pos']+left)
        del stories
    return candidates


def select(candidates):
    taken = set()
    groups = []
    for episode in range(42):
        a = episode%2
        rest = [e for e in candidates.values() if e['src']%2==a and e['doc'] not in taken
                and (episode>=20 or e['src'] in STRICT)]
        sides = [{w:[e for e in rest if e['left']==w and e['j']==j]
                  for w in LEFT[(a+j//4)%2]} for j in range(8)]
        def support(pair):
            sizes = [len(pool[pair[j//4]]) for j,pool in enumerate(sides)]
            return min(sizes),sum(sizes)
        pairs = [(u,v) for u in LEFT[a] for v in LEFT[1-a]]
        for pair in sorted(pairs,key=support,reverse=True):
            if support(pair)[0]==0:
                continue
            pools = [p[pair[j//4]] for j,p in enumerate(sides)]
            bags = [set(),set()]
            chosen = {}
            for j in sorted(range(8),key=lambda j:len(pools[j])):
                allowed = [e for e in pools[j] if bags[1-j//4].isdisjoint(e['ctx'])]
                if not allowed:
                    break
                def rank(e):
                    return sum((e['src'],j,w) in candidates for w in sides[j]),e['src']
                x = chosen[j] = min(allowed,key=rank)
                bags[j//4].update(x['ctx'])
            if len(chosen)==8:
                break
        else:
            raise ValueError(f'insufficient unambiguous context at episode {episode}')
        groups.append([chosen[j] for j in range(8)])
        taken.update(e['doc'] for e in chosen.values())
    assert len(taken)==336
    return groups


def eligible(groups):
    mask = np.zeros((42,2,4,42),dtype=bool)
    for i,g in enumerate(groups):
        for j in range(i%2,42,2):
            for side in (0,1):
                bag = set.union(*(e['ctx'] for e in groups[j][4*(1-side):4*(2-side)]))
                for c in range(4):
                    mask[i,side,c,j] = g[4*side+c]['ctx'].isdisjoint(bag)
        assert mask[i,:,:,i].all()
    assert mask.sum(-1).min()>=3 and mask[:20,:,:,:20].sum(-1).min()>=2
    return mask


def protect(f257,f278,f281,rows,markers):
    other = load(f278/'verified.json')['records']
    seen = {r['doc'] for groups in other.values() for g in groups for r in g['rows']}
    assert seen.isdisjoint(r['doc'] for r in rows)
    wanted = {np.asarray(r['ids'],dtype='<u2').tobytes() for r in rows}
    assert len(wanted)==336 and not training_hits(f257,markers,wanted)
    with np.load(f281/'pairs.npz') as f:
        for seq in (f['Synopsis'],np.concatenate([f['Passage'],f['Next']],axis=2)):
            x = seq.reshape(-1,seq.shape[2])
            target = np.isin(x,markers)
            for k in (3,6):
                i,j = np.nonzero(target[:,k:x.shape[1]-7+k])
                assert wanted.isdisjoint(map(bytes,x[i[:,None],j[:,None]+np.arange(8)]))


def edits(groups,orig,markers,pet,tok):
    rng = np.random.default_rng(2902)
    order = np.random.default_rng(2903)
    cues = np.array([tok.encode(' One day '+name+' went to the park.').ids
                     for name in ('Lily','Tom','Tim','Lucy','Ben')])
    assert cues.shape==(5,8) and len(set(cues[:,2]))==5
    rows = [e for g in groups for e in g]
    x = np.tile(np.asarray([e['ids'] for e in rows],dtype='<u2'),(len(TAGS),1,1))
    for i,row in enumerate(rows):
        j,pos = i%8,row['pos']
        side = j//4
        if not j:
            family = order.permutation(4)
        assert x[0,i,pos]==markers[j]
        x[1,i,pos] = pet
        mask = np.arange(16)!=pos
        x[2,i,mask] = rng.permutation(x[0,i,mask])
        x[3,i,pos] = markers[(j+4)%8]
        x[4:8,i,pos] = markers[4*side:4*side+4]
        assert np.array_equal(x[4+j%4,i],x[0,i])
        for k,v in enumerate((family[j%4],family[(j+side)%4],4),8):
            x[k,i] = np.concatenate([orig[i],cues[v]] if pos<8 else [cues[v],orig[i]])
    assert x.max()<10000 and len(set(map(bytes,x[1])))==336
    return x


def build(f257,f268,f278,f281):
    assert digest(f268/'verified.json')==PANEL_SHA and digest(f268/'review.txt')==PREVIEW_SHA
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    markers = np.array([pieces.index((' '+word).encode()) for word in BANK])
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    bank = load(f268/'verified.json')['report']
    groups = select(extensions(f268,bank,tok,pieces))
    rows = [r for g in groups for r in g]
    anchors = [bank[r['src']][r['j']] for r in rows]
    protect(f257,f278,f281,anchors,markers)
    orig = np.array([a['ids'] for a in anchors])
    ids = edits(groups,orig,markers,pieces.index(b' pet'),tok)
    for i,e in enumerate(rows):
        assert e['j']==i%8 and tok.encode(e['text']).ids==e['ids']
        for k in (0,1,3,4,5,6,7):
            x = ids[k,i]
            assert tok.encode(b''.join(pieces[t] for t in x).decode()).ids==x.tolist()
    return dict(ids=ids,markers=markers,pool=eligible(groups),
                **{k:np.array([e[k] for e in rows]) for k in ('src','left','pos','text')})
