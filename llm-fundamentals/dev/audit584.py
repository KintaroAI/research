"""F584. Independent first-return scoring and chronology on held-out open stories."""
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np
from tokenizers import Tokenizer
from story_corpus import BASE

from audit257 import digest,load
from audit569 import near,eq
from audit574 import TRIPLE
from audit584_model import frozen,reconstruct,NEW,OLD


def verify(out,text,tag,phase,doc,model):
    filename = out/(tag+'.npz')
    assert digest(filename)==doc['files'][tag]
    with np.load(filename) as src:
        f = dict(src)
    decisions = reconstruct(f,text,tag,phase,model)
    def cut(x):
        return np.stack([line[j:j+128] for line,j in zip(x,phase,strict=True)])
    anchor = cut(f['Anchor'])
    rows = dict(Anchor=anchor.mean(1))
    start = np.clip(f['address']//8*8-60,0,15616)
    origin = (11649+phase)[:,None]
    t = 32*np.arange(16)-phase[:,None]
    contact = (start<origin+128)&(start+128>origin)&(t>=0)&(t<128)
    stats = doc['table'][tag]
    assert set(stats)=={'Anchor',*OLD,*NEW}
    near([stats['Anchor']['whole'],stats['Anchor']['cost']],[f['Anchor'].mean(),anchor.mean()],1.e-10)
    for k,use in decisions.items():
        crop = cut(f[k])
        rows[k] = crop.mean(1)
        rows[k+'Calls'] = use.sum(1)
        delta = cut(f['Never'])-crop
        extra = crop-anchor
        record = doc['table'][tag][k]
        near([crop.mean(),cut(use.repeat(32,1)).mean()],[record['cost'],record['coverage']],1.e-10)
        assert record['harm']==(extra.sum(1)>1.e-10).sum()
        assert record['calls']==use.sum() and record['total']==use.size
        if tag=='Interrupted':
            assert record['contact']==np.any(contact&use,axis=1).sum()
        else:
            assert record['contact'] is None
        near(record['by32'],[v.mean() for v in np.split(delta,4,axis=1)],1.e-10)
        near(record['byphase'],[delta[phase//96==j].mean() for j in range(4)],1.e-10)
        for key,value in dict(whole=f[k].mean(),peak=extra.max(),worst=extra.sum(1).max()).items():
            near(record[key],value,1.e-10)
    print('Confirmed transpositions, votes, prices, schedules, contacts and harms',tag,flush=True)
    return rows


def stream(out,root,setup):
    # Select from raw JSON in order. Independent normalization and per-story
    # encoding avoid silently changing an inter-story boundary.
    shard = BASE/'data44.json'
    assert digest(shard)=='f67d5f7cc449ac30d97976ac9d95cd481904aad1941c346afb32349ce559f95c'
    vocab = root/'exp_00257/001_corpus'
    assert digest(vocab/'verified.json')=='3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'
    assert digest(vocab/'setup.json')==load(vocab/'verified.json')['setup']
    for filename in ('tokenizer.json','pieces.json'):
        assert digest(vocab/filename)==load(vocab/'setup.json')['artifacts'][filename]
    tokenizer = Tokenizer.from_file(str(vocab/'tokenizer.json'))
    pieces = list(map(bytes.fromhex,load(vocab/'pieces.json')))
    assert pieces[2311]==b'\n\n'
    assert digest(out/'stream.bin')==setup['stream']
    text = np.fromfile(out/'stream.bin',dtype='<u2')
    assert np.all(text<10000) and len(text)>=65536+2304*512
    seen = set()
    pos = 0
    for item in load(shard):
        story = item['story'].strip()
        key = sha256(' '.join(story.casefold().split()).encode()).digest()
        if not story or key in seen:
            continue
        if seen:
            assert text[pos]==2311
            pos += 1
        seen.add(key)
        ids = tokenizer.encode(story,add_special_tokens=False).ids
        assert b''.join(pieces[k] for k in ids)==story.encode()
        eq(text[pos:pos+len(ids)],ids)
        pos += len(ids)
        if len(seen)==9000:
            break
    assert len(seen)==9000 and pos==len(text)
    print('Verified all 9,000 source stories, subword IDs and separating tokens.',flush=True)
    return text


def intervals(doc,a,b,c):
    indices = np.random.default_rng(5792).integers(2304,size=(5000,36),dtype='i4')
    def interval(x):
        windows = np.vstack([np.roll(x,-j) for j in range(64)]).mean(0)
        return [x.mean(),*np.quantile(windows[indices].mean(1),[.025,.975])]
    base = (a['Never']-a['Original'])-(b['Never']-b['Original'])
    assert set(doc['cases'])==set(OLD+NEW)
    for name,row in doc['cases'].items():
        gain,removed = a['Never']-a[name],b['Never']-b[name]
        net = gain-removed
        values = dict(gain=gain,removed=removed,specific=net,reference=base,margin=net-.8*base,
                      budget=c['OriginalCalls']/4-c[name+'Calls'],intact=c['Anchor']-c[name],
                      pace=a['Pace']-a[name])
        assert set(values)==set(row['ci'])
        bounds = {}
        for k,v in values.items():
            bounds[k] = interval(v)
            near(row['ci'][k],bounds[k],1.e-10)
        initial,lower = np.minimum(bounds['gain'],bounds['specific'])[:2]
        main = 'negative' if initial<.005 else 'success' if lower>0 else 'inconclusive'
        assert row['decision']==main
        budget = np.min([bounds['margin'],bounds['budget'],np.array(bounds['intact'])+.002],axis=0)
        points = initial>=.005 and base.mean()>0 and budget[0]>=0
        clear = lower>0 and bounds['reference'][1]>0 and budget[1]>=0
        assert row['deployment']==('negative' if not points else 'success' if clear else 'inconclusive')
    print('Confirmed all paired circular intervals and deployment criteria.')


def audit(out,root):
    doc = load(out/'verified.json')
    cfg = load(out/'setup.json')
    assert doc==load(out/'scores.json') and doc['setup']==digest(out/'setup.json')
    assert all(row['value']==0 for row in cfg['observations'])
    detector = frozen(root)
    text = stream(out,root,cfg)
    rng = np.random.default_rng(5841)
    phase = np.concatenate([rng.permutation(np.arange(384)) for _ in range(6)])
    eq(np.bincount(phase),np.full(384,6))
    rows = [verify(out,text,tag,phase,doc,detector) for tag in TRIPLE]
    intervals(doc,*rows)


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
