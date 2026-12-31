"""F589. Rebuild eligible period cuts and all predictions from original shard 43."""
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np
from tokenizers import Tokenizer
from story_corpus import BASE

from audit257 import digest,load
from audit569 import near,eq
from audit574 import TRIPLE
from audit584_model import frozen,ticks,NEW,OLD
from audit564 import price
from audit569 import independent
from audit574 import joint,posterior


def verify(out,text,tag,phase,doc,model,center,width):
    filename = out/(tag+'.npz')
    assert digest(filename)==doc['files'][tag]
    with np.load(filename) as src:
        f = dict(src)
    eq(f['center'],center)
    eq(f['width'],width)
    decisions = reconstruct(f,text,tag,phase,model,center,width)
    def cut(x):
        return np.stack([line[j:j+128] for line,j in zip(x,phase,strict=True)])
    anchor = cut(f['Anchor'])
    rows = dict(Anchor=anchor.mean(1))
    start = np.clip(f['address']//8*8-60,0,15616)
    origin = (15873+phase-4096-width)[:,None]
    t = 32*np.arange(16)-phase[:,None]
    contact = (start<origin+width[:,None])&(start+128>origin)&(t>=0)&(t<128)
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
    shard = BASE/'data43.json'
    assert digest(shard)=='e51ad414839354bcf547f72fc9661918e2479ec8d4b9a690e53ff79e6d1a75ec'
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
    assert np.all(text<10000) and len(text)>=65536+800*512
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
        if len(seen)==32000:
            break
    assert len(seen)==32000 and pos==len(text)
    print('Verified all 32,000 source stories, subword IDs and separating tokens.',flush=True)
    return text,pieces


def intervals(doc,a,b,c):
    indices = np.random.default_rng(5792).integers(768,size=(5000,12),dtype='i4')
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



def boundaries(text,pieces):
    """Enumerate punctuation boundaries once, then group by candidate window."""
    ending = np.asarray([piece[-1:]==b'.' for piece in pieces])
    def capital(word):
        clean = word.lstrip()
        return len(clean)<len(word) and b'A'<=clean[:1]<=b'Z'
    following = np.asarray(list(map(capital,pieces)))
    eligible = np.flatnonzero(ending[text[:-1]]&following[text[1:]])+1
    rng = np.random.default_rng(5881)
    chosen = []
    for center in range(65536,len(text)-511,512):
        proposed = int(rng.integers(384))
        i,j = np.searchsorted(eligible,[center,center+384])
        options = []
        for position in eligible[i:j]:
            if np.any(text[position-96:position+128]==2311):
                continue
            p = int(position-center)
            for w in range(96,161):
                if pieces[text[position-w-1]][-1:]==b'.' and not np.any(text[position-w:position]==2311):
                    options.append((abs(p-proposed),p,abs(w-128),w))
        if options:
            _,phase,_,width = min(options)
            chosen.append((center,phase,width))
        if len(chosen)==800:
            break
    assert len(chosen)==800
    report = np.asarray(chosen[32:],dtype=np.int64)
    centers,phases,widths = report.T
    assert np.all(np.diff(centers+phases)>=128)
    assert np.all(np.bincount(phases//96,minlength=4)>0)
    print('Rebuilt all 32 pilot and 768 reporting cuts, including skipped candidates.',flush=True)
    assert np.count_nonzero(text==2311)==31999
    return centers,phases,widths


def material(text,tag,phase,centers,widths,distances):
    """Rebuild each row with its own cut and source span, without a rolling index."""
    rows = []
    for start,p,w,dist in zip(centers,phase,widths,distances,strict=True):
        begin = start-15873
        cut = start+p
        stop = start+512
        a = cut-w
        b = a-4096
        source = text[a:cut]
        assert 2311 not in text[a:cut+128]
        missing = text[begin-w-dist:begin-dist]
        assert np.any(source!=missing)
        if tag=='Intact':
            row = text[begin:stop]
        else:
            earlier = source if tag=='Interrupted' else missing
            row = np.concatenate((text[begin-dist:b-dist],earlier,text[b-dist:a-dist],text[cut:stop]))
            eq(row[b-begin:b-begin+w],earlier)
            eq(row[cut-begin-4096:cut-begin],text[b-dist:a-dist])
        eq(row[15873+p:16001+p],text[cut:cut+128])
        rows.append(row)
    result = np.stack(rows)
    assert result.shape==(768,16385)
    return result


def reconstruct(f,text,tag,phase,detector,centers,widths):
    eq(f['phase'],phase)
    eq(f['end'],512)
    x = material(text,tag,phase,centers,widths,f['distance'])
    # F564 reconstructs all model prices, visible histories and sampled tree locations.
    price(f,x,f['end'])
    for i,row in enumerate(x):
        padded = np.r_[np.full(530,65535,dtype='u2'),row]
        for key,hist in [('NearVotes',512),('FullVotes',16384)]:
            eq(f[key][i],independent(padded,16403,512,hist))
    anchor = posterior(f['Local512'].reshape(-1,512),f['NearVotes'])
    near(anchor,f['Anchor'])
    local = f['Local']
    proposed = joint(f['Local96'],f['Tree'],.5,32)[0]
    decisions = ticks(f,detector)
    for k,use in decisions.items():
        eq(use,f[k+'Calls'])
        active = np.where(use.reshape(-1,4).repeat(32,1),proposed,local)
        alt = joint(local,active,.125,128)[0].reshape(-1,512)
        cost = joint(anchor,posterior(alt,f['FullVotes']),.05,512)[0]
        near(cost,f[k],1.e-9)
    return decisions


def audit(out,root):
    doc = load(out/'verified.json')
    cfg = load(out/'setup.json')
    assert doc==load(out/'scores.json') and doc['setup']==digest(out/'setup.json')
    assert all(row['value']==0 for row in cfg['observations'])
    for module,h in cfg['code'].items():
        assert digest(Path(__file__).parent/(module+'.py'))==h
    detector = frozen(root)
    text,pieces = stream(out,root,cfg)
    center,phase,width = boundaries(text,pieces)
    for cut,w in zip(center+phase,width,strict=True):
        # Check both versions immediately before the returning token.
        for j in (cut-1,cut-w-1):
            assert pieces[text[j]].endswith(b'.')
        assert pieces[text[cut]][:1].isspace()
        assert b'A'<=pieces[text[cut]].lstrip()[:1]<=b'Z'
        assert 2311 not in text[cut-32:cut+32]
    expected=[]
    for c,p,w in zip(center,phase,width,strict=True):
        start=c+p-w
        u=start-1
        while text[u]!=2311:
            u-=1
        u-=1
        while not pieces[text[u]].endswith(b'.'):
            u-=1
        expected.append(start-u-1)
    assert min(expected)>0 and np.all(center>15873+width+expected)
    base=root/'exp_00588/001_wholejoin'
    old=load(base/'verified.json')
    assert old==load(base/'scores.json') and old['setup']==digest(base/'setup.json')
    assert digest(out/'stream.bin')==digest(base/'stream.bin')
    prior={}
    for tag in TRIPLE:
        file=base/(tag+'.npz')
        assert digest(file)==old['files'][tag]
        with np.load(file) as prev,np.load(out/(tag+'.npz')) as curr:
            eq(curr['distance'],expected)
            for name in ('phase','center','width'):
                eq(prev[name][:768],curr[name])
            if tag=='Intact':
                for k in ('Anchor','address','target',*NEW,*OLD):
                    eq(prev[k][:768],curr[k])
            prior[tag]={k:prev[k][np.arange(768)[:,None],phase[:,None]+np.arange(128)].mean(1)
                         for k in ('Never','Original','Detect','Peak','Total')}
    rows = [verify(out,text,tag,phase,doc,detector,center,width) for tag in TRIPLE]
    indices=np.random.default_rng(5792).integers(768,size=(5000,12),dtype='i4')
    for k in ('Original','Detect','Peak','Total'):
        def net(a,b):
            return a['Never']-a[k]-b['Never']+b[k]
        before=net(prior['Interrupted'],prior['Removed'])
        after=net(*rows[:2])
        x=after-before
        block=np.vstack([np.roll(x,-j) for j in range(64)]).mean(0)
        print('F588 paired',k,before.mean(),after.mean(),x.mean(),
              np.quantile(block[indices].mean(1),[.025,.975]),flush=True)
    print('Confirmed F588 matching IDs, intact prices, shift and same story source.',flush=True)
    intervals(doc,*rows)


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
