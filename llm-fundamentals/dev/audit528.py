"""F528. CPU replay of sources, ranking, actual answer scores and decisions."""
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
from audit257 import load,digest
import recsa_openpanel as src
from audit444 import walk

eq = np.testing.assert_array_equal


def source_check(out,panel,f257,cache,f441,f520,f522,root):
    rows = load(out/'rows.json')
    source = load(out/'source.json')
    cfg,seen,freq = src.origin(root,cache)
    assert all(v==source[k] for k,v in cfg.items())
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    text = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    lex,used,keys = src.sources(f441,f520,f522)
    src.check(panel,rows,text,lex,keys)
    assert len(rows)==416 and panel['ids'].shape==(416,2,16384)
    for name,h in cfg['shards'].items():
        docs = src.names.read((name,h))
        for i,r in enumerate(rows):
            if r['shard']!=name:
                continue
            t = docs[r['index']]
            assert r['doc']==src.names.canonical(t).hex()
            assert r['doc'] not in seen and r['template'] not in seen
            item, = [v for v in src.names.records(t) if v['template']==r['template']]
            meta,x,tgt = src.names.encoding(tok,t,item)
            assert list(meta['pair'])==r['pair'] and meta['gap']==r['gap']
            assert r['prefix']+x.shape[1]==1023+r['lead']
            assert r['pad']==370_000_000+16384*i
            cue = x.shape[1]-meta['gap']-1
            j = r['insert']
            assert j>=cue+25 and j<=x.shape[1]-32
            assert (cue<24)==r['early']==(i%2==0)
            assert r['prefix']+cue==panel['cue'][i]
            eq(tgt,panel['tgt'][i])
            for edit in range(2):
                pair = panel['ids'][i,edit]
                start = r['prefix']
                eq(pair[:start-1],text[r['pad']:r['pad']+start-1])
                assert pair[start-1]==2311 and pair[-1]==0
                eq(pair[start:start+j],x[edit,:j])
                n = 15360-r['lead']
                p = start+r['pad']
                eq(pair[start+j:start+j+n],text[p:p+n])
                eq(pair[start+j+n:-1],x[edit,j:])
        del docs
    assert set(cfg['shards'])==set(r['shard'] for r in rows)
    recent = panel['ids'][:,0,-97:-1].copy()
    assert not src.corpus_matches(text,{'recent':recent},freq)['recent'].any()
    z = src.masked(recent[:,-32:],lex)
    assert not src.exact_overlap(text,lex,used,np.arange(-32,0),z).any()
    assert len(set(map(bytes,z)))==416
    print('F528 source alignment, edits and exposure checks passed',flush=True)


def tally(w):
    return [int(w.sum()),int(w[::2].sum()),int(w[1::2].sum())]


def strict(z):
    return (z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0])


def audit_ranks(v,y,s):
    p,cue = v['positions'],y['cue']
    b = v['borders']
    mask = p==np.repeat(cue,np.diff(b))
    eq(np.flatnonzero(mask),v['common'])
    outcome = {}
    for arm in ('Hard','Base'):
        k,h = v[arm+'_keys'],v[arm+'_queries']
        dot = v[arm+'_remote']
        for i,(l,r) in enumerate(zip(b,b[1:])):
            assert abs(k[l:r]@h[i]-dot[l:r]).max()<2.e-6
            top,work = walk(k[l:r],h[i],'Group',0)
            assert work==v[arm+'_work'][i]
            for route,ids in [('Group',top+l),('Full',np.arange(l,r))]:
                z = dot[ids].astype(float) if route=='Full' else k[ids].astype(float)@h[i]
                scalar = v['value'][ids]
                shifted = scalar[(np.arange(len(ids))-len(ids)//2)%len(ids)]
                for name,x in [('Raw',z/.07),('Key',z/.07+scalar),
                               ('Alone',scalar),('Displaced',z/.07+shifted)]:
                    predicted = ids[np.argsort(-x,kind='stable')[:8]]
                    eq(v[arm+route+name][i],predicted)
        for label in [x for x in s['search'] if x.startswith(arm)]:
            pos = p[v[label]]
            match = (pos>>3)==(cue[:,None]>>3)
            assert s['search'][label]==dict(hits=tally(match[:,0]),eight=tally(match.any(1)),
                                            exact=tally(pos[:,0]==cue))
            outcome[label] = match[:,0]
        z = h.astype(float)@k[mask].astype(float).T/.07
        extra = v['value'][mask]
        for tag,logits in [('Raw',z),('Key',z+extra),('Alone',np.broadcast_to(extra,z.shape))]:
            name = 'Common'+arm+tag
            eq(v[name],np.argsort(-logits,axis=1,kind='stable')[:,:8])
            good = v[name]==np.arange(384)[:,None]
            assert s['common'][name]==dict(first=tally(good[:,0]),eight=tally(good.any(1)))
        assert s['costs'][arm+'Group']==v[arm+'_work'].sum()
    assert s['costs']['scan']==len(p)
    return outcome


def live(v,y,s,expected):
    known = {}
    wins = {}
    for method,row in s['reading'].items():
        hit = strict(v[method+'_scores'])
        wins[method] = hit
        first = v[method+'_first']==y['tgt']
        want = dict(strict=tally(hit),first=tally(first),both=tally(first.all(1)))
        src,dst,idx = v[method+'_slots'].T
        eq(dst,y['q']-128)
        if method=='Age4':
            assert (idx==-1).all()
        else:
            pos = y['cue'] if method=='Oracle' else v['positions'][v[method][:,0]]
            eq(src,(pos//8)*8)
            assert np.all(pos<=y['q']-512)
            eq(idx<0,src>=(y['q']//128-4)*128)
        if method in expected:
            want.update(without_hit=tally(hit&~expected[method]),with_hit=tally(hit&expected[method]))
        assert row==want
        for i,a in enumerate(src):
            tag = (i,int(a) if idx[i]>=0 else -1)
            val = (v[method+'_scores'][i].tobytes(),v[method+'_first'][i].tobytes())
            assert known.setdefault(tag,val)==val
    assert len(known)==s['costs']['unique_reads']==v['unique']
    return wins


def changes(s,search,reader):
    sample = np.random.default_rng(5282).integers(192,size=(5000,192))
    for name,delta in s['change'].items():
        lookup = reader if name.endswith('Read') else search
        a = name.removesuffix('Read')
        x = (lookup[a+'Key'].astype(int)-lookup[a+'Raw']).reshape(192,2)
        for label,d in [('total',x.sum(1)),('early',x[:,0]),('later',x[:,1]),
                        ('difference',x[:,0]-x[:,1])]:
            eq(delta[label],[d.sum(),*np.quantile(d[sample].sum(1),[.025,.975])])
    for tag,metric in [('retrieval','HardFull'),('reader','HardFullRead')]:
        diff = s['change'][metric]
        a,b,_ = diff['total']
        verdict = 'negative' if a<12 or diff['later'][0]<0 else 'inconclusive' if b<=0 else 'success'
        assert s['decision'][tag]==verdict


def main(out,f257,cache,f228,f242,f441,f452,f514,f520,f522,f526,f435,root):
    s,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert s['raw']==digest(out/'outputs.npz') and cfg['source']==digest(out/'source.json')
    panel = dict(np.load(out/'panel.npz'))
    source_check(out,panel,f257,cache,f441,f520,f522,root)
    with np.load(out/'pilot.npz') as pilot:
        for arm in ('Oracle','Wrong'):
            eq(tally(strict(pilot[arm+'_scores'])),cfg['controls'][arm])
        eq(pilot['Oracle_slots'][:,0],panel['cue'][:32]//8*8)
        eq(pilot['Wrong_slots'][:,0],panel['cue'][:32]//8*8^64)
    y = {k:v[32:] for k,v in panel.items()}
    v = dict(np.load(out/'outputs.npz'))
    expected = audit_ranks(v,y,s)
    answers = live(v,y,s,expected)
    changes(s,expected,answers)
    print('F528 CPU audit passed',s['decision'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
