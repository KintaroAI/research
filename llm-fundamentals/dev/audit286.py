"""F286 CPU audit. Decode stored tables and bits independently of the writer."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import load,digest
from audit283 import trigrams

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00274-subword-keyrate.json'
SPLITS = {'hard':128,'random':512}
ARMS = ('Synopsis','Next')


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1.e-11)


def inputs(out,f257,f263,f278,f281,f284):
    cfg = load(out/'setup.json')
    info = load(out/'verified.json')
    assert info==load(out/'scores.json') and info['setup']==digest(out/'setup.json')
    plan = load(SPEC)
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==plan['plan_sha256']
    for g,a in zip(plan['input']+plan['control']+plan['measurement'],cfg['observations'],strict=True):
        assert g['group']==a['group'] and g['metric']==a['metric'] and a['count']>=g['min_count']
        assert g['op']=='==' and a['value']==g['limit']==0
    for module,sha in cfg['code'].items():
        assert digest(HERE/(module+'.py'))==sha
    for i,folder in zip((257,263,278,281,284),(f257,f263,f278,f281,f284),strict=True):
        assert digest(folder/'verified.json')==cfg['f'+str(i)]
    assert digest(f281/'pairs.npz')==load(f281/'verified.json')['raw']
    assert digest(f257/'pieces.json')==load(f257/'setup.json')['artifacts']['pieces.json']
    assert digest(f263/'Mean.pt')==load(f263/'verified.json')['updates']['Mean']['weights']
    for k in ('inputs.npz','labels.npz'):
        assert digest(f278/k)==load(f278/'verified.json')['raw'][k]
    ids = np.random.default_rng(2861).permutation(262144)[:32768]+4096
    with np.load(f281/'pairs.npz') as f:
        rows = [f[k][idx//256,idx%256] for k,idx in zip(('Passage','Next','Synopsis'),
                [ids[:16384],ids[16384:24576],ids[24576:]],strict=True)]
    assert [sha256(x).hexdigest() for x in (rows[0],np.vstack(rows[1:]))]==cfg['selected']
    assert len(set(map(bytes,rows[0])))==len(set(map(bytes,np.vstack(rows[1:]))))==16384
    prior = load(f284/'verified.json')
    for arm in ARMS:
        assert digest(f284/(arm+'.pt'))==prior['training'][arm]['weights']
        for split in ('val',*SPLITS):
            tag = arm+'-'+split
            assert digest(f284/(tag+'.npz'))==prior['raw'][tag]
    for name,sha in info['raw'].items():
        assert digest(out/name)==sha
    assert set(info['raw'])=={p.name for p in out.iterdir() if p.suffix in ('.f16','.f32','.f64','.u16','.bin')}
    return info,prior


def unit(x):
    r = np.sqrt((x*x).sum(1))
    assert np.isfinite(r).all() and r.min()>0
    return x/r[:,None]


def usage(x,rec):
    used,top,entropy = [],[],[]
    for field in x.T:
        _,counts = np.unique(field,return_counts=True)
        p = counts/len(x)
        used.append(len(p))
        top.append(p.max())
        entropy.append(-p@np.log2(p))
    close([np.mean(used),min(used),max(top),np.mean(entropy),min(entropy),used.count(1)],
          [rec[k] for k in ('mean_used','minimum_used','max_share','mean_bits','minimum_bits','constant')])


def spread(packet,x,rec):
    _,counts = np.unique(packet.view('V'+str(packet.shape[1])),return_counts=True)
    assert rec['n']==len(x) and rec['unique']==len(counts)
    v = (np.square(x).sum()/len(x))-np.square(x.mean(0)).sum()
    top = counts.max()/len(x)
    close([v,top],[rec['variance'],rec['top']])
    assert rec['collapsed']==(v<.001 or top>.05)
    return v>=.001 and top<=.05


def dictionary(out,arm,bits,x,record):
    """Rebuild all centroids from saved GPU assignments with a separate scatter sum."""
    m,d = bits//12,512//(bits//12)
    a = x.reshape(len(x),m,d).transpose(1,0,2)
    rng = np.random.default_rng(2863+m)
    c = np.stack([g[rng.choice(len(x),4096,replace=False)] for g in a])
    tables = {}
    for method in ('Sample','Fit'):
        path = out/f'{arm}-{method}{bits}-dict.f16'
        assert path.stat().st_size==4194304
        tables[method+str(bits)] = np.fromfile(path,dtype='<f2').reshape(m,4096,d)
    np.testing.assert_array_equal(tables['Sample'+str(bits)],c.astype('<f2'))
    trace = np.fromfile(out/f'{arm}-{bits}-assign.u16',dtype='<u2').reshape(8,m,len(x))
    assert trace.max()<4096
    for i,y in enumerate(trace):
        usage(y.T,record['occupancy'][i])
        total = 0.
        for j,indices in enumerate(y):
            total += np.square(a[j].astype(float)-c[j,indices]).sum()
            sums = np.zeros((4096,d),dtype='f8')
            np.add.at(sums,indices,a[j])
            seen = np.bincount(indices,minlength=4096)
            good = seen>0
            c[j,good] = sums[good]/seen[good,None]
        close(total/len(x),record['distortion'][i])
    np.testing.assert_array_equal(tables['Fit'+str(bits)],c.astype('<f2'))
    return tables


def decode(packet,x,book,projection):
    bits = np.unpackbits(packet,axis=1,bitorder='little')
    if book is None:
        np.testing.assert_array_equal(bits,(x@projection[:,:bits.shape[1]])>=0)
        return unit(bits.astype(float)-.5),bits
    ids = bits.reshape(len(x),-1,12) @ (1<<np.arange(12))
    rows = []
    for j,table in enumerate(book.astype(float)):
        vectors = x.reshape(len(x),len(book),-1)[:,j].copy()
        sq = np.square(table).sum(1)
        for start in range(0,len(x),256):
            sl = slice(start,start+256)
            distances = sq-2*(vectors[sl]@table.T)
            np.testing.assert_array_equal(ids[sl,j],distances.argmin(1))
        rows.append(table[ids[:,j]])
    return unit(np.hstack(rows)),ids


@lru_cache(maxsize=4)
def draws(n):
    return np.random.default_rng(2751).integers(n,size=(5000,n))


def estimate(rates,weight,record):
    used = weight>0
    count = weight[used]
    total = rates[used]*count
    sample = draws(len(count))
    distribution = total[sample].sum(1)/count[sample].sum(1)
    close(total.sum()/count.sum(),record['estimate'])
    close(np.quantile(distribution,[.025,.975]),record['ci95'])


def votes(sim,labels,records,baseline=None,agreements=None):
    t,r,exact = labels
    a = np.stack((t,t.argsort(1)),axis=1)
    b = np.stack((r,r.argsort(1)),axis=1)
    kept = np.stack([exact,np.take_along_axis(exact,a[:,1],axis=1)],axis=1)
    all_votes,stats = {},{}
    for k,record in records.items():
        y = np.stack([sim,sim.transpose(0,2,1)],axis=1)
        if k!='four':
            y[(np.arange(4)!=a[...,None])&(np.arange(4)!=b[...,None])] = -np.inf
        winners = y>=y.max(3,keepdims=True)-1e-9
        w = winners/winners.sum(3,keepdims=True)
        hits = np.take_along_axis(w,a[...,None],axis=3)[...,0]
        mask = kept if k=='exact_two' else np.ones_like(a,dtype=bool)
        counts = mask.sum((1,2))
        per = (hits*mask).sum((1,2))/np.maximum(counts,1)
        close(per,record['episodes'])
        np.testing.assert_array_equal(counts,record['counts'])
        assert record['strict']==(hits[mask]==1).sum() and record['ties']==(winners.sum(3)[mask]>1).sum()
        for i,key in enumerate(('forward','backward')):
            close(hits[:,i][mask[:,i]].mean(),record[key])
        estimate(per,counts,record)
        all_votes[k],stats[k] = w,(per,counts)
        if baseline is not None:
            overlap = 1-.5*np.abs(baseline[k]-w).sum(3)
            close(overlap[mask].mean(),agreements[k])
    return all_votes,stats


def costs(out,arm,key,width,table,rec):
    packet_n = lambda k:sum((out/f'{arm}-{key}-{s}-{k}.bin').stat().st_size for s in SPLITS)
    assert rec['bytes_per_key']==width
    assert rec['query_bytes']==packet_n('q')==rec['passage_bytes']==packet_n('p')==width*2560
    assert rec['centers']==(out/f'{arm}-centers.f64').stat().st_size==8192
    assert rec['dictionary']==table and rec['index']==table+packet_n('p')
    assert rec['million']==table+10**6*width
    assert rec['projection']==(width*8*512*4 if key.startswith('Sketch') else 0)
    n = rec['break_even']
    if width==1024:
        assert n is None
    else:
        assert table+n*width<n*1024 and table+(n-1)*width>=(n-1)*1024


def audit(out,f257,f263,f278,f281,f284):
    data,prior = inputs(out,f257,f263,f278,f281,f284)
    proj = np.fromfile(out/'Gaussian.f32',dtype='<f4').reshape(512,384)
    np.testing.assert_array_equal(proj,np.random.default_rng(2864).standard_normal(proj.shape).astype('f4'))
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    labels,lexical = {},{}
    with np.load(f278/'inputs.npz') as x,np.load(f278/'labels.npz') as y:
        for s in SPLITS:
            labels[s] = [y[s+'_'+k] for k in ('truth','rival','exact')]
            tri = trigrams(x[s+'_queries'],x[s+'_passages'],pieces)
            _,lexical[s] = votes(tri,labels[s],load(f278/'verified.json')['lexical'][s]['trigram'])
    passed = {}
    for arm in ARMS:
        records = data['views'][arm]
        means = np.fromfile(out/(arm+'-centers.f64'),dtype='<f8').reshape(2,512)
        with np.load(f284/(arm+'-val.npz')) as val:
            for i,k in enumerate('qp'):
                np.testing.assert_array_equal(means[i],val[k+'wire'].view('<f2').astype(float).mean(0))
        train = np.fromfile(out/(arm+'-train.bin'),dtype='<f2').reshape(32768,512).astype(float)
        train[:16384] -= means[1]
        train[16384:] -= means[0]
        x = unit(train).astype('f4')[np.random.default_rng(2862).permutation(32768)]
        books = {'Raw':None}
        for bits in (24,96,384):
            books.update(dictionary(out,arm,bits,x,data['training'][arm][str(bits)]))
            books['Sketch'+str(bits)] = None
        assert set(books)==set(records)==set(data['costs'])
        ok = {}
        for s,n in SPLITS.items():
            raw,base = {},{}
            results = {'trigram':lexical[s]}
            for key,book in books.items():
                rec = records[key][s]
                width = 1024 if key=='Raw' else int(''.join(i for i in key if i.isdigit()))//8
                if s=='hard':
                    costs(out,arm,key,width,book.nbytes if book is not None else 0,data['costs'][key])
                decoded,stable = [],[]
                for i,k in enumerate('qp'):
                    packet = np.fromfile(out/f'{arm}-{key}-{s}-{k}.bin',dtype='u1').reshape(n*4,width)
                    if key=='Raw':
                        with np.load(f284/f'{arm}-{s}.npz') as source:
                            np.testing.assert_array_equal(packet,source[k+'wire'])
                        z = packet.view('<f2').astype(float)
                        vector = raw[k] = unit(z-means[i])
                    else:
                        vector,c = decode(packet,raw[k],book,proj)
                        usage(c,rec['spread'][k]['occupancy'])
                        z = vector
                    stable.append(spread(packet,z,rec['spread'][k]))
                    decoded.append(vector.reshape(n,4,-1))
                sim = decoded[0]@decoded[1].transpose(0,2,1)
                close(sim,np.fromfile(out/f'{arm}-{key}-{s}.f64',dtype='<f8').reshape(n,4,4))
                if key=='Raw':
                    assert rec['score']==prior['views'][s][arm]['key']
                    base,_ = votes(sim,labels[s],rec['score'])
                    original = sim
                _,results[key] = votes(sim,labels[s],rec['score'],base,rec['agreement'])
                u,v = [a-a.mean((1,2),keepdims=True) for a in (original,sim)]
                den = np.linalg.norm(u)*np.linalg.norm(v)
                corr = np.vdot(u,v)/den if den else 0.
                close(corr,rec['correlation'])
                if s=='hard':
                    z = rec['score']['two']
                    ok[key] = all(stable) and min(z['forward'],z['backward'])>.5 and z['estimate']>.6
            for key,table in records.items():
                for ref,comparisons in table[s]['paired'].items():
                    for label,r in comparisons.items():
                        y,count = results[key][label]
                        control = ref + key[3:] if ref in ("Sample", "Sketch") else ref
                        v,c = results[control][label]
                        np.testing.assert_array_equal(c,count)
                        estimate(y-v,c,r)
        passed[arm] = []
        for bits in (24,96,384):
            name = 'Fit'+str(bits)
            checks = dict(useful=ok[name],raw=ok['Raw'])
            for s,metric in [('hard','two'),('random','four')]:
                r = records[name][s]
                checks[s+'_retained'] = r['paired']['Raw'][metric]['ci95'][0]>-.05
                checks[s+'_similar'] = r['correlation']>=.8
            assert checks==data['verdict'][arm]['checks'][name]
            if all(checks.values()):
                passed[arm].append(bits)
        assert passed[arm]==data['verdict'][arm]['passed']
        assert min(passed[arm],default=None)==data['verdict'][arm]['shortest']
    assert data['decision']==('success' if passed['Synopsis'] else 'negative')
    print('F286 CPU key audit passed',passed)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))
