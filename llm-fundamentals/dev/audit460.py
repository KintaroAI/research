"""F460. Recover new targets, old addresses, all layouts, costs and verdicts on CPU."""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

import numpy as np
import tokenizers

import audit311
import audit370
import audit416
import audit451
import audit455
from audit257 import load,digest
from audit329 import arrays
from recall_panel import BLANK
from story_corpus import BASE,canonical

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00448-subword-pageclose.json'
PIN = 'b773af60e5205df2da6fe299131c052b425a7023758c41d9136a4f8a91468805'
NAMES = ('Pages','Half','Cap','Catch','Static')
STOPS = (52,56,60,64)
eq = np.testing.assert_array_equal
near = audit451.near


def validate(out,root):
    src = root/'exp_00455/001_runfair'
    _,_,earlier,rule,_,model,_ = audit455.validate(src,root)
    setup = load(out/'setup.json')
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    assert digest(src/'verified.json')==setup['f455']==PIN
    assert setup['reset']==earlier['cost']['Log']['reset']==55716864
    assert digest(SPEC)==setup['spec_sha256'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    fixed = load(src/'setup.json')
    for k in ('rule','frozen','device'):
        assert setup[k]==fixed[k]
    a = setup['pilot']
    assert min(a['recent'],a['rotated'])-a['known']>=.02
    assert len(result['raw'])==52 and result['timing_sha']==digest(out/'timings.json')
    assert setup['sources']==digest(out/'endings.npz')
    for name,h in setup['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for name,h in result['raw'].items():
        assert digest(out/(name+'.npz'))==h
    return result,rule,model,setup['screen']


def origins(out,root,summary):
    p = root/'exp_00386/001_confirm'
    earlier = root/'exp_00376/001_width'
    f = root/'exp_00257/001_corpus'
    rows = load(p/'rows.json')
    data = arrays(out/'endings.npz')
    docs = [r['story'].strip() for r in load(BASE/'data48.json')]
    reserve = {r['doc'] for x in load(earlier/'rows.json').values() for r in x}
    other = {canonical(docs[r['index']]).hex() for group in rows.values() for r in group}
    assert len(other)==len(reserve)==27008 and reserve.isdisjoint(other)
    tok = tokenizers.Tokenizer.from_file(str(f/'tokenizer.json'))
    old = arrays(p/'panel.npz')
    eq(old['active'][256:,:128][~np.isin(np.arange(3840),data['selected'])],
       data['table'][:3840][~np.isin(np.arange(3840),data['selected'])])
    tok_ids = lambda r: tok.encode(docs[r['index']],add_special_tokens=False).ids
    for j,r in enumerate(rows['fill'][256:]):
        words = tok_ids(r)
        a = max(1,r['offset']-64)
        eq(data['table'][3840+j],words[a:a+128])
    selected = data['selected']
    n = len(selected)
    assert n in (1792,1920) and (selected<1920).sum()==n//2
    assert len(data['pilot_rows'])==96 and (data['pilot_rows']<256).all()
    old_obs = np.vstack([old['active'],arrays(earlier/'panel.npz')['active']])
    ends = np.concatenate((data['pilot'],data['obs']))
    prior = np.r_[data['pilot_rows'],selected+256]
    starts = np.r_[data['pilot_offset'],data['offset']]
    pieces = [bytes.fromhex(x) for x in load(f/'pieces.json')]
    assert len(np.unique(prior))==len(ends)
    assert set(map(bytes,ends[:,320:])).isdisjoint(map(bytes,old_obs[:,256:]))
    assert set(map(bytes,ends[:,224:320])).isdisjoint(map(bytes,old_obs[:,160:256]))
    whole = []
    for j,y,s in zip(prior,ends,starts,strict=True):
        r = rows['active'][j]
        words = tok_ids(r)
        assert len(words)>=354 and len(words)==s+352 and len(words)-32>=r['offset']+288
        eq(y,words[-352:])
        eq(words[r['offset']:r['offset']+288],old['active'][j])
        whole.append(len(words)-128>=r['offset']+288)
        assert not BLANK.search(b''.join(pieces[k] for k in y))
    eq(whole[96:],data['new'])
    assert data['new'].sum()==summary['wholly']>=500
    eq(data['table'][selected],data['obs'][:,:128])
    frozen = arrays(p/'bank.npz')
    eq(frozen['bank'],data['bank'])
    for j,b in enumerate(frozen['query']):
        eq(b[np.isin(b,selected)],data['query'][j])
    # Independent end-pair filter instead of the runner's rare interior
    # anchor. Match full windows against F257 at each width.
    train = np.memmap(f/'train.bin',mode='r',dtype='<u2')
    for x in (np.vstack([ends[:,:64],ends[:,64:128]]),ends[:,224:320],ends[:,224:],ends[:,320:]):
        assert not audit311.overlap(train,x).any()
    for y in (ends[:,:128],ends[:,64:128],ends[:,224:320],ends[:,320:]):
        assert len(set(map(bytes,y)))==len(y)
    print('Confirmed disjoint origins, new positions, chronological payloads and training filters',flush=True)
    return data


def groups(name,wave):
    if name in ('Static','Catch'):
        return [wave*384] if name=='Static' else audit455.front(name,wave)
    choices = {'Pages':(16,1),'Half':(16,8,1),'Cap':(32,16,8,1)}
    spans = []
    for k in choices[name]:
        spans.extend([384*k]*(wave//k))
        wave %= k
    return spans


def audit_work(kind,ledger,report):
    if kind=='Static':
        assert ledger.shape==(1,11)
        n = 24576
        eq(ledger[0],[1,0,n,8191,n*13,n*91,0,16383,0,0,n])
        assert report['once']==n*91
    else:
        if kind=='Catch':
            scope = set(range(1,7))
        else:
            scope = {'Pages':{4},'Half':{3,4},'Cap':{3,4,5}}[kind]
        def counts(wave):
            return [wave//(1<<j)-int(kind=='Catch' and wave==(1<<j)) for j in range(1,7)]
        assert ledger.shape==(64,11)
        for wave,actual in enumerate(ledger,1):
            delta = np.array(counts(wave))-counts(wave-1)
            levels = [j for j in scope if delta[j-1]]
            sizes = [384]+[384<<j for j in levels]
            part = sum(m*((m//3).bit_length()-1) for m in sizes)
            front = audit455.front('Catch' if kind=='Catch' else 'Pages',wave)
            above = sum(-(-wave//(1<<j)) for j in range(1,(wave-1).bit_length()+1))
            links = above-sum(m//384-1 for m in front)+delta.sum()-len(levels)
            reset = sum(m*7*((m//3).bit_length()-1) for m in front)
            eq(actual,[len(sizes),delta.sum(),sum(sizes),sum(m//3-1 for m in sizes),
                       part,7*part,0,sum(2*m//3-1 for m in sizes),links,reset,max(sizes)])
    counts = ledger.sum(0)
    for i,k in enumerate(('published','rebuilt','remapped','splits','split_rows',
                           'projected','align','summaries','bridge')):
        assert counts[i]==report[k]
    assert report['sort_groups']==6*counts[3] and report['sort_elements']==6*counts[4]
    assert report['dots']==counts[5] and report['worst']==ledger[:,5].max()
    assert report['max_remap']==ledger[:,2].max() and report['largest']==ledger[:,10].max()
    baseline = sum(7*m*((m//3).bit_length()-1) for n in range(1,65) for m in audit451.blocks(n))
    assert report['reference']==baseline


def timing(out,x):
    runs = load(out/'timings.json')
    def span(a):
        y = sorted(a)
        assert len(y)==6 and y[0]>0
        return [y[0],(y[2]+y[3])/2,y[-1]]
    for k in NAMES:
        detail = [r[k] for bank in runs for r in bank]
        build = np.asarray([v['build'] for v in detail])
        assert build.shape==(6,1 if k=='Static' else 64)
        near(x[k]['total'],span(build.sum(1)+[v['initial'] for v in detail]))
        near(x[k]['peak'],span(build.max(1)))
        for wave in (64,) if k=='Static' else STOPS:
            near(x[k]['queries'][str(wave)],span(v['query'][str(wave)] for v in detail))


def bank(out,x,data,rule,model,b):
    tag = f'b{b}-'
    mapping = {i:k for k,i in enumerate(data['selected'])}
    ask = np.array([mapping[i] for i in data['query'][b]])
    slots = {i:k for k,i in enumerate(data['bank'][b])}
    y = np.array([slots.get(i,-1) for i in data['query'][b]])
    text = data['table'][data['bank'][b]]
    source = data['obs'][ask]
    eq(source[y>=0,:128],text[y[y>=0]])
    assert set(map(bytes,text[:,64:])).isdisjoint(map(bytes,source[y<0,64:128]))
    packet = arrays(out/(tag+'keys.npz'))
    a = audit370.compare_key(model,text[:,:64],packet['earlier'])
    c = audit370.compare_key(model,text[:,64:],packet['anchor'])
    raw = packet['key']
    eq(raw,(a+c).astype('f2'))
    q = audit370.compare_key(model,source[:,224:320],packet['v'])
    vectors = audit416.unit(raw)
    @lru_cache(None)
    def grouped(start,n):
        return start+audit451.layouts(vectors[start:start+n])(n,'Static')
    work = arrays(out/(tag+'work.npz'))
    for name in NAMES:
        audit_work(name,work[name],x['work'][name])
    refs = arrays(out/(tag+'references.npz'))
    steps = {}
    for wave in STOPS:
        head = tag+str(wave)+'-'
        n = wave*384
        views = dict(**refs,**arrays(out/(head+'read.npz')))
        rows = dict(asked=ask,source=y,recent=refs['recent'].mean(1),located=refs['located'].mean(1))
        for name in NAMES if wave==64 else NAMES[:-1]:
            runs = groups(name,wave)
            order = np.vstack([grouped(s,m) for s,m in audit455.starts(runs)])
            state = arrays(out/(head+name+'.npz'))
            eq(order,state['order'])
            levels = audit451.layers(vectors,order)
            eq(np.vstack(levels),state['summary'])
            path,seen,final = audit451.route(raw,q,order,levels,n)
            assert hashlib.sha256(np.ascontiguousarray(path)).hexdigest()==state['path'].item()
            eq(seen,state['visited'])
            eq(final,state['final'])
            assert x[str(wave)]['dots']==path.shape[1]+seen.shape[1] and x[str(wave)]['positions']==1302
            state['24576-visited'] = seen
            audit451.read(rows,rule,state,views,name,y)
            rows[name+'-slots'] = (seen>=n-1536).sum(1)
        matches = [('Pages','Half')] if wave in (52,64) else []
        if wave in (56,64):
            matches.append(('Cap','Catch'))
        for i,j in matches:
            for k in ('-full','-mix'):
                eq(views[i+k],views[j+k])
        steps[wave] = rows
        print('CPU recomputed layouts, search, pricing, work and predictions',b,wave,flush=True)
    return steps


def check_stats(row,t,mask,k):
    assert row['n']==mask.sum()
    for j,label in enumerate(('present','missing')):
        near(row[label],t[k][j,mask].mean())
    for label,field in [('final','covered'),('reached','reached'),('winner','won')]:
        assert row[label]==t[k+'-'+field][0,mask].sum()
    diff = t[k+'-covered'][0,mask].astype(int)-t['Pages-covered'][0,mask]
    assert row['gained']==(diff>0).sum() and row['lost']==(diff<0).sum()


def sampler(size,seed):
    draw = np.random.default_rng(seed).integers(size,size=(5000,size))
    def ci(record,arr):
        population = np.concatenate([arr[ix].mean(1) for ix in np.split(draw,20)])
        near(record,[arr.mean(),*np.quantile(population,[.025,.975])])
    return ci


def compare(ci,z,t,k,base,take):
    for label,key in [('present',0),('missing',1)]:
        ci(z[label],t[k][key,take])
    for label,key in [('delta',0),('relative',1)]:
        ci(z[label],t[k][key,take]-t[base][key,take])
    ci(z['coverage'],t[k+'-covered'][0,take].astype(int)-t[base+'-covered'][0,take])


def check_pairs(out,data,x,banks,wave):
    table = arrays(out/f'paired{wave}.npz')
    prior = {k:np.r_[banks[0][wave][k],banks[1][wave][k]] for k in banks[0][wave]}
    src = prior['source']
    eligible = np.sort(prior['asked'][(src>=0)&(src<wave*384)])
    for i,condition in enumerate((src>=0,src<0)):
        rows = np.flatnonzero(condition & np.isin(prior['asked'],eligible))
        ix = rows[np.argsort(prior['asked'][rows])]
        eq(prior['asked'][ix],eligible)
        for k,values in prior.items():
            near(table[k][i],values[ix])
        eq(table['whole'][i],data['new'][eligible])
    loc = table['source'][0]
    region = loc>=48*384
    groups = dict(all=np.ones(len(loc),bool),first=region&(loc<52*384),latest=loc>=(wave-4)*384,
                  whole=table['whole'][0],previous=~region,affected=region&(loc<56*384))
    assert groups['latest'].sum()>=60
    report = x[str(wave)]
    ci = sampler(len(loc),4600+wave)
    for k,detail in report['arms'].items():
        for label,mask in groups.items():
            check_stats(detail[label],table,mask,k)
        slots = table[k+'-slots']
        near(detail['exposure'],slots.mean())
        assert detail['empty']==(slots==0).sum()
        compare(ci,detail['stats'],table,k,'Pages',groups['all'])
    if wave==56:
        assert groups['affected'].sum()>=180
        r = report['local']
        compare(ci,r['all'],table,'Half','Pages',groups['all'])
        for label,group,seed in (('affected','affected',4657),('earlier','previous',4658)):
            pick = groups[group]
            compare(sampler(pick.sum(),seed),r[label],table,'Half','Pages',pick)
        a,b,c = r['affected'],r['earlier'],r['all']
        point = a['delta'][0]>0 and a['coverage'][0]>=.05 and b['coverage'][0]>=-.02
        clear = min(a['delta'][1],a['coverage'][1])>0 and b['coverage'][1]>=-.05
        point &= min(c['missing'][0],c['relative'][0])>-.001
        clear &= min(c['missing'][1],c['relative'][1])>-.001
        state = 'negative' if not point else 'success' if clear else 'inconclusive'
        assert r['verdict']==x['local']==state
    if wave==64:
        r = report['transfer']
        compare(ci,r,table,'Cap','Static',groups['all'])
        ci(r['static'],table['Static'][0])
        for label,frac in (('keep90',.9),('keep95',.95)):
            ci(r[label],table['Cap'][0]-frac*table['Static'][0])
        base = r['static'][0]>=.01 and r['static'][1]>0
        expense = x['work']['Cap']
        cheap = expense['dots']<x['work']['Catch']['dots'] and expense['dots']<=expense['reference']/4
        assert r['qualified']==base and r['cheap']==cheap
        point = (r['keep95'][0]>=0 and r['coverage'][0]>=-.02 and cheap and
                 min(r['relative'][0],r['missing'][0])>-.001)
        clear = (r['keep90'][1]>=0 and r['coverage'][1]>=-.05 and
                 min(r['relative'][1],r['missing'][1])>-.001)
        state = 'negative' if not point else 'success' if clear else 'inconclusive'
        assert r['verdict']==x['transfer']==(state if base else 'inconclusive')
    print('CPU paired intervals and guards matched',wave,flush=True)


def main(out,root):
    x,rule,model,summary = validate(out,root)
    data = origins(out,root,summary)
    timing(out,x['timing'])
    banks = [bank(out,x,data,rule,model,b) for b in (0,1)]
    for wave in STOPS:
        check_pairs(out,data,x,banks,wave)
    print('CPU decisions',x['local'],x['transfer'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
