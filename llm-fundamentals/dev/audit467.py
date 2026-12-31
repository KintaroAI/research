"""F467. Recompute each variable-width descent and matched comparison on CPU."""
import hashlib
from pathlib import Path
import sys

import numpy as np

import audit370
import audit416
import audit443
import audit451
import audit455
import audit460
from audit257 import load,digest
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00455-subword-depthbudget.json'
PIN = '24d17a8ea1bc3333a4407f7eb4b3c57127f686c06664b44bc7ff988270c0277d'
NAMES = ('Even','Early','Late')
PANELS = ('F460','F455')
eq = np.testing.assert_array_equal
near = audit451.near


def validate(out,root):
    a,b = root/'exp_00460/001_pageclose',root/'exp_00455/001_runfair'
    _,rule,model,_ = audit460.validate(a,root)
    _,_,_,_,previous,_,fixed = audit455.validate(b,root)
    cfg = load(out/'setup.json')
    doc = load(out/'verified.json')
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    assert doc==load(out/'scores.json') and doc['setup']==digest(out/'setup.json')
    assert digest(a/'verified.json')==cfg['f460']==PIN and digest(b/'verified.json')==cfg['f455']
    old = load(a/'setup.json')
    for k in ('rule','device','pilot','frozen'):
        assert cfg[k]==old[k]
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    assert len(doc['raw'])==36 and digest(out/'timings.json')==doc['timing_sha']
    for name,h in doc['raw'].items():
        assert digest(out/(name+'.npz'))==h
    return doc,rule,model,fixed,dict(F460=a,F455=b),dict(F460=arrays(a/'endings.npz'),F455=previous)


def widths(name):
    a = dict(Even=64,Early=80,Late=48)[name]
    return [8192]*6+[a]*3+[128-a]*3+[64]


def descend(order,tree,q,raw,y,name):
    """Independent heap labels. Track true path membership directly."""
    valid = (y>=0)&(y<order.size)
    address = np.argsort(order.ravel())[np.where(valid,y,0)]//3
    live = np.ones((len(q),1),'<i4')
    lost = np.where(valid,14,0)
    path = []
    for d,(table,k) in enumerate(zip(tree,widths(name),strict=True),1):
        kids = np.repeat(2*live,2,axis=1)
        kids[:,1::2] += 1
        index = kids-2**d
        mask = index>=len(table)
        index[mask] = 0
        score = []
        for j in range(0,len(q),32):
            take = slice(j,j+32)
            score.append((q[take,None]*table[index[take]]).sum(-1))
        z = np.vstack(score)
        z[mask] = -np.inf
        winners = np.argsort(-z,kind='stable')[:,:min(k,len(table))]
        live = np.take_along_axis(kids,winners,axis=1)
        assert np.all(live-2**d<len(table))
        true_node = 2**d+address//(2**(13-d))
        lost[(lost==14)&(live!=true_node[:,None]).all(1)] = d
        kids[mask] = -1
        path.append(kids)
    visited = order[live-8192].reshape(len(q),192)
    eq(lost==14,(visited==y[:,None]).any(1))
    finalists = []
    for start in range(0,len(q),16):
        take = slice(start,start+16)
        ids = np.sort(visited[take])
        assert (np.diff(ids)>0).all()
        price = (q[take,None]*raw[ids]).sum(-1)
        pick = np.argsort(-price,kind='stable',axis=1)[:,:2]
        finalists.append(np.take_along_axis(ids,pick,axis=1))
    return np.hstack(path),visited,np.vstack(finalists),lost


def ranked(raw,q,y,n):
    keys = raw[:n].astype('f8')
    addr = np.arange(n)
    rank = np.zeros(len(y),int)
    cost = np.zeros_like(rank)
    ok = np.flatnonzero((y>=0)&(y<n))
    for start in range(0,len(ok),32):
        ix = ok[start:start+32]
        rows = q[ix]
        reference = (rows*keys[y[ix]]).sum(-1)
        values = np.einsum('ik,jk->ij',rows,keys)
        for j,s in enumerate(ix):
            same = np.abs(values[j]-reference[j])<1e-10
            cost[s] = int(same.sum())+1
            values[j,same] = (keys[same]*rows[j]).sum(1)
            rank[s] = 1+int((values[j]>reference[j]).sum())+int(
                ((values[j]==reference[j])&(addr<y[s])).sum())
    return rank,cost


def bank(out,p,src,fixed,data,b,model,rule):
    if p=='F460':
        mapping = {v:k for k,v in enumerate(data['selected'])}
        ids = np.array([mapping[k] for k in data['query'][b]])
        loc = {k:j for j,k in enumerate(data['bank'][b])}
        y = np.array([loc.get(k,-1) for k in data['query'][b]])
        text = data['table'][data['bank'][b]]
        words = data['obs'][ids,224:320]
        packet = arrays(src/f'b{b}-keys.npz')
        earlier = packet['earlier']
    else:
        text,words,ids,y = audit443.source(data,96,b)
        packet = arrays(fixed/f'g96-b{b}-route.npz')
        earlier = packet['prior']
    a = audit370.compare_key(model,text[:,:64],earlier)
    z = audit370.compare_key(model,text[:,64:],packet['anchor'])
    raw = packet['key']
    eq(raw,(a+z).astype('f2'))
    q = audit370.compare_key(model,words,packet['v'])
    tag = p+f'-b{b}-'
    previous = 'Cap' if p=='F460' else 'Catch'
    result = {}
    for wave in (56,64):
        n = wave*384
        file = str(wave if p=='F460' else n)
        pref = f'b{b}-'+file+'-'
        anchor = arrays(src/(pref+previous+'.npz'))
        if p=='F455':
            anchor.update(arrays(src/(pref+'Catch-index.npz')))
        order = anchor['order']
        levels = audit451.layers(audit416.unit(raw),order)
        eq(np.vstack(levels),anchor['summary'])
        cost = arrays(out/(tag+str(wave)+'-read.npz'))
        known = arrays(src/(pref+'read.npz'))
        if p=='F460':
            known.update(arrays(src/f'b{b}-references.npz'))
        for key in ('recent','located','Even-full','Even-mix'):
            eq(cost[key],known[key.replace('Even',previous)])
        rows = dict(asked=ids,source=y,recent=cost['recent'].mean(1),located=cost['located'].mean(1))
        rows['rank'],rows['checks'] = ranked(raw,q,y,n)
        for name in NAMES:
            state = arrays(out/(tag+str(wave)+'-'+name+'.npz'))
            if name=='Even':
                for key,val in state.items():
                    eq(anchor[key],val)
            path,opened,final,lost = descend(order,levels,q,raw,y,name)
            assert path.shape[1]+192==(1184 if wave==56 else 1214)
            assert hashlib.sha256(np.ascontiguousarray(path)).hexdigest()==state['path'].item()
            eq(state['visited'],opened)
            eq(state['final'],final)
            state['24576-visited'] = opened
            audit451.read(rows,rule,state,cost,name,y)
            rows[name+'-lost'] = lost
            rows[name+'-slots'] = (opened>=n-1536).sum(1)
        result[wave] = rows
        print('Reconstructed ranks, routes, prices and mixtures',p,b,wave,flush=True)
    return result


def verify_counts(record,table,k,take):
    assert record['n']==take.sum()
    positive = table['rank'][0,take]<=2
    chosen = table[k+'-won'][0,take]
    final = table[k+'-covered'][0,take]
    assert record['covered']==final.sum() and record['chosen']==chosen.sum()
    assert record['reached']==table[k+'-reached'][0,take].sum()
    assert record['exact']==positive.sum()
    diff = positive.astype(int)-final
    assert record['missed']==(diff>0).sum() and record['promoted']==(diff<0).sum()
    delta = final.astype(int)-table['Even-covered'][0,take]
    assert record['gains']==(delta>0).sum() and record['losses']==(delta<0).sum()
    delta = chosen.astype(int)-table['Even-won'][0,take]
    assert record['wins']==(delta>0).sum() and record['displaced']==(delta<0).sum()
    near(record['present'],table[k][0,take].mean())
    near(record['missing'],table[k][1,take].mean())
    if k!='Static':
        drop = table[k+'-lost'][0,take]
        eq(record['depth'],[(drop==j).sum() for j in range(7,14)])
        eq(record['exact_depth'],[(drop[positive]==j).sum() for j in range(7,14)])


def work(wave,name,data):
    sizes = [int(np.ceil(wave*128/2**j)) for j in range(12,-1,-1)]
    keep = np.minimum(sizes,widths(name))
    eq(data['keep'],keep)
    items = np.r_[2,2*keep[:-1],192]
    eq(data['sort'],items)
    assert data['positions']==1302 and data['dots']==items.sum()==(1184 if wave==56 else 1214)
    near(data['sort_work'],(items*np.log2(items)).sum())


def check_static(row,table,name,ci):
    z = row['static']
    for pct in (90,95):
        ci(z['keep'+str(pct)],table[name][0]-pct/100*table['Static'][0])
    ci(z['static'],table['Static'][0])
    qualified = z['static'][0]>=.01 and z['static'][1]>0
    assert qualified==z['qualified']
    point = z['keep95'][0]>=0 and z['coverage'][0]>=-.02 and min(z['missing'][0],z['relative'][0])>-.001
    clear = z['keep90'][1]>=0 and z['coverage'][1]>=-.05 and min(z['missing'][1],z['relative'][1])>-.001
    verdict = 'inconclusive' if not qualified else 'negative' if not point else 'success' if clear else 'inconclusive'
    assert verdict==z['verdict']


def check(table,banks,orig,panel,wave,report,padded):
    src = np.r_[banks[0]['source'],banks[1]['source']]
    ids = np.r_[banks[0]['asked'],banks[1]['asked']]
    wanted = np.sort(ids[(src>=0)&(src<wave*384)])
    for j,flag in enumerate((src>=0,src<0)):
        q = np.flatnonzero(flag&np.isin(ids,wanted))
        rows = q[np.argsort(ids[q])]
        eq(ids[rows],wanted)
        for k in banks[0]:
            near(table[k][j],np.r_[banks[0][k],banks[1][k]][rows])
    for k in ('asked','source','recent','located'):
        eq(orig[k],table[k])
    for k in table:
        if k.startswith('Static'):
            eq(table[k],orig[k])
        if k.startswith('Even') and k!='Even-lost':
            eq(table[k],orig[k.replace('Even','Cap' if panel=='F460' else 'Catch')])
    assert report['padded']==padded and report['scans']==len(wanted)*wave*384+table['checks'].sum()
    all_rows = np.ones(len(wanted),bool)
    newest = table['source'][0]>=(wave-4)*384
    ci = audit460.sampler(len(wanted),wave+(4670 if panel=='F460' else 4770))
    for name in ((*NAMES,'Static') if wave==64 else NAMES):
        record = report['arms'][name]
        verify_counts(record['all'],table,name,all_rows)
        verify_counts(record['latest'],table,name,newest)
        audit460.compare(ci,record['even'],table,name,'Even',all_rows)
        if name!='Static':
            work(wave,name,record['cost'])
            if wave==64:
                audit460.compare(ci,record['static'],table,name,'Static',all_rows)
                check_static(record,table,name,ci)


def decisions(x):
    for name in NAMES[1:]:
        cases = [x[p]['64']['arms'][name]['even'] for p in PANELS]
        clear = cases[0]['delta'][1]>0
        point = all(z['delta'][0]>0 for z in cases)
        for z in cases:
            point &= z['coverage'][0]>=-.02 and min(z['missing'][0],z['relative'][0])>-.001
            clear &= z['coverage'][1]>=-.05 and min(z['missing'][1],z['relative'][1])>-.001
        flag = 'negative' if not point else 'success' if clear else 'inconclusive'
        assert x['decisions'][name]==flag


def main(out,root):
    x,rule,model,fixed,sources,panels = validate(out,root)
    times = load(out/'timings.json')
    for p in PANELS:
        src = sources[p]
        banks = [bank(out,p,src,fixed,panels[p],j,model,rule) for j in (0,1)]
        for wave in (56,64):
            file = str(wave if p=='F460' else wave*384)
            orig = arrays(src/f'paired{file}.npz')
            table = arrays(out/f'{p}-paired{wave}.npz')
            n = (1692 if wave==56 else 1920) if p=='F460' else (1211 if wave==56 else 1396)
            assert table['source'].shape==(2,n)
            assert (table['source'][0]>=(wave-4)*384).sum()>=60
            check(table,[b[wave] for b in banks],orig,p,wave,x[p][str(wave)],4096 if p=='F460' else 3072)
            for name in NAMES:
                values = sorted(z for b in times[p] for z in b[str(wave)][name])
                assert len(values)==6 and values[0]>0
                near(x['timing'][p][str(wave)][name],[values[0],sum(values[2:4])/2,values[-1]])
            print('Restored support, aggregate gains, limits and costs',p,wave,flush=True)
    decisions(x)
    print('Verified paired decisions',x['decisions'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
