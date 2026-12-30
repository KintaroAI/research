"""F288. Rebuild interventions from raw reference bytes only and recount on CPU."""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch
from audit257 import load,digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00276-subword-edits.json'
METHODS = ('Plain','Target','Direct','Inverse','Unrelated','Position','Swap','Analogy','Anti')
TRACE = ['Plain','t1','t2','t3','t4','t5','t6','t7','Direct']
N = 2560
IDX = np.arange(N)
TARGET = IDX^128
POS = 3+(IDX//64)%2
SWITCH = IDX^256
WORDS = ('dog cat puppy kitten boy girl man woman king queen prince princess '
         'father mother son daughter brother sister dad mom').split()


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)


def bindings(out,f257,f259,f263,f264):
    record,meta = load(out/'verified.json'),load(out/'setup.json')
    assert record==load(out/'scores.json') and record['setup']==digest(out/'setup.json')
    assert meta['spec_sha256']==digest(SPEC)
    plan = load(SPEC)
    assert plan['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for rule,o in zip(plan['input']+plan['control']+plan['measurement'],meta['observations'],strict=True):
        assert (rule['metric'],rule['group'])==(o['metric'],o['group'])
        assert rule['limit']==o['value']==0 and rule['min_count']<=o['count']
    for key,want in meta['code'].items():
        assert digest(HERE/(key+'.py'))==want
    for key,want in record['raw'].items():
        assert digest(out/(key+'.npz'))==want
    assert digest(f257/'verified.json')==meta['f257']
    assert digest(f257/'train.bin')==load(f257/'verified.json')['splits']['train']['sha']
    for key,value in load(f257/'setup.json')['artifacts'].items():
        assert digest(f257/key)==value
    for n,p in [(259,f259),(263,f263),(264,f264)]:
        prior = load(p/'verified.json')
        assert digest(p/'verified.json')==meta['f'+str(n)]
        for k in (['G4'] if n==264 else ['Mean','Vector']):
            label = k if n==264 else f'F{n}'+k
            assert digest(p/(k+'.npz'))==prior['updates'][k]['raw']
            assert digest(p/(k+'.pt'))==prior['updates'][k]['weights']
            evidence = meta['archive'][label]
            assert evidence['agreement']>=(.98 if n==264 else .99)
            assert evidence['accuracy']>=(.85 if n==264 else .95)
            assert 0<=evidence['packet_diffs']<=256
            close(evidence['agreement'],1-evidence['choice_diffs']/2048)
    return record,meta


def check_panel(out,f257):
    with np.load(out/'panel.npz') as f:
        ref,test = f['ref'],f['test']
        np.testing.assert_array_equal(f['labels'],list(np.ndindex(5,2,2,2,8,8)))
    names = ('Tim Tom Ben Sam Lily Sue Lucy Mia Max Bob Joe Alex Kate Jane Emma Kim').split()
    suffix = ['by the river,in the garden,at the park,near the tree,near the house,at the zoo,in the street,on the road',
              'near home,at school,one day,last night,this morning,near town,in town,at noon',
              'in the woods,at the beach,near the store,on the hill,in the forest,in the yard,on the farm,by the lake',
              'in school,outside today,yesterday morning,at home,that day,inside today,last week,near school']
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    for split,rows in enumerate((ref,test)):
        assert rows.dtype==np.uint16 and rows.shape==(N,8)
        np.testing.assert_array_equal(rows!=rows[TARGET],np.arange(8)==POS[:,None])
        for i,ids in enumerate(rows):
            word,context = divmod(i,128)
            name = names[8*split+context%64//8]
            tail = suffix[2*split+context//64].split(',')[context%8]
            det = 'a' if word<12 else 'his' if context%64<32 else 'her'
            middle = ('own','dear')[split] if word>=12 else ('little','small')[split]
            prefix = ' '+name+(' found ' if split else ' saw ')+det
            if context>=64:
                prefix += ' '+middle
            phrase = prefix+' '+WORDS[word]+' '+tail+'.'
            assert tok.encode(phrase).ids==ids.tolist()
    assert len(set(map(bytes,np.vstack((ref,test)))))==2*N
    return ref,test


def matches(f257,ref,test):
    stream = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    want = set(map(bytes,np.vstack((ref,test))))
    table = np.zeros(65536,dtype=bool)
    table[np.r_[ref[:,0],test[:,0]]] = True
    n,seen = 1000000,set()
    for i in range(0,len(stream)-7,n):
        rows = np.lib.stride_tricks.sliding_window_view(stream[i:i+n+7],8)
        ids = rows[table[rows[:,0]]&(rows[:,-1]==test[0,-1])]
        seen.update(want.intersection(map(bytes,ids)))
    return dict(reference=len(seen.intersection(map(bytes,ref))),evaluation=len(seen.intersection(map(bytes,test))))


def integers(wire):
    assert wire.shape[1]==12
    pairs = wire.reshape(-1,4,3).astype('i8')
    a = pairs[:,:,0]+(pairs[:,:,1]%16)*256
    b = pairs[:,:,1]//16+pairs[:,:,2]*16
    return np.stack((a,b),axis=1)


def vectors(wire,table):
    assert wire.dtype==np.uint8 and wire.ndim==2
    if table is None:
        assert wire.shape[1]==1024
        return np.frombuffer(wire,dtype='<f2').astype(float).reshape(len(wire),512)
    ids = integers(wire)
    parts = [table[ids[:,:,g],g] for g in range(4)]
    return np.concatenate(parts,axis=-1).reshape(len(wire),512)/2


def meaning(ref):
    """Independently enumerate the 40 oriented shifts with bitwise row offsets."""
    rows = ref.reshape(40,64,512)
    delta = np.empty((40,512))
    control = np.empty_like(delta)
    for i in range(40):
        delta[i] = (rows[i^2]-rows[i]).mean(0)
        sign = -1 if i&2 else 1
        # Next and subsequent groups, same pair, always their first words.
        first = (((i&~2)+8)%40)
        gap = (rows[(first+8)%40]-rows[first]).mean(0)
        control[i] = sign*gap*(np.linalg.norm(delta[i])/np.linalg.norm(gap))
    position = delta[np.arange(40)^1]
    analogy = delta[np.arange(40)^4]
    return dict(Direct=delta,Inverse=-delta,Unrelated=control,Position=position,
                Swap=np.roll(position,256,axis=1),Analogy=analogy,Anti=-analogy)


def check_packet(expected,actual,table):
    if table is None:
        pair = expected.reshape(-1,2,256)
        pair = pair/np.sqrt((pair**2).sum(axis=-1,keepdims=True))
        np.testing.assert_array_equal(actual,pair.astype('<f2').view('u1').reshape(N,1024))
    else:
        # Exact dictionary ranking in FP64, one group at a time. The query norm
        # is common to all competing rows and can be omitted.
        targets = integers(actual).reshape(-1,4)
        x = expected.reshape(-1,4,64)
        for j in range(4):
            for k in range(0,len(x),256):
                block = x[k:k+256,j,:].T
                winner = np.argmax(table[:,j,:]@block,axis=0)
                np.testing.assert_array_equal(targets[k:k+256,j],winner)


def check_packets(raw,f264,discrete,trace,result):
    assert raw['source'].shape[0]==N*2
    table = None
    if discrete:
        state = torch.load(f264/'G4.pt',weights_only=True,map_location='cpu')
        x = state['base.table.weight'].numpy()[10002:].astype(float).reshape(4096,4,64)
        table = raw['dictionary']
        close(table,x/np.sqrt((x*x).sum(axis=2,keepdims=True)))
    ref,x = np.split(vectors(raw['source'],table),2)
    ops = meaning(ref)
    close(raw['delta'].reshape(40,512),ops['Direct'])
    close(raw['other'].reshape(40,512),ops['Unrelated'])
    np.testing.assert_array_equal(raw['source'][N:],raw['Plain_wire'])
    np.testing.assert_array_equal(raw['Plain_wire'][TARGET],raw['Target_wire'])
    np.testing.assert_array_equal(raw['Plain'][TARGET],raw['Target'])
    truth = x[TARGET]-x
    norms = np.linalg.norm(truth,axis=1)
    close(result['alignment']['actual_norm'],norms.mean())
    assert int(np.sum(norms==0))==result['alignment']['coincident']
    for method,v in ops.items():
        effect = v[IDX//64]
        check_packet(x+effect,raw[method+'_wire'],table)
        stats = result['alignment']['directions'][method]
        size = np.linalg.norm(effect,axis=1)
        cosine = (effect*truth).sum(1)/np.maximum(size*norms,1e-30)
        close(stats['norm'],size.mean())
        close(stats['cosine'],cosine.mean())
        close(stats['by_group'],cosine.reshape(5,-1).mean(1))
        close(stats['by_position'],[cosine[POS==k].mean() for k in (3,4)])
    if trace:
        for i,step in enumerate(TRACE[1:-1],1):
            check_packet(x+ops['Direct'][IDX//64]*(i/8),raw[step+'_wire'],table)


def groups(rows,saved):
    close(rows.mean(),saved['estimate'])
    close(saved['group'],[rows[IDX//512==k].mean() for k in range(5)])
    close(saved['names'],[rows[(IDX//8)%8==k].mean() for k in range(8)])
    close(saved['orientation'],[rows[(IDX//128)%2==k].mean() for k in range(2)])
    close(saved['position'],[rows[POS==k].mean() for k in (3,4)])
    close(np.asarray(saved['pair_by_position']).reshape(-1),rows.reshape(40,64).mean(1))


def baseline(true,read,fields):
    ok = true==read
    groups(np.all(ok,axis=1),fields['exact'])
    groups(ok[IDX,POS],fields['noun'])
    close(ok.mean(),fields['tokens'])
    return all(ok[POS==p].all(1).mean()>=.90 and ok[POS==p,p].mean()>=.95 for p in (3,4))


def resample():
    rng = np.random.default_rng(2881)
    def sample(n):
        return np.stack([np.bincount(row,minlength=n) for row in rng.choice(n,size=(5000,n))])
    groups,names,tails = sample(5),sample(8),sample(8)
    return (groups[:,:,None,None]*names[:,None,:,None]*tails[:,None,None,:]).reshape(5000,320)


def interval(values,weights,saved):
    grid = values.reshape(5,8,64).sum(axis=1)
    rates = (weights@grid.ravel())/N
    close(values.mean(),saved['estimate'])
    close(np.percentile(rates,[2.5,97.5]),saved['ci95'])
    return float(rates.mean()),saved['ci95'][0]


def outcomes(ref,test,raw,weights,record,discrete,trace):
    qualified = baseline(ref,raw['reference'],record['reference'])
    qualified &= baseline(test,raw['Plain'],record['evaluation'])
    assert qualified==record['qualified']
    true = test[TARGET]
    unchanged = test[IDX,POS]
    alternate = test[SWITCH,POS]
    fields = ['exact','noun','surround','source','changed','direction_dest']
    methods = [*METHODS,*(TRACE[1:-1] if trace else [])]
    assert set(methods)==set(record['scores'])
    exact = {}
    for name in methods:
        pred = raw[name]
        assert pred.shape==(N,8) and pred.dtype==np.uint16 and pred.max()<10000
        entry = record['scores'][name]
        ok = pred==true
        noun = pred[IDX,POS]
        good = ok[IDX,POS]
        same = noun==unchanged
        preserved = (ok.sum(1)-good)==7
        expected = true[IDX,POS]
        if name in ('Plain','Inverse'):
            expected = unchanged
        if name=='Anti':
            expected = alternate
        if name=='Analogy':
            expected = alternate[TARGET]
        if name=='Unrelated':
            g = (IDX//512+2-IDX//128%2)%5
            idx = g*512+(IDX%512//256)*256+IDX%128
            expected = test[idx,POS]
        checks = (ok.all(1),good,preserved,same,~same,noun==expected)
        for k,v in zip(fields,checks,strict=True):
            groups(v,entry[k])
        close(ok.mean(axis=0),entry['per_token'])
        close(ok[IDX,7-POS].mean(),entry['other_position'])
        close(np.isin(pred[:,0],ref[:,0]).mean(),entry['copied_name'])
        close((pred[:,1]==ref[0,1]).mean(),entry['copied_verb'])
        close((noun!=raw['Plain'][IDX,POS]).mean(),entry['changed_from_read'])
        damage = (raw['Plain']==test)&(pred!=test)
        damage[IDX,POS] = False
        close(damage.any(axis=1).mean(),entry['new_damage'])
        exact[name] = ok.all(1).astype(float)
        interval(exact[name],weights,entry['interval'])
        if discrete:
            changes = integers(raw[name+'_wire'])!=integers(raw['Plain_wire'])
            close(changes.mean(),entry['turnover']['changed_fraction'])
            close(changes.mean(axis=0),entry['turnover']['fields'])
            close((changes.sum(axis=(1,2))==0).mean(),entry['turnover']['no_change'])
    if trace:
        for k in fields[:4]:
            close(record['trace'][k],[record['scores'][p][k]['estimate'] for p in TRACE])
    passed = qualified and exact['Direct'].mean()>=.75
    for k in ('Plain','Inverse','Unrelated','Position','Swap'):
        diff = exact['Direct']-exact[k]
        _,lower = interval(diff,weights,record['direct_minus'][k])
        if k not in ('Position','Swap'):
            passed &= diff.mean()>=.25 and lower>0
    assert record['direct_pass']==passed
    diff = exact['Analogy']-exact['Anti']
    _,lower = interval(diff,weights,record['analogy_minus_anti'])
    assert record['analogy_pass']==(passed and diff.mean()>=.15 and lower>0 and exact['Analogy'].mean()>=.25)


def audit(out,f257,f259,f263,f264):
    record,meta = bindings(out,f257,f259,f263,f264)
    ref,test = check_panel(out,f257)
    assert matches(f257,ref,test)==record['overlap']==meta['overlap']
    weights = resample()
    for arm in ('F263Mean','F263Vector','F259Mean','F259Vector','G4'):
        info = record['arms'][arm]
        for key in ('reference','evaluation','qualified'):
            assert info[key]==meta['baseline'][arm][key]
        with np.load(out/(arm+'.npz')) as data:
            raw = dict(data)
        check_packets(raw,f264,arm=='G4',arm=='F263Mean',info)
        outcomes(ref,test,raw,weights,info,arm=='G4',arm=='F263Mean')
        print('F288 checked',arm,info['direct_pass'],info['analogy_pass'],flush=True)
    primary = record['arms']['F263Mean']
    assert record['analogy']==primary['analogy_pass']
    decision = 'success' if primary['direct_pass'] else 'negative'
    assert record['decision']==(decision if primary['qualified'] else 'inconclusive')
    print('F288 independent CPU recount passed',record['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    audit(*map(Path,sys.argv[1:]))
