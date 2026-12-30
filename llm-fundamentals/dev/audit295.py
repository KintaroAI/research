"""F295 independent CPU recount. No inference or imports from the evaluated code."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from audit257 import load,digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00283-subword-rowrepair.json'
ARMS = ('Mean','Vector')
TAGS = ('Current','Old','Norm','Direction')
METHODS = ['Current']+[t+s for t in TAGS[1:] for s in ('Input','Output','Both')]
INTERVALS = {'first':(0,7808),'fresh':(7830,14017),'report':(14017,145089)}


def bindings(out,f257,f259,f263,f292):
    cfg,score = load(out/'setup.json'),load(out/'verified.json')
    assert score==load(out/'scores.json') and score['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and '3090' in cfg['device']
    plan = load(SPEC)
    assert plan['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for rule,row in zip(plan['input']+plan['control']+plan['measurement'],cfg['observations'],strict=True):
        assert (rule['metric'],rule['group'])==(row['metric'],row['group'])
        assert rule['limit']==row['value']==0 and row['count']>=rule['min_count']
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for tag,path in zip(('f257','f259','f263','f292'),(f257,f259,f263,f292),strict=True):
        assert digest(path/'verified.json')==cfg[tag]
        old = load(path/'verified.json')
        assert old==load(path/'scores.json') and old['setup']==digest(path/'setup.json')
        if tag in ('f259','f263'):
            for arm in ARMS:
                assert digest(path/(arm+'.pt'))==old['updates'][arm]['weights']
                assert digest(path/(arm+'.npz'))==old['updates'][arm]['raw']
        if tag=='f257':
            for key,h in load(path/'setup.json')['artifacts'].items():
                assert digest(path/key)==h
            assert digest(path/'report.bin')==old['splits']['report']['sha']
        if tag=='f292':
            for name,h in old['raw'].items():
                assert digest(path/(name+'.npz'))==h
    assert set(score['raw'])=={'panel','Mean','Vector'}
    for name,h in score['raw'].items():
        assert digest(out/(name+'.npz'))==h
    return cfg,score


def tables(current,old):
    c,o = current.astype(float),old.astype(float)
    scale = np.sqrt(np.sum(o*o,axis=1))[:,None]/np.sqrt(np.sum(c*c,axis=1))[:,None]
    return dict(Current=current,Old=old,Norm=(c*scale).astype('<f4'),Direction=(o/scale).astype('<f4'))


def hashes(f259,f263,arm):
    c,o = (torch.load(p/(arm+'.pt'),map_location='cpu',weights_only=True)['base.table.weight'].numpy()[:10000]
           for p in (f263,f259))
    assert c.shape==o.shape==(10000,256)
    return {k:sha256(v.tobytes()).hexdigest() for k,v in tables(c,o).items()}


def audit_panel(p,f257):
    all_ids = np.fromfile(f257/'report.bin',dtype='<u2')
    assert len(all_ids)==2029270
    stream = all_ids[:len(all_ids)//256*256]
    freq = load(f257/'verified.json')['splits']['train']['frequencies']
    np.testing.assert_array_equal(p['freq'],freq)
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    names = 'Tim Tom Ben Sam Lily Sue Lucy Mia Max Bob Joe Alex Kate Jane Emma Kim'.split()
    assert [[int(x)] for x in p['actors']]==[tok.encode(' '+n).ids for n in names]
    positions = np.arange(len(stream))
    def first(selected):
        table = np.full(10000,len(stream))
        np.minimum.at(table,stream[selected],selected)
        return table[table<len(stream)]
    initial = first(positions)
    kate = np.where((stream==8281)|(stream==9451))[0]
    report = (np.arange(2048)[:,None]*768+np.arange(64)).ravel()
    use = np.ones(len(stream)//256,bool)
    use[np.r_[initial,kate,report]//256] = False
    assert use.sum()==3910
    extra = first(positions[use.repeat(256)])
    assert (len(initial),len(extra),len(kate))==(7808,6187,22)
    expected = np.concatenate((initial,kate,extra,report))
    np.testing.assert_array_equal(p['positions'],expected)
    blocks = sorted(set((expected//64).tolist()))
    assert len(blocks)==9862
    np.testing.assert_array_equal(p['roots'],blocks)
    np.testing.assert_array_equal(p['rows'],stream.reshape(-1,64)[blocks])
    np.testing.assert_array_equal(64*np.searchsorted(blocks,expected//64)+expected%64,p['offset'])
    return stream


def cohorts(f292,arm,p,truth):
    sets = {}
    for name,(start,end) in INTERVALS.items():
        ids = truth[start:end]
        count = p['freq'][ids]
        eligible = np.flatnonzero((count>=1000)&~np.isin(ids,p['actors']))
        group = sets[name] = dict(all=np.arange(len(ids)),primary=eligible)
        band = np.searchsorted([1,100,1000,10000],count,side='right')
        for j,k in enumerate(('unused','few','hundreds','thousands','common')):
            group[k] = np.flatnonzero(band==j)
        if name!='first':
            continue
        old,new = [],[]
        for root,dst in [('F259',old),('F263',new)]:
            with np.load(f292/(root+arm+'.npz')) as f:
                dst.extend([f['natural'][0,:7808]==ids,
                            np.count_nonzero(f['pred']==np.arange(10000)[:,None,None],axis=(1,2))])
        reg = np.intersect1d(eligible,np.flatnonzero(old[0]&~new[0]))
        corroborated = [i for i in reg if old[1][ids[i]]>=24 and new[1][ids[i]]==0]
        assert (len(reg),len(corroborated))==((870,763) if arm=='Mean' else (1114,999))
        group['regressed'] = reg
        group['confirmed'] = np.array(corroborated)
    assert len(sets['first']['primary'])==5239 and len(sets['fresh']['primary'])==5014
    return sets


def tally(old,new):
    diff = new.astype(int)-old
    return dict(n=new.size,base=int(old.sum()),correct=int(new.sum()),
                fixed=int(np.count_nonzero(diff==1)),damaged=int(np.count_nonzero(diff==-1)))


def recount(p,truth,sets,baseline,values):
    assert values.shape==(2,145089,3) and values.dtype==np.uint16
    result = {}
    _,original = np.unique(p['positions'],return_index=True)
    assert len(original)==144499
    sequence = np.argsort(p['positions'])
    same = np.diff(p['positions'][sequence])==0
    np.testing.assert_array_equal(values[:,sequence[:-1][same]],values[:,sequence[1:][same]])
    for level,label in enumerate(('leaf','root')):
        pos = result[label] = {}
        pred,rank,ties = values[level].astype(int).T
        assert pred.max()<10000 and (rank+ties).max()<=10001 and min(rank.min(),ties.min())>=1
        now = pred==truth
        old = baseline[level]==truth
        assert (rank[now]==1).all()
        failed_tie = ~now&(rank==1)
        assert ((pred<truth)&(ties>1))[failed_tie].all()
        for name,(a,b) in INTERVALS.items():
            group = pos[name] = {}
            for kind,j in sets[name].items():
                i = j+a
                line = tally(old[i],now[i])
                row = np.sort(rank[i])
                n = len(row)
                median = (row[n//2]+row[(n-1)//2])/2 if n else None
                group[kind] = dict(**line,accuracy=line['correct']/n if n else None,median_rank=median,
                                   top5=int(np.searchsorted(row,6)),
                                   tied_top=int(np.count_nonzero((rank[i]==1)&(ties[i]>1))))
            if name=='report':
                for kind,n in [('spans',64),('leaves',8)]:
                    x,y = [v[a:b].reshape(-1,n).sum(1)==n for v in (old,now)]
                    group[kind] = tally(x,y)
        for target in (8281,9451):
            i = [j for j in range(7808,7830) if truth[j]==target]
            pos[str(target)] = dict(positions=p['positions'][i].tolist(),chosen=pred[i].tolist(),
                                    ranks=rank[i].tolist(),correct=int(now[i].sum()))
    return result


def evaluate(summary):
    a = summary['leaf']
    reg = a['first']['regressed']
    checks = dict(repair=reg['correct']>=(reg['n']+3)//4)
    for name in ('first','fresh'):
        row = a[name]['primary']
        checks[name+'_gain'] = row['correct']-row['base']>=(row['n']*3+99)//100
        checks[name+'_damage'] = row['damaged']<=row['base']//100
    for level in ('leaf','root'):
        row = summary[level]['report']['all']
        checks[level+'_accuracy'] = row['correct']>=row['base']-row['n']//200
    row = summary['root']['report']['spans']
    checks['root_exact'] = row['correct']>=row['base']-row['n']//50
    return dict(checks=checks,decision='negative' if False in checks.values() else 'success')


def verify_examples(examples,f257,p,stream,current,changed):
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    for name,(a,b) in INTERVALS.items():
        layer = 1 if name=='report' else 0
        ids = p['positions'][a:b]
        truth = stream[ids]
        old,new = current[layer,a:b],changed[layer,a:b]
        move = (new==truth).astype(int)-(old==truth)
        for kind,sign in [('fixed',1),('damaged',-1)]:
            ix = sorted(np.flatnonzero(move==sign),key=lambda i: int(ids[i]))[:3]
            for row,i in zip(examples[name+'_'+kind],ix,strict=True):
                values = [truth[i],old[i],new[i]]
                start,loc = divmod(ids[i],8)
                context = b''.join(pieces[j] for j in stream[8*start:8*start+8])
                assert row['ids']==values and row['address']==ids[i] and row['position']==1+loc
                assert row['context']==context.decode('utf8','backslashreplace')
                assert row['values']==[pieces[j].decode('utf8','backslashreplace') for j in values]


def audit_wires(raw,streams):
    for d in (0,3):
        observed = set()
        for name in TAGS:
            wire = raw[f'wire{name}{d}']
            assert wire.dtype==np.uint8 and wire.shape==(256>>d,1024)
            vec = wire.view('<f2').reshape(-1,256).astype(float)
            np.testing.assert_allclose((vec*vec).sum(1),1,atol=.002,rtol=0)
            assert len(bytes.fromhex(streams[name][str(d)]))==32
            observed.add(sha256(wire.tobytes()).hexdigest())
        assert len(observed)==len(set(streams[t][str(d)] for t in TAGS))==4


def main(out,f257,f259,f263,f292):
    cfg,score = bindings(out,f257,f259,f263,f292)
    with np.load(out/'panel.npz') as raw:
        p = dict(raw)
    stream = audit_panel(p,f257)
    truth = stream[p['positions']]
    for arm in ARMS:
        assert cfg['tables'][arm]==hashes(f259,f263,arm)
        with np.load(out/(arm+'.npz')) as raw:
            values = dict(raw)
        audit_wires(values,score['streams'][arm])
        baseline = values['Current'][:,:,0]
        with np.load(f292/('F263'+arm+'.npz')) as x:
            np.testing.assert_array_equal(x['natural'][::3],baseline[:,:7830])
        with np.load(f263/(arm+'.npz')) as x:
            old = x['pred'][::3,0].reshape(2,-1)
            agreement = (old==baseline[:,14017:]).mean(1)
            assert np.min(agreement)>=.99 and cfg['archive'][arm]==agreement.tolist()
        groups = cohorts(f292,arm,p,truth)
        assert set(score['arms'][arm])==set(METHODS)
        for name in METHODS:
            observed = recount(p,truth,groups,baseline,values[name])
            assert dict(**observed,**evaluate(observed))==score['arms'][arm][name],(arm,name)
        verify_examples(score['examples'][arm],f257,p,stream,baseline,values['OldBoth'][:,:,0])
    assert score['decision']==score['arms']['Mean']['OldBoth']['decision']
    print('F295 verified panels, row hashes, all paired decisions and primary verdict',score['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(*map(Path,sys.argv[1:]))
