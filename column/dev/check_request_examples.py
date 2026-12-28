"""Independent reconstruction for C110, reusing the C109 audit unpacker and probe definitions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

import check_recombine_detectors as audit

PIN = {'summary':'e731e964f0967cf40b7875032f5a476edc7c4f3e0b006b01d84893fb8af5206d',
       'evidence':'ef529dea99b308d824abeda3b623bbc27da32ffba7e0b60a8e8d9df71b51f513'}
GROUPS = audit.GROUPS
NAMES = ['Split','Random','Guard','ScratchSplit','ScratchRandom']
STEPS = [0,1,2,4]
BUCKETS = ['all','possible','ties','unique','impossible','conflict','silent']
FIELDS = ['chosen','reverse','loss','ties','errors','novel','whole','rev_errors','rev_whole','route',
          'active','missed','excess','outside']
ACTIONS = ['row','peak','ones','prediction','report']


def state(losses,order,matrix,route,truth,strict,probe):
    best = np.flatnonzero(losses==losses.min())
    ranked = order[losses[order]==losses.min()]
    h,last = int(ranked[0]),int(ranked[-1])
    wrong = matrix[:,h]!=truth
    other = matrix[:,last]!=truth
    effects = probe(h,matrix[:,h]) if probe else [0]*4
    result = [h,last,losses[h],len(best),wrong[64:].sum(),wrong[strict].sum(),wrong.sum(),
              other[64:].sum(),other.sum(),route[h],*effects]
    if not wrong.any() and probe:
        assert effects[1:]==[0,0,0]
    return list(map(int,result))


def question_path(data,mode,matrix,truth,rankings,order,base,review):
    """Derive choices from the prefix and the previously queried rows only."""
    losses = np.count_nonzero(matrix[:32]!=truth[:32,None],axis=0)
    previous = base
    bought = []
    end = None
    assert len(data['actions'])==len(data['states'])==len(data['scores'])==4
    for rank,decision,result,actual in zip(rankings,data['actions'],data['states'],data['scores'],strict=True):
        leaders = np.flatnonzero(losses==np.min(losses))
        votes = matrix[32:64,leaders].sum(axis=1).tolist()
        assert votes==actual
        def minority(row):
            return min(votes[row],len(leaders)-votes[row])
        remaining = [v for v in rank if v not in bought]
        target = max(remaining,key=minority)
        row = remaining[0] if mode=='Random' else target
        assert row not in bought
        guess = int(matrix[row+32,previous[0]])
        if end is None:
            t = len(bought)
            if previous[2]>0:
                end = [t,t,'conflict']
            elif len(leaders)==1:
                end = [t,t,'unique']
            elif not minority(target):
                end = [t,t+1,'agreement']
        assert decision[:4]==[row,minority(target),votes[row],guess]
        assert decision[4]==int(guess==truth[row+32])
        bought.append(row)
        at = np.array(bought)+32
        losses = np.count_nonzero(matrix[:32]!=truth[:32,None],axis=0)
        losses += np.count_nonzero(matrix[at]!=truth[at,None],axis=0)
        assert result==review(losses)
        if result[2]>previous[2]:
            assert minority(row)==0
        if previous[2]==0 and minority(row)>0:
            assert result[2]==0 and result[3]<previous[3]
        previous = result
    return end or [4,4,'budget']


def check_model(name,data,history,legacy,records,signals,channels,labels,hidden,rankings,order,q):
    matrix,route,ids = channels
    strict = np.bincount(q[:64],minlength=16)[q]==0
    assert data['novel']==strict.sum()
    assert data['inputs'][name]==[''.join(str(x) for x in row) for row in signals[legacy['wires']].T[32:64]]
    report = history[name]
    priorlog = records['logs'][name]
    for k in ('guesses','reports'):
        assert report[k]==[v[:32] for v in priorlog[k]]
    assert len(data[name])==8
    order = np.array(order)
    sequence = matrix[:64,order]
    loss_rows = []
    for g,truth in enumerate(labels.T):
        row = data[name][g]
        guesses,stages,ready = audit.fit(matrix,route,sequence,truth,order)
        assert ''.join(map(str,guesses[:32]))==report['guesses'][g]
        assert ''.join('1' if v else '0' for v in guesses[:32]==truth[:32])==report['reports'][g]
        assert row['possible']==ready
        assert row['live']==int((guesses[:32]!=truth[:32]).sum())
        def probe(h,pred):
            return audit.intervention(h,legacy,ids,signals,hidden,g,pred)
        def review(losses):
            return state(losses,order,matrix,route,truth,strict,probe if name=='Search' else None)
        losses = np.count_nonzero(matrix[:32]!=truth[:32,None],axis=0)
        loss_rows.append(losses[order].astype(np.uint8))
        assert row['base']==review(losses)
        for stage,t in [(2,32),(3,64)]:
            meta,pred,other,correct = stages[stage]
            full = legacy['results'][name][stage][g]
            unseen = np.bincount(q[:t],minlength=16)[q]==0
            wrong = pred!=truth
            alt = other!=truth
            effects = probe(meta[0],pred) if name=='Search' else [0]*4
            assert full==list(map(int,[*meta,(guesses[:t]!=truth[:t]).sum(),wrong[t:].sum(),unseen.sum(),
                                      wrong[unseen].sum(),wrong.sum(),correct,ready,alt[t:].sum(),alt[unseen].sum(),
                                      alt.sum(),*effects]))
        assert row['passive']==[full[8],full[5],full[7],full[4]]
        for option in ('Split','Random'):
            guarded = question_path(row[option],option,matrix,truth,rankings,order,row['base'],review)
            if option=='Split' and name=='Search':
                assert row['guard']==guarded
                stop = ([row['base']]+row['Split']['states'])[guarded[0]]
                final = row['Split']['states'][-1]
                assert (stop[6]==0)==(final[6]==0)
                if ready:
                    assert final[2]==stop[2]==0 and final==stop
                if not ready:
                    assert stop[6] and final[6]
                if guarded[2]=='conflict':
                    assert guarded[0]==0 and not ready
    assert sha256(np.stack(loss_rows).tobytes()).hexdigest()==report['loss']


def check_layout(args):
    seed,new,logs,previous,traces,original,stream = args
    ring,lower = audit.verify_old(previous,original,stream)
    assert new['before']==new['after']==previous['before']
    used = set(stream)
    assert len(new['cases'])==12
    for case,history,legacy,records in zip(new['cases'],logs,previous['cases'],traces,strict=True):
        for key in ('pair','wires','target'):
            assert case[key]==legacy[key]
        raw = audit.rebuild_inputs(seed,case['pair'],previous,ring,legacy,records,used)
        q,keys,signals,shuffled,hidden,labels,orders,x = raw
        rankings = []
        for k in range(4):
            address = '-'.join(map(str,['offer',seed,*case['pair'],k]))
            rankings.append(Random(address).sample(range(32),k=32))
        assert history['rankings']==rankings
        for name in ('Search','Scratch'):
            model = audit.matrices(name,legacy,keys,signals,shuffled,x,previous)
            check_model(name,case,history,legacy,records,signals if name=='Search' else keys,
                        model,labels,hidden,rankings,orders[name],q)
    return seed


def panel(trial,budget,name,novel):
    model = 'Random' if name in ('Random','ScratchRandom') else 'Split'
    path = trial[model]
    steps = scans = budget
    if name=='Guard':
        steps = min(steps,trial['guard'][0])
        scans = min(scans,trial['guard'][1])
    values = path['states'][steps-1] if steps else trial['base']
    row = dict(zip(FIELDS,values,strict=True))
    old = trial['base'][6]==0
    errors = [a[4]==0 for a in path['actions'][:steps]]
    costs = {k:row[k] for k in ('errors','novel','active','missed','excess','outside')}
    costs.update(tasks=1,tests=192,unseen=novel,exact=int(not row['whole']),gains=int(not old and not row['whole']),
                 losses=int(old and row['whole']>0),ties=int(row['ties']>1),intended=row['route'],
                 conflicts=int(bool(row['loss'])),minimum=row['loss'],possible=trial['possible'],
                 reverse=row['rev_errors'],reverse_exact=int(not row['rev_whole']),prefix=trial['live'],
                 bought=len(errors),screens=scans,opened=int(bool(scans)),wrong=sum(errors),live=trial['live']+sum(errors),
                 passive=int(not trial['passive'][0]),passive_errors=trial['passive'][1],
                 passive_novel=trial['passive'][2],passive_live=trial['passive'][3])
    return costs


def aggregate(summary):
    assert summary['groups']==GROUPS and summary['arms']==NAMES and summary['steps']==STEPS
    assert summary['fields']==FIELDS and summary['actions']==ACTIONS and summary['buckets']==BUCKETS
    assert set(summary['layouts'])==set(map(str,sum(GROUPS.values(),[])))
    verdict = {'ties':True,'scratch':True}
    for group,indices in GROUPS.items():
        cases = [c for seed in indices for c in summary['layouts'][str(seed)]['cases']]
        search = [r for c in cases for r in c['Search']]
        targets = np.array([x['possible']==1 for x in search],dtype=bool)
        tie = np.array([x['base'][3]>1 for x in search])
        clash = np.array([x['base'][2]>0 for x in search])
        assert not (targets&clash).any()
        filters = dict(all=np.ones(len(search),dtype=bool),possible=targets,ties=targets&tie,
                       unique=targets&~tie,impossible=~targets,conflict=clash,silent=~targets&~clash)
        records = {b:{} for b in filters}
        for b,select in filters.items():
            counts = Counter(row['guard'][2] for row,keep in zip(search,select,strict=True) if keep)
            assert counts==summary['stops'][group][b]
        for name in NAMES:
            for stage in STEPS:
                rows = [panel(u,stage,name,c['novel']) for c in cases
                        for u in c['Scratch' if 'Scratch' in name else 'Search']]
                matrix = np.array([list(x.values()) for x in rows],dtype=np.int64)
                cols = list(rows[0])
                for b,select in filters.items():
                    expected = dict(zip(cols,matrix[select].sum(axis=0).tolist(),strict=True)) if select.any() else {}
                    assert expected==summary['scores'][group][b][name][str(stage)],(group,b,name,stage)
                    if stage==4:
                        z = matrix[:,[cols.index('exact'),cols.index('errors')]]*select[:,None]*[1,-1]
                        records[b][name] = z.reshape(len(indices),96,2).sum(axis=1)
        for b,arms in records.items():
            for other in NAMES[1:]:
                margins = arms['Split']-arms[other]
                vals = {}
                for k,v in zip(('exact','errors'),margins.T,strict=True):
                    vals[k] = dict(gain=int(v.sum()),wins=int((v>0).sum()),losses=int((v<0).sum()),
                                   omit=bool(np.all(v.sum()-v>0)))
                vals['win'] = bool(np.all(margins.sum(axis=0)>0))
                vals['stable'] = vals['errors']['omit'] and vals['exact']['omit']
                assert summary['paired'][group][b][other]==vals
                if b in ('all','ties') and other=='Random':
                    verdict['ties'] &= vals['win']
                if b=='all' and other=='ScratchSplit':
                    verdict['scratch'] &= vals['win']
    assert verdict==summary['decision']


def pinned(base,pins):
    result = {}
    for name,expected in pins.items():
        buf = (base/(name+'.json')).read_bytes()
        assert sha256(buf).hexdigest()==expected
        result[name] = json.loads(buf)
    return result


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    args = argparse.ArgumentParser(description=__doc__)
    for k in ('base','old','out'):
        args.add_argument('--'+k,type=Path,required=True)
    args.add_argument('--jobs',type=int,default=4)
    p = args.parse_args()
    assert 1<=p.jobs<=4
    old = pinned(p.old,audit.PINNED)
    base = pinned(p.base,PIN)
    names = ('summary.json','evidence.json','resources.json','comparison.html')
    parts = [(p.out/file).read_bytes() for file in names]
    assert (p.out/'SHA256SUMS').read_text()==''.join(sha256(b).hexdigest()+'  '+name+'\n'
                                                     for name,b in zip(names,parts,strict=True))
    template = Path(__file__).with_name('request_examples.html.in').read_text()
    assert template.count('@SUMMARY@')==1
    assert parts[-1].decode()==template.replace('@SUMMARY@',parts[0].decode().rstrip('\n'))+'\n'
    summary,logs,cpu = map(json.loads,parts[:3])
    aggregate(summary)
    assert set(summary['layouts'])==set(logs)==set(cpu)
    work = []
    for seed,layout in summary['layouts'].items():
        assert len(cpu[seed])==12
        for row in cpu[seed]:
            assert set(row)=={'Search','Scratch'}
            for measurements in row.values():
                assert set(measurements)=={'prepare','prefix','Split','Random','evaluate'} and min(measurements.values())>0
        work.append((seed,layout,logs[seed],base['summary']['layouts'][seed],base['evidence'][seed],
                     old['summary']['layouts'][seed],old['evidence'][seed]['stream']))
    with ProcessPoolExecutor(p.jobs) as pool:
        for i,_ in enumerate(pool.map(check_layout,work),1):
            if i%8==0:
                print('Verified',i,'layouts and',i*96*4*4,'paid questions')
    print('Verified C107 retention, C109 prefixes, offers, choices, all scores, probes, decisions and viewer')


if __name__=='__main__':
    main()
