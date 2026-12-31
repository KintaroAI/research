"""CPU audit of F523 eligibility, rankings, addresses and paired outcomes."""
import sys
from pathlib import Path
import numpy as np
from audit444 import walk
from subword_common import load,digest,HERE

eq = np.testing.assert_array_equal
DRAWS = np.random.default_rng(5231).choice(384,size=(5000,384))


def win(z):
    assert z.shape==(384,2,2) and np.isfinite(z).all()
    return (z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0])


def compared(now,before):
    delta = now.astype(int)-before
    return dict(same=sum(now&before),new=sum(delta>0),lost=sum(delta<0),
                change=[sum(delta),*np.percentile(delta[DRAWS].sum(1),[2.5,97.5])])


def placements(case,a,paths):
    with np.load(paths[10]/'outputs.npz') as source,np.load(paths[7]/'pairs.npz') as lex:
        tokens,complete = lex['labels'],lex['complete']
        eq(source['chosen'],a['chosen'])
        eq(source['tgt'],a['tgt'])
        q,cue = source['q']+15360,source['cue']+(15360 if case=='Lead' else 0)
        eq(a[case+'_q'],q)
        eq(a[case+'_cue'],cue)
        pos,off = a[case+'_positions'],a[case+'_borders']
        ids,insert,location = source['ids'],source['text'],source['insert']
        for i,pair in enumerate(a[case+'_ids']):
            j = location[i] if case=='Gap' else 0
            eq(pair[:,j:j+15360],np.tile(insert[i,:15360],(2,1)))
            eq(np.c_[pair[:,:j],pair[:,j+15360:]],ids[i])
            eq(np.where(pair[0]!=pair[1])[0],[cue[i]])
            for variant in pair:
                allowed = (tokens[variant[:-1]]>0)&complete[variant[1:]]
                expected = np.flatnonzero(allowed[24:q[i]-511])+24
                eq(pos[off[i]:off[i+1]],expected)
    return pos,off,q,cue


def rows(c,a,paths,raw):
    pos,off,q,cue = placements(c,a,paths)
    labels = ('Base','Random','Hard')
    gap = c=='Gap'
    age4 = win(a[c+'Age4_scores'])
    correct = a[c+'Age4_first']==a['tgt']
    assert raw['Age4']==dict(wins=sum(age4),first=correct.sum(),both=correct.all(1).sum())
    with np.load(paths[-2]/'outputs.npz') as old:
        for s in ('first','scores'):
            eq(a[c+'Age4_'+s],old[c+'Age4_'+s])
            for search in ('Scan','Group'):
                eq(a[c+'Base'+search+'_'+s],old[c+search+'_'+s])
    with np.load(paths[-1]/'outputs.npz') as mining:
        for label in labels:
            p = c+label
            ks,hs,scores = [(mining[label+'_'+k] if gap else a[p+'_'+k]) for k in ('keys','queries','remote')]
            eq(a[p+'Scan_work'],np.diff(off))
            for i,(j,l) in enumerate(zip(off[:-1],off[1:],strict=True)):
                k,h = ks[j:l],hs[i]
                assert np.max(abs(k@h-scores[j:l]))<2.e-6
                eq(a[p+'Scan_top'][i],j+np.argsort(-scores[j:l],kind='stable')[:8])
                order,cost = walk(k,h,'Group',0)
                eq(a[p+'Group_top'][i],j+order)
                assert cost==a[p+'Group_work'][i]
            if gap:
                eq(a[p+'Scan_top'],mining[label+'_Scan'])
                eq(a[p+'Group_top'],mining[label+'_Group'])
    for method in ('Scan','Group'):
        results, hits = {},{}
        for label in labels:
            p = c+label+method
            w = results[label] = win(a[p+'_scores'])
            first = a[p+'_first']==a['tgt']
            proposed = pos[a[p+'_top'][:,0]]
            src,dst,slot = a[p+'_address'].T
            eq(src,proposed-proposed%8)
            eq(dst,q-128)
            eq(slot<0,src>=q-q%128-512)
            for attr in ('scores','first'):
                eq(a[p+'_'+attr][slot<0],a[c+'Age4_'+attr][slot<0])
            match = hits[label] = (cue>=src)&(cue<src+8)
            r = dict(wins=sum(w),first=first.sum(),both=first.all(1).sum(),Age4=compared(w,age4),
                first_new=(first&~correct).sum(),first_lost=(~first&correct).sum(),
                hits=sum(match),used=sum(w&match),other=sum(w&~match),fallback=sum(slot<0),
                work=a[p+'_work'].sum(),preserved=sum(w&age4&results['Base']))
            for ref in labels[:labels.index(label)]:
                r[ref] = compared(w,results[ref])
                if gap:
                    add = match&~hits[ref]
                    drop = ~match&hits[ref]
                    r[ref].update(add=sum(add),add_expected=sum(a['oracle']&add),add_won=sum(w&add),
                        drop=sum(drop),drop_expected=sum(a['oracle']&drop),drop_won=sum(results[ref]&drop))
            if gap:
                expected = match&a['oracle']
                r.update(expected=sum(expected),unpredicted=sum(~expected&w),missing=sum(expected&~w))
                for s in ('scores','first'):
                    changed = np.any((a[p+'_'+s]!=a['oracle_'+s]).reshape(384,-1),axis=1)
                    r['hit_'+s+'_differ'] = sum(match&changed)
            if method=='Group':
                full = win(a[c+label+'Scan_scores'])
                r['Scan'] = compared(w,full)
                r['efficient'] = bool(sum(full)>0 and sum(w&full)>=.8*sum(full) and r['work']<len(pos))
            assert raw[method][label]==r,(c,method,label,r)
    print(c,'placements, rankings, identity and gain audit passed')


def audit(out,*paths):
    score = load(out/'verified.json')
    assert score==load(out/'scores.json') and score['raw']==digest(out/'outputs.npz')
    assert score['setup']==digest(out/'setup.json')
    setup = load(out/'setup.json')
    for mod,h in setup['code'].items():
        assert h==digest(HERE/(mod+'.py'))
    for n,j in [(441,7),(452,10),(514,-3),(516,-2),(520,-1)]:
        assert setup['f'+str(n)]==digest(paths[j]/'verified.json')
    a = dict(np.load(out/'outputs.npz'))
    with np.load(paths[-3]/'outputs.npz') as old:
        for s in ('scores','first'):
            eq(a['oracle_'+s],old['True128_'+s])
        eq(win(a['oracle_scores']),a['oracle'])
    for c in ('Lead','Gap'):
        rows(c,a,paths,score[c])
    for method in ('Group','Scan'):
        work = [[r['work'] for r in score[c][method].values()] for c in ('Lead','Gap')]
        lead,gap = score['Lead'][method],score['Gap'][method]['Hard']
        effect = [gap[ref]['change'] for ref in ('Base','Random')]
        safety = (lead['Hard']['Age4']['same']>=.9*295 and
                  lead['Hard']['Base']['same']>=.9*lead['Base']['wins'])
        if any(max(w)-min(w)>=min(w)/100 for w in work):
            decision = 'unmatched'
        elif not safety or min(x[0] for x in effect)<10:
            decision = 'negative'
        else:
            decision = 'success' if min(x[1] for x in effect)>0 else 'inconclusive'
        assert score['decision'][method]==decision
    print('F523 thresholds, work and safety verified')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
