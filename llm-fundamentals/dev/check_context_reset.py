"""Independent F00088 audit. Use a product of two Markov transitions in float64."""
from hashlib import sha256
import json
import math

import numpy as np

import check_within_text as f83

reference = f83.wb.reference


def transition():
    h = 1/256
    expert = np.array([[1.-h,h],[h,1.-h]])
    depth = np.zeros((9,9))
    for a in range(9):
        depth[a,0] = h
        depth[a,min(a+1,8)] = 1-h
    matrix = np.kron(expert,depth)
    np.testing.assert_array_equal(matrix.sum(1),1.)
    for i,v in enumerate(matrix):
        tree = i//9
        assert v.reshape(2,9)[1-tree].sum()==h
        assert v[[0,9]].sum()==h
        assert v[9*(1-tree)]==h*h
    return matrix


def chain(probabilities):
    matrix = transition()
    seq = probabilities.reshape(-1,18)
    p = np.zeros((len(seq)+1,18))
    p[0,8] = p[0,17] = .5
    evidence = np.empty(len(seq))
    for i, likelihood in enumerate(seq):
        q = p[i]*likelihood
        evidence[i] = q.sum()
        p[i+1] = (q @ matrix)/evidence[i]
    np.testing.assert_allclose(p.sum(1),1.,atol=1e-13,rtol=0)
    assert np.all(evidence>0.)
    return -np.log2(evidence),p[:-1].reshape(-1,2,9)


def mutate(raw,edge,trees,states):
    """Alter the answer and suffix. Check the distribution, including unused alternatives."""
    import context_reset as run
    trials = (8,edge-1,edge,edge+1,edge+7,edge+8,2*edge,2*edge+9)
    symbols = reference.SYMBOLS
    for i in trials:
        original = raw[:i+17]
        changed = raw[:i]+bytes(symbols[(symbols.index(c)+11)%27] for c in original[i:])
        t = i-8
        out = []
        for snippet in (original,changed):
            rows = run.f77.f76.st.samples(snippet)
            def probs(z):
                return np.stack([run.f77.probabilities(trees[k],z) for k in run.f77.TREES],1)
            cost,q = run.separate(probs(rows))
            alternatives = np.tile(rows[t],(27,1))
            alternatives[:,8] = np.arange(27)
            forecast = (q[t]*probs(alternatives)).sum((1,2))
            np.testing.assert_array_equal(q[:t+1],states[:t+1])
            assert abs(math.fsum(forecast)-1)<1e-12
            assert abs(cost[t]+math.log2(forecast[rows[t,8]]))<1e-12
            out.append([cost[:t],forecast])
        for before,after in zip(*out,strict=True):
            np.testing.assert_array_equal(before,after)
    return len(trials)


def count(q):
    high = np.flatnonzero(q>.5)
    marks = np.zeros(len(q),np.int8)
    marks[high] = 1
    return int(abs(np.diff(marks)).sum())


def check_scores(rows,entry):
    n = sum(len(row['vals']['Age']) for row in rows)
    assert n==entry['rows']
    assert sum(row['joins'] for row in rows)==entry['joins']
    for label,c in entry['flips'].items():
        assert sum(row['flips'][label] for row in rows)==c
    exact,alternate = {},{}
    for k,group in entry['groups'].items():
        def vec(table,key):
            return np.concatenate([r[table][key][r['masks'][k]] for r in rows])
        actual = {label:vec('vals',label) for label in group['scores']}
        other = {label:vec('direct',label) for label in group['scores']}
        assert len(actual['Age'])==group['n']
        for label,v in actual.items():
            assert abs(v.mean()-group['scores'][label])<1e-11
            assert abs(other[label].mean()-v.mean())<1e-4
        for field in ('age_short','short'):
            assert abs(vec('vals',field).mean()-group[field])<1e-11
        exact[k] = {}
        alternate[k] = {}
        for label,v in group['saved'].items():
            original = (actual[label]-actual['Separate']).mean()
            direct = (other[label]-other['Separate']).mean()
            assert abs(v-original)<1e-11 and abs(original-direct)<1e-4
            exact[k][label],alternate[k][label] = float(original),float(direct)
    return exact,alternate


def decision_checks(pair,results,d):
    """Construct the expected comparison set independently, keyed without relying on order."""
    checks = {k:{} for k in ('benefit','protection','mechanism')}
    def compare(arm,key,group,ref,limit):
        checks[arm][key,group,ref] = limit
    for label in ('Age','Carry'):
        for source in pair:
            compare('protection','Solo-'+source,'all',label,-.005)
        for w in (32,256):
            for i in (0,1):
                stamp = f'-{w}-{i}-Words'
                for a in pair:
                    for b in pair:
                        compare('protection',a+b+stamp,'all',label,-.01)
                for condition in ('Across','Within'):
                    compare('protection',pair+stamp+'-'+condition,'all',label,-.005)
    for i in range(2):
        key = f'{pair}-32-{i}-Words-Across'
        compare('benefit',key,'all','Carry',.005)
        compare('benefit',key,'all','Age',.02)
        key = f'{pair}-32-{i}-Fixed-Within'
        compare('mechanism',key,'all','Age',.02)
        compare('mechanism',key,'later','Age',.02)
        compare('mechanism',key,'first8','Carry',.05)
    for part,truth in checks.items():
        table = d['checks'][part]
        assert len(table)==len(truth)
        success = []
        for v in table:
            key,group,ref = v['key'],v['group'],v['reference']
            limit = truth.pop((key,group,ref))
            x,y = (row[group][ref] for row in results[key])
            assert limit==v['required'] and abs(v['actual']-x)<1e-11
            assert v['passed']==(x>=limit)==(y>=limit)
            success.append(y>=limit)
        assert all(success)==d[part] and not truth
    assert d['passed']==(d['benefit'] and d['protection'])


class Reader:
    def __init__(self,probes,trees):
        self.lookup = f83.wb.Reader(probes,trees)
        self.rows = {}
        self.measures = {}
        self.report = {}
        self.matches = 0

    def check(self,name,case,raw,positions,events,trace,costs,emissions,age,new,posterior):
        parts = f83.rebuild(self.lookup.probes,name)
        assert b''.join(v for v,_,_ in parts)==raw and sha256(raw).hexdigest()==case['raw']
        n = len(raw)-8
        if positions is None:
            edge = 64
            masks = {'all':np.arange(n)}
            ids = None
            assert not trace['cuts'].size and not events.size
        else:
            ids,edges,mid,_,masks = f83.block_indices(parts)
            edge = int(edges[0])
            np.testing.assert_array_equal(ids,positions)
            np.testing.assert_array_equal(edges,trace['cuts'])
            np.testing.assert_array_equal(mid,events)
            ids = ids[8:]
        values,normalized = self.lookup.unpack(raw,emissions,edge)
        baseline = reference.chain(values,256)
        independent,full = chain(values)
        labels = ('Age','Carry','Equal')
        target = dict(Separate=independent,**{k:baseline[k] for k in labels})
        maximum = {k:float(np.abs(target[k]-v).max()) for k,v in costs.items()}
        maximum['new_priors'] = float(np.abs(new-full).max())
        maximum['old_priors'] = float(np.abs(age-baseline['state']).max())
        maximum['posterior'] = float(np.abs(posterior-baseline['posterior']).max())
        assert max(maximum.values())<1e-4
        choices = dict(Age=baseline['state'][:,1].sum(1),Carry=baseline['prior'],
                       Separate=full[:,1].sum(1))
        flips,disagree = {},{}
        for k,v in choices.items():
            q = trace[k.lower()+'_tree']
            np.testing.assert_allclose(v,q,rtol=0,atol=1e-4)
            flips[k] = count(q)
            disagree[k] = int(((q>.5)!=(v>.5)).sum())
        for key,v in (('age_short',age),('short',new)):
            np.testing.assert_allclose(trace[key],1.-v[:,:,8].sum(1),atol=1e-13,rtol=0)
        tests = mutate(raw,edge,self.lookup.trees,new)
        vals = dict(costs,age_short=trace['age_short'],short=trace['short'])
        row = dict(ids=ids,joins=len(trace['cuts']),masks=masks,flips=flips,
                   vals=vals,direct=target)
        self.measures[name] = check_scores([row],case)
        self.report[name] = dict(n=n,mutations=tests,normalized=normalized,
                                 max_error=maximum,prior_winner_differences=disagree)
        if ids is not None:
            self.rows[name[:2]] = row

    def match(self,stem,pools,previous):
        for pair in ('SG','SH'):
            name = pair+'-'+stem
            for condition,keys in [('Across',[pair[::-1],pair]),('Within',[pair[1]*2,'SS'])]:
                rows = [self.rows[k] for k in keys]
                key = name+'-'+condition
                self.measures[key] = check_scores(rows,pools[name][condition])
                for group,v in previous['pools'][name]['identities'].items():
                    ids = np.sort(np.concatenate([row['ids'][row['masks'][group]] for row in rows]))
                    assert len(ids)==v['n']==len(np.unique(ids))
                    assert sha256(ids.astype('<i4').tobytes()).hexdigest()==v['digest']
                    self.matches += 1
        self.rows.clear()

    def finish(self,out,data):
        assert len(self.report)==59 and self.matches==160
        for pair in ('SG','SH'):
            decision_checks(pair,self.measures,data['verdicts'][pair])
        assert data['rates']==dict(change=1/256,reset=1/256,both=1/65536,either=511/65536)
        assert data['memory']['age']==sum(data['memory']['trees'].values())+64==3883640
        report = dict(targets=sum(row['n'] for row in self.report.values()),
                      mutations=sum(row['mutations'] for row in self.report.values()),
                      unique_lookups=len(self.lookup.cache),matched=self.matches,
                      decisions_identical=True,
                      max_error=max(max(row['max_error'].values()) for row in self.report.values()),
                      prior_winner_differences=sum(sum(row['prior_winner_differences'].values())
                                                   for row in self.report.values()))
        print('Independent audit',report,flush=True)
        record = dict(**report,cases=self.report)
        path = out/'audit.json'
        if path.exists():
            assert json.loads(path.read_text())==record
        else:
            path.write_text(json.dumps(record,indent=2)+'\n')
