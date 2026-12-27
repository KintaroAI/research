"""Independent F00079 reconstruction from probes, packed keys and the full state chain."""
import json
from hashlib import sha256

import numpy as np

import check_hidden_context as reference


def divide(text, width, use_words):
    """Search outward one character at a time, checking the earlier side first."""
    last = 0
    pieces, moves = [], []
    for target in range(width,65536,width):
        u = target
        if use_words:
            d = 0
            while text[target-d-1] != 32 and text[target+d-1] != 32:
                d += 1
            u = target-d if text[target-d-1]==32 else target+d
        pieces.append(text[last:u])
        moves.append(abs(u-target))
        last = u
    pieces.append(text[last:])
    assert min(map(len,pieces))>=8
    return pieces,moves


def reconstruct(probes, name):
    if name.startswith('Solo'):
        k = name[-1]
        return k,0,'Solo',[(probes[k][:65536].rsplit(b' ',1)[0]+b' ',k)],[]
    if name.startswith('Original'):
        kind,w,first = name.split('-')
        pair = 'SG'
    else:
        pair,w,first,kind = name.split('-')
    width = int(w)
    seq = first+pair.replace(first,'')
    texts, offsets = [], []
    for k in seq:
        text = probes[k][:65536]
        if kind!='Original':
            text = text.rsplit(b' ',1)[0]+b' '
        parts, distance = divide(text,width,kind=='Words')
        texts.append(parts)
        offsets.extend(distance)
    pieces = [(piece,seq[i]) for chunk in zip(*texts,strict=True) for i,piece in enumerate(chunk)]
    if kind=='Words':
        assert all(p[0]!=32 and p[-1]==32 for p,_ in pieces)
    return pair,width,kind,pieces,offsets


def group_check(truth, direct, trace, states, index):
    assert truth['n'] == len(index) and len(index)
    def mean(x):
        return float(x[index].mean())
    for k, cost in truth['scores'].items():
        assert abs(cost-mean(trace[k]))<1e-11
        assert abs(cost-mean(direct[k]))<1e-4
    assert abs(mean(1.-states[:,:,8].sum(1))-truth['short'])<1e-12
    gain = mean(trace['Carry']-trace['Age'])
    equal = mean(trace['Equal']-trace['Age'])
    assert abs(gain-truth['carry'])<1e-11 and abs(equal-truth['equal'])<1e-11
    return (mean(direct['Carry']-direct['Age']),mean(direct['Equal']-direct['Age']))


class Reader:
    def __init__(self,probes,trees):
        self.probes = probes
        self.trees = trees
        self.levels = [reference.views(trees[k]) for k in ('Detected1','Detected2')]
        self.cache = {}
        self.cases = {}
        self.decisions = {}

    def unpack(self,raw,emissions,first):
        result = np.empty_like(emissions)
        checks = 0
        # Cache only direct likelihood lookups of the exact same nine bytes.
        # Priors, age, scores and groupings are always reconstructed independently.
        for i in range(len(result)):
            piece = raw[i:i+9]
            full = i%512==0 or i in (first-9,first-8,first-7,first)
            if full or piece not in self.cache:
                literal = np.array([reference.literal(levels,piece[:8],piece[8],full)
                                    for levels in self.levels])
                checks += 18*int(full)
                if piece in self.cache:
                    np.testing.assert_array_equal(self.cache[piece], literal)
                self.cache[piece] = literal
            result[i] = self.cache[piece]
        np.testing.assert_array_equal(result,emissions)
        return result,checks

    def check(self,name,case,raw,labels,trace,emissions,prior,states,posterior):
        pair,width,kind,pieces,moves = reconstruct(self.probes,name)
        expected = b''.join(p for p,_ in pieces)
        assert expected == raw and sha256(raw).hexdigest()==case['raw']
        lengths = [len(p) for p,k in pieces]
        starts = np.r_[0,np.cumsum(lengths)[:-1]]
        source = np.repeat([pair.index(k) for p,k in pieces],lengths)
        np.testing.assert_array_equal(source,labels)
        assert len(raw)-8 == case['rows'] and pieces[0][1] == case['first']
        np.testing.assert_array_equal(starts[1:],trace['cuts'])
        assert len(pieces)-1 == case['switches']
        assert abs((len(pieces)-1)/case['rows']*1000-case['rate'])<1e-12
        assert min(lengths) == case['shortest'] and max(lengths)==case['longest']
        assert sum(lengths)/len(lengths) == case['mean']
        if width:
            assert len(moves) == case['cuts'] and max(moves) == case['max_shift']
            assert sum(x!=0 for x in moves) == case['moved']
            assert abs(np.mean(moves)-case['mean_shift'])<1e-12
        trial = int(starts[1]) if width else 64
        probabilities,checks = self.unpack(raw,emissions,trial)
        direct = reference.chain(probabilities,256)
        actual = dict(Age=trace['Age'],Carry=trace['Carry'],Equal=trace['Equal'],state=states,
                      posterior=posterior,prior=prior)
        maximum = {k:float(np.abs(direct[k]-value).max()) for k,value in actual.items()}
        assert max(maximum.values())<.0001 and max(maximum[k] for k in ('Carry','Equal','prior'))<1e-10
        mutations = reference.mutation(raw,trial,self.trees,256,prior,states)
        mask = dict(all=np.arange(len(raw)-8))
        for j,k in enumerate(pair):
            mask[k] = np.flatnonzero(source[8:]==j)
        if width:
            early = np.array([np.arange(j-8,j) for j in starts[1:]])
            mask['initial'] = np.arange(starts[1]-8)
            mask['first8'] = early.ravel()
            mask['later'] = np.concatenate([np.arange(j,j+span-8)
                                         for j,span in zip(starts[1:],lengths[1:],strict=True)])
            assert sum(len(mask[k]) for k in ('initial','first8','later'))==len(raw)-8
            joint = np.array([('spaces' if raw[j-1:j+1]==b'  ' else 'space_letter'
                               if raw[j-1]==32 else 'letter_space' if raw[j]==32 else 'letters')
                              for j in starts[1:]])
            for key, v in case['joins'].items():
                subset = early[joint==key]
                assert len(subset)==v['count']
                if not len(subset):
                    assert v['group'] is None and v['contribution']==0
                else:
                    group_check(v['group'],direct,trace,states,subset.ravel())
                    check = v['group']['carry']*len(subset)/len(early)
                    assert abs(check-v['contribution'])<1e-11
            for i, v in enumerate(case['ages']):
                group_check(v,direct,trace,states,early[:,i])
        assert set(mask)==set(case['groups'])
        self.decisions[name] = {k:group_check(case['groups'][k],direct,trace,states,rows)
                                for k,rows in mask.items()}
        self.cases[name] = dict(rows=len(raw)-8, joins=len(pieces)-1, normalized=checks,
                                mutations=mutations, errors=maximum)
        print('checked',name,'max loss error',maximum['Age'],flush=True)

    def finish(self,summary,out):
        assert len(self.cases)==23
        for pair, report in summary['verdicts'].items():
            solo = {k:self.decisions['Solo-'+k]['all'][0]>=-.005 for k in pair}
            overall, explained, short, long = True,True,[],[]
            for width in (32,256):
                for first in pair:
                    stem = f'{pair}-{width}-{first}'
                    ref = report['cases'][stem]
                    fixed = self.decisions[stem+'-Fixed']
                    new = self.decisions[stem+'-Words']
                    primary = (all(v>=.02 for v in new['all']) if width==32 else new['all'][0]>=-.005)
                    primary &= all(new[k][0]>=-.01 for k in pair)
                    explanation = new['first8'][0]>=.05
                    assert primary==ref['quality'] and explanation==ref['first8']
                    overall &= primary
                    explained &= explanation
                    for metric in (['first8','all'] if width==32 else ['first8']):
                        a,b = fixed[metric][0],new[metric][0]
                        ok = None if a<=0 else b>=.5*a
                        measured = ref['retained'][metric]
                        assert ok == (None if measured is None else measured>=.5)
                        (short if width==32 else long).append(ok)
            assert report['quality']==overall and report['explanation']==explained
            assert report['solo']==solo and report['passed']==(overall and all(solo.values()))
            reason = 'inconclusive' if None in short+long else 'retained' if all(short+long) else (
                     'mixed' if any(short) else 'sensitive')
            assert report['sensitivity']==reason
        final = dict(cases=self.cases,targets=sum(case['rows'] for case in self.cases.values()),
                     unique_lookups=len(self.cache),decisions_identical=True,
                     max_age_error=max(c['errors']['Age'] for c in self.cases.values()))
        print('Independent audit', {k:v for k,v in final.items() if k!='cases'},flush=True)
        path=out/'audit.json'
        if path.exists():
            assert json.loads(path.read_text())==final
        else:
            path.write_text(json.dumps(final,indent=2)+'\n')
