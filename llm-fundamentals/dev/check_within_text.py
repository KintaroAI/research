"""Independent F00083 cuts, per-character matching, packed reads and thresholds."""
from hashlib import sha256
import json

import numpy as np

import check_word_boundaries as wb


def rebuild(probes,name):
    if name.startswith('Solo'):
        text = probes[name[-1]][:65536].rsplit(b' ',1)[0]+b' '
        return [(text,None,False)]
    pair,w,first,rule = name.split('-')
    width = int(w)
    words = rule=='Words'
    lanes = []
    for j,k in enumerate(pair):
        raw = probes[k][:65536].rsplit(b' ',1)[0]+b' '
        ends = [i+1 for i,c in enumerate(raw) if c==32]
        middle = min(ends,key=lambda t:(abs(t-32768),t))
        start,end = (middle,len(raw)) if j else (0,middle)
        between = [a for a in ends if start<a<=end]
        between_array = np.array(between)
        blocks = []
        cursor = start
        for goal in range(start+width,start+32768+1,width):
            if goal==start+32768:
                stop = end
            elif words:
                i = int(np.searchsorted(between_array,goal))
                stop = min(between[max(0,i-1):i+1],key=lambda t:(abs(t-goal),t))
            else:
                stop = goal
            assert stop-cursor>=8 and stop<=end
            if words:
                assert raw[cursor]!=32 and raw[stop-1]==32
            code = 65536*'SGH'.index(k)+cursor
            # Is either side of this particular block cut inside a word?
            internal_left = cursor>0 and b' ' not in raw[cursor-1:cursor+1]
            internal_right = stop<end and b' ' not in raw[stop-1:stop+1]
            blocks.append((raw[cursor:stop],code,internal_left,internal_right))
            cursor = stop
        assert cursor==end and b''.join(x[0] for x in blocks)==raw[start:end]
        lanes.append(blocks)
    if first=='1':
        lanes.reverse()
    stream = [x for z in zip(*lanes,strict=True) for x in z]
    return [(x[0],x[1],bool(i and (x[2] or stream[i-1][3]))) for i,x in enumerate(stream)]


def block_indices(pieces):
    # Per-target character ids preserve source, half and document offset.
    lengths = np.array([len(x[0]) for x in pieces])
    ids = np.concatenate([np.arange(k,k+len(text)) for text,k,_ in pieces])
    new = np.zeros(len(ids)-8,np.int64)
    position = lengths[0]-8
    starts,fragments = [],[]
    for text,_,fragment in pieces[1:]:
        starts.append(position+8)
        fragments.append(fragment)
        new[position:position+len(text)] = np.arange(1,len(text)+1)
        position += len(text)
    assert position==len(new)
    masks = dict(all=np.arange(len(new)),first8=np.where((new>0)&(new<=8))[0],
                 later=np.where(new>8)[0],first=np.where(new==1)[0],second=np.where(new==2)[0])
    return ids,np.array(starts),np.array(fragments),lengths,masks


def independent_decision(table,decision):
    # For each order separately check the short stream and both first-eight means.
    checks = {(q['width'],q['first'],q['group']):q for q in decision['checks']}
    assert len(checks)==6
    positive,benefit,disappears = [],[],[]
    for j in (0,1):
        for w,g in ((32,'first8'),(256,'first8'),(32,'all')):
            a,b = [table[w,j,k][g] for k in ('Fixed','Words')]
            item = checks[w,j,g]
            fixed,words = a['direct'],b['direct']
            assert abs(item['fixed']-a['gain'])<1e-11 and abs(item['words']-b['gain'])<1e-11
            assert abs(item['delta']-(b['gain']-a['gain']))<1e-11
            minimum = .05 if g=='first8' else .02
            assert item['minimum']==minimum
            positive.append(fixed>0)
            benefit.append(fixed>=minimum)
            disappears.append(words*2<fixed)
            if fixed>0:
                assert abs(item['retained']-b['gain']/a['gain'])<1e-10
            else:
                assert item['retained'] is None
    sensitive = all(disappears) if all(positive) else None
    passed = all(benefit) and all(disappears)
    assert all(benefit)==decision['benefit'] and decision['sensitive']==sensitive
    assert passed==decision['passed']
    return passed


def assess(raw,ref,tab):
    """Pool raw score vectors directly. No stream-mean averaging."""
    lengths = np.concatenate([r['lengths'] for r in raw])
    total = sum(len(r['ids']) for r in raw)
    joins = sum(len(r['mid']) for r in raw)
    assert ref['rows']==total and ref['joins']==joins
    assert ref['longest']==max(lengths) and ref['shortest']==min(lengths)
    assert abs(ref['rate']-1000*joins/total)<1e-11
    ids = {}
    for k,g in ref['groups'].items():
        def take(field):
            return np.concatenate([r[field][r['groups'][k]] for r in raw])
        pos = take('ids')
        ids[k] = np.sort(pos)
        assert len(pos)==g['n']==len(np.unique(pos))
        gain = take('Carry')-take('Age')
        for key,score in g['scores'].items():
            assert abs(score-take(key).mean())<1e-11
            assert abs(score-take('direct'+key).mean())<1e-4
        assert abs(gain.mean()-g['carry'])<1e-11
        assert abs(take('short').mean()-g['short'])<1e-11
        assert abs((take('Equal')-take('Age')).mean()-g['equal'])<1e-11
        tab[k] = dict(gain=float(gain.mean()),direct=float((take('directCarry')-take('directAge')).mean()))
        if k=='first8':
            mask = np.repeat(np.concatenate([r['mid'] for r in raw]),8)
            split = ref['split']
            assert split['joins']==mask.sum()//8
            fragment = gain[mask]
            assert abs(fragment.sum()-split['bits'])<1e-8
            assert abs(fragment.sum()/len(gain)-split['contribution'])<1e-11
            if len(fragment):
                assert abs(fragment.mean()-split['mean'])<1e-11
            else:
                assert split['mean'] is None
            if gain.sum()>0:
                assert abs(fragment.sum()/gain.sum()-split['share'])<1e-9
            else:
                assert split['share'] is None
    return ids


class Reader:
    def __init__(self,probes,trees):
        self.reader = wb.Reader(probes,trees)
        self.raw,self.tables,self.report = {},{},{}
        self.matched = 0

    def check(self,name,case,raw,positions,trace,emissions,prior,states,posterior):
        pieces = rebuild(self.reader.probes,name)
        assert raw==b''.join(x[0] for x in pieces)
        assert sha256(raw).hexdigest()==case['raw']
        solo = positions is None
        boundary = 64 if solo else len(pieces[0][0])
        values,normalized = self.reader.unpack(raw,emissions,boundary)
        direct = wb.reference.chain(values,256)
        actual = dict(Age=trace['Age'],Carry=trace['Carry'],Equal=trace['Equal'],
                      prior=prior,state=states,posterior=posterior)
        errors = {k:float(np.max(abs(z-direct[k]))) for k,z in actual.items()}
        assert max(errors.values())<1e-4 and max(errors[k] for k in ('Carry','Equal','prior'))<1e-10
        np.testing.assert_allclose(trace['short'],1.-states[:,:,8].sum(1),atol=1e-13,rtol=0)
        trials = wb.reference.mutation(raw,boundary,self.reader.trees,256,prior,states)
        n = len(raw)-8
        self.report[name] = dict(rows=n,normalized=normalized,mutations=trials,errors=errors)
        if solo:
            assert trace['cuts'].size==trace['split'].size==0
            wb.group_check(case['groups']['all'],direct,trace,states,np.arange(n))
            return
        pair,width,first,kind = name.split('-')
        ids,edges,mid,lengths,groups = block_indices(pieces)
        np.testing.assert_array_equal(positions,ids)
        np.testing.assert_array_equal(edges,trace['cuts'])
        np.testing.assert_array_equal(mid,trace['split'])
        assert len(edges)==65536//int(width)-1
        row = dict(ids=ids[8:],lengths=lengths,mid=mid,groups=groups,**trace)
        for k in ('Age','Carry','Equal'):
            row['direct'+k] = direct[k]
        tab = {}
        assess([row],case,tab)
        if pair[0]==pair[1]:
            self.tables.setdefault(pair[0],{})[int(width),int(first),kind] = tab
        self.raw[pair] = row

    def match(self,stem,pools):
        width,first,kind = stem.split('-')
        for pair in ('SG','SH'):
            tag = pools[pair+'-'+stem]
            ref = None
            for label,lanes in (('Across',(pair[::-1],pair)),('Within',(pair[1]*2,'SS'))):
                tab = {}
                vectors = assess([self.raw[x] for x in lanes],tag[label],tab)
                self.tables.setdefault(pair+label,{})[int(width),int(first),kind] = tab
                for group,v in vectors.items():
                    q = tag['identities'][group]
                    assert len(v)==q['n'] and sha256(v.astype('<i4').tobytes()).hexdigest()==q['digest']
                    if ref is not None:
                        np.testing.assert_array_equal(ref[group],v)
                        self.matched += 1
                ref = vectors
        self.raw.clear()

    def finish(self,out,result):
        assert self.matched==80 and len(self.report)==59
        decisions = result['verdicts']
        single = {}
        for k in 'SGH':
            plain = self.reader.probes[k][:65536].rsplit(b' ',1)[0]+b' '
            end = min((i+1 for i,c in enumerate(plain) if c==32),key=lambda i:(abs(32768-i),i))
            assert result['halves'][k]==[end,len(plain)-end]
            single[k] = independent_decision(self.tables[k],decisions[k])
        for pair in ('SG','SH'):
            d = decisions[pair]
            within,across = [self.tables[pair+label] for label in ('Within','Across')]
            match = [independent_decision(tab,d[label])
                     for label,tab in [('Within',within),('Across',across)]]
            assert d['matched']==all(match)
            assert d['consistent']==(all(match) and all(single[k] for k in pair))
            size = []
            for q,ratio in zip(d['Within']['checks'],d['relative'],strict=True):
                key = q['width'],q['first'],'Fixed'
                x,y = [tab[key][q['group']] for tab in (within,across)]
                if y['gain']>0:
                    assert abs(x['gain']/y['gain']-ratio)<1e-11
                else:
                    assert ratio is None
                size.append(x['direct']*2>=y['direct'])
            assert d['comparable']==(all(match) and all(size))
        report = dict(targets=sum(v['rows'] for v in self.report.values()),
                      exact_match_groups=self.matched,decisions_identical=True,
                      max_error=max(max(v['errors'].values()) for v in self.report.values()),
                      mutations=sum(v['mutations'] for v in self.report.values()),
                      unique_lookups=len(self.reader.cache))
        print('Independent audit',report,flush=True)
        path = out/'audit.json'
        record = dict(**report,cases=self.report)
        if path.exists():
            assert json.loads(path.read_text())==record
        else:
            path.write_text(json.dumps(record,indent=2)+'\n')
