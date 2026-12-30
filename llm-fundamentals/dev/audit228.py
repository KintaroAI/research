"""F228. Reconstruct prompt bytes independently and recount saved score decisions."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np


def inputs(rows, records, report, ids):
    """Build an intact story from its original bytes, then overwrite two spans."""
    assert ids.shape == (len(rows),2,2,8192)
    for i,row in enumerate(rows):
        a,b = row['first'],row['target']
        assert row['page'] == a//128 and 16 <= row['page'] <= 47
        lo = row['report_row']*8192
        story = records[row['shard']][row['index']]['story'].strip().encode()
        prefix = report[lo:lo+row['start']-2]+b'\n\n'
        words = re.findall(rb'\b\w+\b', prefix.lower())
        counts = [words.count(n.lower().encode()) for n in row['pair']]
        assert counts == row['prefix_counts']
        raw = bytearray(prefix+story)
        word = row['pair'][row['original']].encode()
        n = len(word)
        assert a >= len(prefix) and raw[a:a+n] == raw[b:b+n] == word
        assert row['gap'] == b-a-n
        assert (256 <= row['gap'] <= 511 if row['group']==2 else row['group']==3 and row['gap']>=640)
        assert b+n-len(prefix) <= 2048 and b+n <= 8192
        raw = raw[:b+n].ljust(8192,b'\0')
        for j,first in enumerate(row['pair']):
            raw[a:a+n] = first.encode()
            for k,target in enumerate(row['pair']):
                raw[b:b+n] = target.encode()
                assert ids[i,j,k].tobytes() == raw


def recount(scores, saved):
    assert saved['n'] == len(scores)
    if not len(scores):
        return
    assert np.isfinite(scores).all()
    a,b,c,d = scores.reshape(-1,4).T
    assert saved['both'] == int(np.count_nonzero((a>b)&(d>c)))
    assert saved['reversed'] == int(np.count_nonzero((a<b)&(d<c)))
    assert abs(saved['correct_bits']+(a+d).mean()/2) < 1e-10
    assert abs(saved['swapped_bits']+(b+c).mean()/2) < 1e-10
    assert abs(saved['median']-np.median((a-b)+(d-c))/2) < 1e-10


def recount_gain(rows, a, b, result):
    def hits(scores):
        return np.flatnonzero((scores[:,0,0]>scores[:,0,1]) & (scores[:,1,0]<scores[:,1,1]))
    new,ref = [set(hits(x)) for x in (a,b)]
    assert (result['won'],result['shared'],result['lost']) == (len(new-ref),len(new&ref),len(ref-new))
    delta = np.array([(int(i in new)-int(i in ref)) for i in range(128)])
    bits = ((b[:,0,0]-a[:,0,0])+(b[:,1,1]-a[:,1,1]))/2
    order = np.array(sorted(range(128),key=lambda i:rows[i]['first']//128))
    choices = np.random.default_rng(228).integers(4,size=(5000,128))
    ids = order[choices+np.arange(128)//4*4]
    for values,stat,ci in ((delta,'gain','ci'),(bits,'bit_change','bit_ci')):
        assert abs(result[stat]-values.mean()) < 1e-10
        np.testing.assert_allclose(result[ci],np.quantile(values[ids].mean(1),(.025,.975)),atol=1e-10,rtol=0)
    assert len(ref)>=80
    return len(new)/len(ref)>=.8


def check(out):
    def read(name):
        return json.loads((out/(name+'.json')).read_bytes())
    def digest(name):
        return sha256((out/(name+'.json')).read_bytes()).hexdigest()
    setup,raw = read('setup'),read('verified')
    assert digest('scores') == digest('verified') and raw['setup'] == digest('setup')
    assert setup['dense'] == digest('dense')
    rows = setup['rows']
    assert len(rows) == 256 and len({r['doc'] for r in rows}) == 256
    passes = {name:[] for name in ('Fold128','Front64')}
    for seed in ('1461','1462'):
        results = raw['results'][seed]
        assert results['Dense'] == read('dense')[seed]
        baseline = np.asarray(results['Dense']['scores'])
        for arm in ('Dense',*passes):
            fit = results[arm]
            assert fit['timing']['seconds']>0 and fit['timing']['peak_mib']>0
            all_scores = np.asarray(fit['scores'])
            assert all_scores.shape == (256,2,2)
            for gap,start in (('medium',0),('far',128)):
                r = rows[start:start+128]
                source = np.array([x['first']//128 for x in r])
                assert np.array_equal(np.sort(source),np.repeat(range(16,48),4))
                assert all(x['group']==(2 if gap=='medium' else 3) for x in r)
                cur, ref = all_scores[start:start+128], baseline[start:start+128]
                record = fit[gap]
                recount(cur,record)
                prior = np.array([sum(x['prefix_counts'])>0 for x in r])
                for name,mask in [('prior',prior),('clear',~prior)]+[
                        (f'Q{i+1}',source//8==i+2) for i in range(4)]:
                    recount(cur[mask],record['groups'][name])
                if arm=='Dense':
                    assert record['both']>=80 and record['median']>0
                    assert all(record['groups'][f'Q{i+1}']['both']>=16 for i in range(4))
                else:
                    comparison = fit['comparison'][gap]
                    recall = recount_gain(r,cur,ref,comparison)
                    ok = recall and record['median']>0
                    assert comparison['passed']==ok
                    passes[arm].append(ok)
    assert raw['summary']['passed']=={k:all(v) for k,v in passes.items()}
    assert raw['summary']['decision']==('success' if all(passes['Fold128']) else 'negative')
    print('F228 independent recount passed',raw['summary'])


if __name__=='__main__':
    check(Path(sys.argv[1]))
