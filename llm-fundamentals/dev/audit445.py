"""CPU audit for F445 copied context and two-way decisions."""
import sys
from pathlib import Path
import numpy as np
from audit257 import digest,load


def audit(out,source):
    result = load(out/'verified.json')
    assert result==load(out/'scores.json')
    assert result['raw']==digest(out/'outputs.npz') and result['setup']==digest(out/'setup.json')
    assert load(out/'setup.json')['f441']==digest(source/'verified.json')
    archive = dict(np.load(out/'outputs.npz'))
    old = dict(np.load(source/'outputs.npz'))
    draws = np.random.default_rng(4412).integers(128,size=(5000,128))
    for name in ('Lead4096','Gap4096','Lead16384','Gap16384'):
        p = name+'_'
        cue,addr,q = [old[p+k] for k in ('cue','positions','q')]
        correct = addr[old[p+'Learned_index'][:,0]]
        wrong = addr[old[p+'Shift_index'][:,0]]
        x = archive[p+'source']
        np.testing.assert_array_equal((x[:,0]!=x[:,1]).argmax(1),cue)
        assert result[name]['exact']==sum(correct==cue)
        answers = {}
        for arm in ['Recent','Wrong','Single','Forced','Copy']+(['Supplied'] if name.startswith('Gap') else []):
            if arm=='Forced':
                score = old[p+'Learned_scores']
            else:
                score = archive[p+arm+'_scores']
                instructions = archive[p+arm+'_inputs']
                for i,stop in enumerate(q+1):
                    ids = x[i,:,stop-1024:stop].copy()
                    if arm!='Recent':
                        j = (wrong if arm=='Wrong' else cue if arm=='Supplied' else correct)[i]
                        assert j+24<stop-32
                        if arm=='Single':
                            ids[:,-57] = x[i,:,j]
                        else:
                            ids[:,-81:-32] = x[i,:,j-24:j+25]
                    np.testing.assert_array_equal(ids,instructions[i])
            w = ((score[:,0,0]>score[:,0,1])&(score[:,1,1]>score[:,1,0])).astype(int)
            answers[arm] = w
            assert result[name][arm]==dict(wins=w.sum(),success_exact=w[correct==cue].sum())
        for arm in answers.keys()-{'Copy'}:
            diff = answers['Copy']-answers[arm]
            assert result[name]['change'][arm]==[diff.sum(),*np.quantile(diff[draws].sum(1),[.025,.975])]
    a = result['Gap4096']['change']
    lead = result['Lead4096']
    ok = (a['Forced'][0]>=8 and a['Wrong'][0]>=10 and
          lead['Copy']['wins']>=.9*lead['Forced']['wins'] and result['Gap16384']['change']['Forced'][0]>=0)
    copy = 'negative' if not ok else 'inconclusive' if min(a['Forced'][1],a['Wrong'][1])<=0 else 'success'
    adjacent = 'negative' if a['Single'][0]<5 else 'inconclusive' if a['Single'][1]<=0 else 'success'
    assert result['decision']==dict(copy=copy,neighbors=adjacent)
    print('Independent CPU splice checks, strict answers and contrasts all passed.')


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[-1]))
