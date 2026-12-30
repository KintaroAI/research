"""Recompute F431 from both readers' saved predictions and exact opening addresses."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from subword_common import write


def verify(out,*archives):
    info = load(out/'scores.json')
    assert digest(out/'setup.json')==info['setup'] and digest(out/'predictions.npz')==info['raw']
    for n,p in zip([415,423,420],archives,strict=True):
        assert load(out/'setup.json')[f'f{n}']==digest(p/'verified.json')
    raw = dict(np.load(out/'predictions.npz'))
    assert info['sentence']==sum(raw['sentence'])
    assert len(set(raw['chosen']))==128
    assert np.bincount(np.searchsorted([127,255],raw['chosen'])).tolist()==[32,32,64]
    draws = np.random.default_rng(4312).integers(128,size=(5000,128))
    def check(delta,summary):
        means = delta[draws].mean(-1)
        np.testing.assert_allclose([delta.mean(),*np.percentile(means,[2.5,97.5])],summary)
    wins = {}
    for case in ['Base']+[s+str(n) for n in [4096,16384,65536] for s in ['Lead','Gap']]:
        n = 1024 if case=='Base' else int(case.lstrip('LeadGp'))
        for arm in ['Dense','Learned']:
            r = info[case][arm]
            prefix = case+'_'+arm+'_'
            cue,q = raw[prefix+'cue'],raw[prefix+'q']
            assert np.array_equal(q,raw['q']+n-1024)
            assert np.array_equal(cue,raw['cue']+(n-1024 if 'Lead' in case else 0))
            arr = raw[prefix+'scores']
            contrast = arr[:,:,0]-arr[:,:,1]
            win = wins[case,arm] = ((contrast[:,0]>0)&(contrast[:,1]<0)).astype(int)
            shift = (contrast[:,0]-contrast[:,1])/2
            assert r['wins']==win.sum() and r['stayed']==(win*wins['Base',arm]).sum()
            np.testing.assert_allclose([shift.mean(),np.median(shift)],[r['mean'],r['median']])
            check(win-wins['Base',arm],r['change'])
            if arm=='Learned':
                opened = raw[prefix+'slots'].astype('i8')*8
                diff = cue[:,None,None,None,None]-opened
                hit = ((diff>=0)&(diff<8)).any(-1)
                assert np.array_equal(raw[prefix+'hit'],hit)
                some = hit.reshape(128,2,-1).any(-1)
                assert r['opened']==some.sum() and r['both']==some.all(-1).sum()
                assert r['solved_both']==sum(win*some.all(-1))
        check(wins[case,'Learned']-wins[case,'Dense'],info[case]['diff'])
    for arm in ['Learned','Dense']:
        need = wins['Base',arm].sum()
        ok = wins['Gap65536',arm].sum()>=need*.5 and wins['Lead65536',arm].sum()>=need*.8
        assert info['decision'][arm]==('success' if ok else 'negative')
    adv = 'neither'
    for name,direction in [('Learned',1),('Dense',-1)]:
        if (min(direction*np.array(info['Gap65536']['diff']))>0
                and direction*info['Gap65536']['diff'][0]>=.1
                and direction*info['Lead65536']['diff'][0]>=-.05):
            adv = name
    assert adv==info['decision']['advantage']
    write(out/'verified.json',info)
    print('CPU count agrees for exact group access, paired edits, intervals and decisions.')


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
