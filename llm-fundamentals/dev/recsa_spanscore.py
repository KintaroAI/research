"""F559. Verified address support, counts and paired whole-history comparisons."""
import torch
import numpy as np
import recsa_spanread as read
from recsa_contstory import GROUPS,Q,REPORT,EQ
from recsa_gridread import costs
from recsa_gridscore import row
from recsa_contmeasure import confidence
from recsa_deliver import address

METHODS = ('Eight',*read.ARMS)


def reach(panel,lex,chosen):
    coverage = {}
    for group in GROUPS:
        at = chosen[group].astype('i8')
        assert at.shape==(REPORT,len(Q)) and np.all(np.isin(at,24+((np.arange(1024)*2+1)*15696)//2048))
        parent,wide,slots,clock = [t.numpy() for t in read.layout(torch.from_numpy(at))]
        original = at//8*8
        size = np.where(wide,32,8)
        start = at//size*size
        for i in range(0,len(at),64):
            sl = slice(i,i+64)
            where = address(np.tile(Q,64),at[sl].ravel())
            EQ(where[:,2],parent[sl].ravel())
        boundaries = np.r_[0,read.PARENTS]
        assert (start>=boundaries[parent]).all() and (start+size<=boundaries[parent+1]).all()
        EQ(slots,start[...,None]+np.arange(32)%size[...,None])
        EQ(clock-slots,np.broadcast_to((Q-128-original)[...,None],slots.shape))
        assert np.all((clock>=0)&(clock<Q[None,:,None]))
        assert wide.mean()>=.90
        info = coverage[group] = dict(wide=int(wide.sum()),fallback=int((~wide).sum()),
                    span=int(size.sum()),compact=int(8*size.size))
        if group=='Interrupted':
            cue = panel['cue'][128:]
            hits = dict.fromkeys(METHODS,0)
            for i,j in zip(*np.nonzero(cue>=0)):
                a,b = panel['source'][128+i]
                source = np.arange(a,b-24)
                history = panel[group][128+i]
                good = source[(history[source]==panel['target'][128+i,j])&lex['complete'][history[source+1]]]
                assert good[-1]==cue[i,j]
                band = good[(good>=start[i,j])&(good<start[i,j]+size[i,j])]
                hits['Eight'] += int(np.any(good//8==at[i,j]//8))
                hits['Full'] += int(len(band)>0)
                hits['Mean'] += int(len(band)>0)
                hits['Stride'] += int(np.any(band%4==1) if wide[i,j] else len(band)>0)
            assert hits['Eight']==488 and hits['Full']>=hits['Eight']
            info['hits'] = hits
    return coverage


def decide(inter,delta,r,i):
    def verdict(ok,clear):
        return 'negative' if not ok else 'success' if clear else 'inconclusive'
    return dict(gain=verdict(inter[0]>=.001 and delta[0]>=.0005,min(inter[1],delta[1])>0),
                safety=verdict(min(r[0],i[0])>=-.001,min(r[1],i[1])>=-.001))


def evaluate(panel,word,earlier,now):
    draw = np.random.default_rng(5591).integers(REPORT,size=(5000,REPORT))
    repeat = panel['cue'][128:]>=0
    y = panel['target'][128:]
    records,gains = {},{}
    for group in GROUPS:
        old = word[group]
        cost = costs(now[group],old)
        prior = costs(earlier[group],old)
        baseline = old['loss'][:,0]
        top = old['top'][:,0]
        table = records[group] = {}
        g = gains[group] = {}
        for j,arm in enumerate(METHODS):
            data,source,a = (cost,now[group],j-1) if j else (prior,earlier[group],2)
            results = table[arm] = {}
            for offset,name in ((0,'raw'),(3,'floor')):
                gain = baseline-data[:,a+offset]
                results[name] = row(gain,top,source['top'][:,a+offset],y,repeat,draw)
            assert results['floor']['over']==0
            g[arm] = gain
            if j:
                results['extra'] = confidence(gain-g['Eight'],draw)
        for alt in ('Full','Stride'):
            table['Mean']['over'+alt] = confidence(g['Mean']-g[alt],draw)
    tests = records['criteria'] = {}
    source = {a:gains['Interrupted'][a]-gains['Removed'][a] for a in METHODS}
    for arm in METHODS:
        row_data = tests[arm] = dict(source=confidence(source[arm],draw))
        if arm=='Eight':
            continue
        margin = confidence(source[arm]-source['Eight'],draw)
        row_data.update(extra_source=margin,decision=decide(
           records['Interrupted'][arm]['extra'],margin,records['Removed'][arm]['floor']['saved'],
           records['Intact'][arm]['floor']['saved']))
    records['decision'] = tests['Full']['decision']
    return records
