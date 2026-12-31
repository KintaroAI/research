"""F489. CPU reconstruction from traced groups, leaf scores and the two frozen archives."""
from pathlib import Path
import sys
import numpy as np

from audit257 import load,digest


def paired(diff):
    sample = np.random.default_rng(4891).integers(128,size=(5000,128))
    return [int(diff.sum()),*np.quantile(diff[sample].sum(1),[.025,.975])]


def main(out,*args):
    cfg = load(out/'setup.json')
    summary = load(out/'verified.json')
    assert summary==load(out/'scores.json')
    assert digest(out/'setup.json')==summary['setup']
    assert digest(out/'outputs.npz')==summary['raw']
    for n,root in zip((415,423,420,431,438,461),args,strict=True):
        assert cfg['f'+str(n)]==digest(root/'verified.json')
    all_results = np.load(out/'outputs.npz')
    base = np.load(args[-2]/'outputs.npz')
    trained = {k:np.load(args[-1]/f'Learned{label}.npz')
               for k,label in [('Relay','Address'),('Displaced','Offset')]}
    eq = np.testing.assert_array_equal
    for n,goal in [('4096',25),('16384',15)]:
        total = 0
        for side in ('Lead','Gap'):
            name = side+n
            table = summary['actual'][name]
            data = {k[len(name)+1:]:all_results[k] for k in all_results.files if k.startswith(name+'_')}
            cue,pos = data['cue'][:,None],data['q'][:,None]
            eq(cue[:,0],base[name+'_Exact_cue'])
            eq(pos[:,0],base[name+'_Exact_q'])
            eq(data['Freescores'],base[name+'_Score_scores'])
            eq(data['Knownscores'],base[name+'_Exact_scores'])
            eq(data['Senderscores'],trained['Relay'][name+'_scores'])
            for k,z in trained.items():
                groups = z[name+'_slots'][:,:,3,0,:]
                leaves = (groups.astype('i8')[:,:,:,None]*8+np.arange(8)).reshape(128,2,64)
                eq(leaves,data[k+'leaves'])
                assert np.isfinite(data[k+'weight']).all()
                for (i,j),winner in np.ndenumerate(data[k+'where']):
                    allowed = [(v,-p) for v,p in zip(data[k+'weight'][i,j],leaves[i,j],strict=True)
                               if p<pos[i,0]]
                    assert winner==(-max(allowed)[1] if allowed else pos[i,0])
            pick = data['Relaywhere']
            neighbor = pick+np.where((pick//32)%2==1,-32,32)
            eq(data['Nearbywhere'],np.where(neighbor<=pos,neighbor,pick))
            assert table['unchanged']==(neighbor>pos).sum()
            wins = {}
            for k in ('Free','Known','Sender','Relay','Displaced','Nearby'):
                s = data[k+'scores']
                wins[k] = (np.min(s[:,[0,1],[0,1]]-s[:,[0,1],[1,0]],1)>0).astype('i8')
                assert int(wins[k].sum())==table[k]['wins']
                if k in ('Free','Known','Sender'):
                    continue
                forced = data[k+'where']
                found = forced//8==cue//8
                assert table[k]['both']==found.all(1).sum() and table[k]['one']==found.sum()
                assert table[k]['exact']==(forced==cue).sum()
                assert (data[k+'parents']==forced[:,:,None,None,None]//8).any(-1).all()
                assert (data[k+'coverage']==pos[:,:,None,None]+1).all()
                eq(data[k+'work'],base[name+'_Score_work'])
            total = total+wins['Relay']-wins['Sender']
            for k in ('Free','Displaced','Nearby'):
                eq(table['changes'][k],paired(wins['Relay']-wins[k]))
        eq(table['combined'],paired(total))
        keep = summary['actual']['Lead'+n]
        preserve = keep['Relay']['wins']>=.9*keep['Free']['wins']
        enough = table['Relay']['both']>=32 and table['Relay']['wins']>=goal
        diffs = np.array(list(table['changes'].values()))
        enough = enough and diffs[:,0].min()>=10
        def classify(point,lower):
            if not point:
                return 'negative'
            return 'inconclusive' if lower<=0 else 'success'
        assert summary['decision'][n]==dict(interrupted=classify(enough,diffs[:,1].min()),
                joint=classify(enough and preserve,diffs[:,1].min()),
                versus_sender=classify(total.sum()>0,paired(total)[1]))
    print('F489 sender rank, address, displacement, recipient, paired counts and outcomes verified.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
