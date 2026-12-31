"""F539. CPU view reconstruction, visible log probabilities and matched decisions."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from audit257 import digest,load
from subword_model import Reader

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00527-recsa-visible.json'
eq = np.testing.assert_array_equal
SETS = np.random.default_rng(5282).choice(192,(5000,192))
READ = ('Evidence','Exchanged','Combined','CombinedExchanged','Prior')
EXTRA = ('Alone','AloneExchanged')


def inputs(root,a,result):
    prefix = root/'exp_00528/001_openings'
    with np.load(prefix/'panel.npz') as p:
        ids = p['ids'][32:]
        for k in ('q','cue','tgt'):
            eq(a[k],p[k][32:])
    with np.load(root/'exp_00533/001_branchread/outputs.npz') as z:
        assert result['tree']==z['Residual_work'].sum()
        eq(a['finalists'],z['ResidualRaw_idx'])
        eq(a['positions'],z['positions'])
        for k in ('Raw','Key','ScanKey'):
            src = 'Residual'+k if k!='ScanKey' else k
            eq(a[k+'_choice'],z[src+'_idx'][:,0])
            for suffix in ('_scores','_first','_slots'):
                eq(a[k+suffix],z[src+suffix])
        for k in ('Oracle_scores','Oracle_first'):
            eq(a[k],z[k])
    idx = a['finalists']
    q = a['q']
    loc = a['positions'][idx]
    assert np.all(loc<=q[:,None]-512)
    labels = np.load(root/'exp_00441/001_locate/pairs.npz')['labels']
    windows = []
    for edit in (0,1):
        src = ids[np.arange(384)[:,None,None],edit,loc[:,:,None]+np.arange(-24,25)]
        target = ids[np.arange(384)[:,None],edit,q[:,None]-31+np.arange(32)]
        assert np.all(labels[src[:,:,24]]>0)
        windows.append((np.where(labels[src]>0,10000,src),np.where(labels[target]>0,10000,target)))
    eq(windows[0][0],windows[1][0])
    eq(windows[0][1],windows[1][1])
    with np.load(prefix/'outputs.npz') as z:
        eq(np.delete(windows[0][0],24,axis=2),z['key'][idx])
        eq(windows[0][1],z['query'])
        dot = (z['Hard_keys'][idx].astype(float)*z['Hard_queries'][:,None]).sum(2)/.07
        np.testing.assert_allclose(dot,a['cosine'],rtol=0,atol=1e-12)
        eq(z['value'][idx],a['scalar'])
    assert result['pieces']==(windows[0][1][:,4:]!=10000).sum()
    return windows[0]


def scores(root,a,bank,query,result):
    m = Reader().eval()
    m.load_state_dict(torch.load(root/'exp_00258/001_dense/terminal.pt',map_location='cpu',weights_only=True))
    assert result['storage']==sum(p.numel() for p in m.parameters())
    table = m.table.weight[:10000]
    inputs = torch.cat([table,table.mean(0,keepdim=True)])
    maxerr = 0.
    for handle,order in [('True',np.arange(384)),('Wrong',(np.arange(384)+192)%384)]:
        if handle=='Wrong':
            assert np.all((query[order]!=query).any(1))
        ids = np.concatenate([bank,np.repeat(query[order,None],8,axis=1)],axis=2)
        terms = a[handle+'_terms']
        for i in range(0,384,8):
            cut = slice(i,i+8)
            # Feed exactly the context preceding the last scored word, with no last word.
            x = torch.tensor(ids[cut].reshape(-1,81),dtype=torch.long)
            with sdpa_kernel(SDPBackend.MATH):
                h = m.hidden(inputs[x[:,:80]])[:,-28:]
            saved = torch.as_tensor(a[handle+'_states'][cut].reshape(-1,28,256))
            err = float((saved-h).abs().max())
            maxerr = max(err,maxerr)
            assert err<.001
            logits = saved@table.T
            t = x[:,-28:]
            raw = logits.double()
            logp = raw.gather(2,t.clamp_max(9999)[...,None])[:,:,0]-torch.logsumexp(raw,dim=2)
            logp[t==10000] = 0.
            result_terms = logp.numpy().reshape(-1,8,28)
            np.testing.assert_allclose(result_terms,terms[cut],atol=1.e-4,rtol=0)
        total = terms.sum(-1)
        eq(a[handle+'_score'],total-total.mean(1)[:,None])
    print('Visible hidden-state replay maximum absolute error',maxerr)
    c,v,r,s = a['cosine'],a['scalar'],a['True_score']/4,a['Wrong_score']/4
    for label,terms in dict(Raw=c,Key=c+v,Evidence=c+r,Exchanged=c+s,Combined=c+v+r,
                            CombinedExchanged=c+v+s,Alone=r,AloneExchanged=s,Prior=v).items():
        picks = np.argsort(-terms,kind='stable',axis=1)[:,0]
        eq(a[label+'_choice'],a['finalists'][np.arange(384),picks])


def counts(x):
    return [y.sum() for y in (x,x[::2],x[1::2])]


def paired(value,start):
    e,l = (value.astype(int)-start).reshape(-1,2).T
    def ci(x):
        return [x.sum(),*np.quantile(x[SETS].sum(1),(.025,.975))]
    return dict(retained=counts(value&start),lost=counts(~value&start),added=counts(value&~start),
                total=ci(e+l),early=ci(e),later=ci(l),difference=ci(e-l))


def outcomes(a,r):
    def both(k):
        scores = a[k+'_scores']
        return (scores[:,0,0]>scores[:,0,1])&(scores[:,1,1]>scores[:,1,0])
    usable = both('Oracle')&(a['positions'][a['finalists']]//8==a['cue'][:,None]//8).any(1)
    assert counts(usable)==[159,104,55]
    preds = {}
    actual = set()
    for k in ('Raw','Key','ScanKey',*READ,*EXTRA):
        loc = a['positions'][a[k+'_choice']]
        hit = loc-loc%8==a['cue']-a['cue']%8
        rec = dict(hit=hit,exact=loc==a['cue'])
        if k!='ScanKey':
            rec['changed'] = a[k+'_choice']!=a['Raw_choice']
        if k not in EXTRA:
            src,dst,slot = a[k+'_slots'].T
            eq(src,loc-loc%8)
            eq(dst,a['q']-128)
            eq(slot<0,src>=a['q']-a['q']%128-512)
            if k in READ:
                actual.update((i,j if p>=0 else -1) for i,(j,p) in enumerate(zip(src,slot)))
            correct = a[k+'_first']==a['tgt']
            win = both(k)
            rec.update(win=win,both=correct.all(1),first=correct,still_possible=usable&~hit,off=win&~hit)
            for s in ('_scores','_first'):
                eq(a[k+s][hit],a['Oracle'+s][hit])
        assert r['rows'][k]=={key:counts(val) for key,val in rec.items()}
        preds[k] = rec
    assert len(actual)==r['unique']
    for k,base in [('Evidence','Raw'),('Combined','Key')]:
        exchange = 'Exchanged' if k=='Evidence' else 'CombinedExchanged'
        for b in (base,exchange,'ScanKey'):
            assert counts(a[k+'_choice']!=a[b+'_choice'])==r['delta'][k][b]['choices']
            for item in ('win','both','hit'):
                assert paired(preds[k][item],preds[b][item])==r['delta'][k][b][item]
        for item,minimum in [('hit',10),('win',8)]:
            rows = [r['delta'][k][b][item] for b in (base,exchange)]
            meets = all(d['total'][0]>=minimum and d['later'][0]>=0 for d in rows)
            clear = all(d['total'][1]>0 for d in rows)
            assert r['decision'][k][item]==('negative' if not meets else 'success' if clear else 'inconclusive')


@torch.no_grad()
def main(out,root):
    torch.set_num_threads(2)
    r,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    assert digest(out/'outputs.npz')==r['raw']
    for k,sha in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==sha
    for n in (257,258,435,441,520,526,528,529,533):
        p = next((root/f'exp_{n:05d}').glob('001_*'))
        assert cfg['f'+str(n)]==digest(p/'verified.json')
    assert cfg['familiar'][0]>cfg['familiar'][1] and cfg['familiar'][0]>=103
    data = dict(np.load(out/'outputs.npz'))
    bank,query = inputs(root,data,r)
    scores(root,data,bank,query,r)
    outcomes(data,r)
    print('CPU replay of source isolation, scorer states, choices and paired outcomes passed')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
