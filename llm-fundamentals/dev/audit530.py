"""Independent CPU recount of F530 edits, evidence, addresses and trial identities."""
from pathlib import Path
import sys
import numpy as np
from audit444 import walk
from subword_common import digest,load,HERE

eq = np.testing.assert_array_equal
CASES = ('Lead','Gap','Agree','Conflict')
POLICIES = ('Local','Always','Learned','Guard','Exchanged')


def edits(a,f516):
    with np.load(f516/'outputs.npz') as f:
        for key in f.files:
            if key in a:
                eq(f[key],a[key])
        x = f['Lead_ids']
        cue = f['Lead_cue']
        eq(a['copy'],np.random.default_rng(5301).integers(256,1024,384)*8+(cue&7))
        centers = a['copy']
        for case in ('Agree','Conflict'):
            eq(a[case+'_q'],f['Lead_q'])
            y = a[case+'_ids']
            for i,(earlier,later) in enumerate(zip(centers,cue,strict=True)):
                eq(x[i,:,:earlier-24],y[i,:,:earlier-24])
                eq(x[i,:,earlier+25:],y[i,:,earlier+25:])
                new = y[i,:,earlier-24:earlier+25]
                old = x[i,:,later-24:later+25]
                eq(new,old if case=='Agree' else old[::-1])
                eq(np.flatnonzero(y[i,0]!=y[i,1]),[earlier,later])
                assert 2048<=earlier<8192 and later+24<f['Lead_q'][i]-31
    eq(a['Agree_ids']!=a['Conflict_ids'],
       np.broadcast_to(np.arange(16384)==a['copy'][:,None,None],x.shape))


def positions(a,c,lex,old):
    x,q = a[c+'_ids'],a[c+'_q']
    pos,off,near,ends = [a[c+'_'+key] for key in ('positions','borders','near','ends')]
    remote,local = a[c+'_remote'],a[c+'_local']
    labels,full = lex
    best = []
    for i,history in enumerate(x):
        lo,hi = off[i:i+2]
        u,v = ends[i:i+2]
        prefix = history[:,:q[i]+1]
        for sample in prefix:
            ids = np.flatnonzero((labels[sample[:-1]]>0)&full[sample[1:]])
            ids = ids[ids>=24]
            eq(pos[lo:hi],ids[ids<=q[i]-512])
            eq(near[u:v],ids[(ids>q[i]-512)&(ids<=q[i]-56)])
        best.append(local[u:v].max() if v>u else -2.)
        if c!='Gap':
            assert a['Lead_cue'][i] in near[u:v]
        if c in ('Agree','Conflict'):
            assert a['copy'][i] in pos[lo:hi]
            query = a['Agree_queries'][i]
            bank = a['Agree_keys'][lo:hi]
            eq(near[u:v],old['Lead16384_near'][u:v])
            assert max(abs(bank@query-remote[lo:hi]))<2.e-6
            assert max(abs(a['Agree_recent_keys'][u:v]@query-local[u:v]))<2.e-6
            order,work = walk(bank,query,'Group',0)
            eq(a[c+'_top'][i],lo+order)
            assert work==a[c+'Group_work'][i]
            copy = remote[lo:hi][pos[lo:hi]==a['copy'][i]]
            same = local[u:v][near[u:v]==a['Lead_cue'][i]]
            assert np.max(abs(copy-same))<=1.e-5
        else:
            assert old[c+'16384_tree'][i]==a[c+'_top'][i,0]
        assert np.all((a[c+'_top'][i]>=lo)&(a[c+'_top'][i]<hi))
    top = a[c+'_top'][:,0]
    eq(pos[top],a[c+'_proposal'])
    src,dst,slot = a[c+'Group_address'].T
    eq(src,pos[top]//8*8)
    eq(dst,q-128)
    eq(slot<0,src>=q//128*128-512)
    for key in ('first','scores'):
        eq(a[c+'Age4_'+key][slot<0],a[c+'Group_'+key][slot<0])
    return remote[top].astype('f8')-np.asarray(best,dtype='f8')>1.e-5


def recount(a,c,k):
    use = a[c+'_calls'][k].astype(int)
    def selected(attr):
        records = np.stack([a[c+name+'_'+attr] for name in ('Age4','Group')],1)
        return records[np.arange(384),use]
    y = selected('scores')
    assert y.shape==(384,2,2) and np.isfinite(y).all()
    signs = y.diagonal(axis1=1,axis2=2)-y[:,:,::-1].diagonal(axis1=1,axis2=2)
    first = selected('first')
    correct = first==a['tgt']
    return dict(wins=(signs>0).all(1),reverse=(signs<0).all(1),first=correct,
                both=correct.all(1),foil=(first==a['tgt'][:,::-1]).all(1))


def changes(v,ref,mask):
    row = {}
    for key in ('wins','both'):
        current = v[key][mask]
        old = ref[key][mask]
        held = np.dot(current.astype(int),old)
        row[key] = dict(kept=held,lost=sum(old)-held,gained=sum(current)-held)
    return dict(row,reversed=sum(v['reverse'][mask]&ref['wins'][mask]),
                both_to_foil=sum(v['foil'][mask]&ref['both'][mask]),
                first_to_wrong=(~v['first'][mask]&ref['first'][mask]).sum())


def measure(a,r):
    all_rows = np.ones(384,dtype=bool)
    hits = a['Conflict_proposal']//8==a['copy']//8
    exact = a['Conflict_proposal']==a['copy']
    assert hits.sum()>=30 and sum(hits&a['Conflict_calls'][2])>=24
    bank = {c:[recount(a,c,j) for j in range(5)] for c in CASES}
    for c in CASES:
        p = r['panels'][c]
        assert p['eligible']==len(a[c+'_positions']) and p['near']==len(a[c+'_near'])
        assert p['scores']==sum(a[c+'Group_work'])
        assert p['fallback']==sum(a[c+'Group_address'][:,2]<0)
        for i,name in enumerate(POLICIES):
            v = bank[c][i]
            call = a[c+'_calls'][i]
            search = call if i<3 else a[c+'_calls'][2]
            row = dict(calls=sum(call),local=changes(v,bank[c][0],all_rows),
                       scores=sum(a[c+'Group_work'][search]),rescores=sum(search) if i>2 else 0,
                       local_scores=sum(np.diff(a[c+'_ends'])[search]) if i>2 else 0)
            row.update({k:m.sum() for k,m in v.items()})
            if c in ('Agree','Conflict'):
                assert p['exact']==sum(exact) and p['group']==sum(hits)
                row.update(exact_calls=sum(call&exact),group_calls=sum(call&hits),
                           original=changes(v,bank['Lead'][i],all_rows),
                           original_local=changes(v,bank['Lead'][0],all_rows),
                           served=changes(v,bank[c][0],call&hits))
            if c=='Conflict':
                for key,m in [('agree',all_rows),('on_target',hits),('off_target',~hits),('served_agree',hits&call)]:
                    row[key] = changes(v,bank['Agree'][i],m)
            assert row==p[name],(c,name,row,p[name])
    retention = []
    for c in ('Conflict','Lead','Gap'):
        for k in ('wins','both'):
            ref = bank[c][2 if c=='Gap' else 0][k]
            retention.append([sum(ref&bank[c][3][k]),sum(ref)])
    eq(retention,r['retention'])
    ix = np.random.default_rng(5303).choice(384,(5000,384))
    for k in ('wins','both'):
        delta = bank['Conflict'][3][k].astype(int)-bank['Conflict'][2][k]
        for view,x in [('kept',delta*bank['Conflict'][0][k]),('all',delta)]:
            eq(r['gain'][k][view],[sum(x),*np.quantile(x[ix].sum(1),[.025,.975])])
    diff = r['gain']['wins']['kept']
    point = diff[0]>=10 and all(n>0 and win>=.9*n for win,n in retention)
    assert r['decision']==('negative' if not point else 'success' if diff[1]>0 else 'inconclusive')


def main(out,*paths):
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert r['raw']==digest(out/'outputs.npz')
    cfg = load(out/'setup.json')
    for mod,h in cfg['code'].items():
        assert h==digest(HERE/(mod+'.py'))
    for i,n in [(7,441),(10,452),(-2,516),(-1,525)]:
        assert cfg['f'+str(n)]==digest(paths[i]/'verified.json')
    a = dict(np.load(out/'outputs.npz'))
    edits(a,paths[-2])
    with np.load(paths[7]/'pairs.npz') as names:
        lex = names['labels'],names['complete']
    with np.load(paths[10]/'outputs.npz') as ref,np.load(paths[-1]/'outputs.npz') as caller:
        assert cfg['threshold']==np.percentile(caller['cal_learned'],87)
        for c in CASES:
            allow = positions(a,c,lex,ref)
            original = 'Gap' if c=='Gap' else 'Lead'
            eq(a[c+'_logits'],caller[original+'_learned'][:,0])
            trigger = a[c+'_logits']>cfg['threshold']
            passed = trigger&allow
            permutation = np.random.default_rng(5302).permutation(np.flatnonzero(trigger))
            moved = np.zeros(384,dtype=bool)
            moved[trigger] = passed[permutation]
            eq(a[c+'_calls'],np.stack([np.zeros(384),np.ones(384),trigger,passed,moved]))
            print(c,'candidate eligibility, costs and call decisions reconstructed')
    eq(a['Conflict_calls'],a['Agree_calls'])
    eq(a['Conflict_proposal'],a['Agree_proposal'])
    measure(a,r)
    print('F530 adversarial construction, exposure, paired changes and decisions verified')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
