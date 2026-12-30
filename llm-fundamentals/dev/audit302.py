"""F302 independent CPU audit. Use F297 dual projections and explicit 2 by 2 assignments."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
import audit285 as labels
import audit297 as dual

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00290-subword-roletransfer.json'
ARMS = ('Reference','Uniform','Freeze')
ORDINARY = ('Expanded','Stored','Retyped','Located','Isolated','Direct','Transfer')
EXTRA = ('LegacyExpanded','LegacyIsolated')
eq = np.testing.assert_array_equal
close = labels.close


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def bindings(out,f257,f263,f285,f296,f297,f300):
    meta = load(out/'setup.json')
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert meta['spec_sha256']==digest(SPEC) and spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for gate,obs in zip(spec['input']+spec['control']+spec['measurement'],meta['observations'],strict=True):
        assert gate['metric']==obs['metric'] and gate['group']==obs['group']
        assert gate['min_count']<=obs['count'] and gate['limit']==obs['value']==0
    for name,h in meta['code'].items():
        assert digest(HERE/(name+'.py'))==h
    assert set(r['raw'])=={a+'-'+k for a in ARMS for k in ('fit','packets','votes','margins','fields')}
    for k,h in r['raw'].items():
        assert digest(out/(k+'.npz'))==h
    previous = {}
    for n,path in ((257,f257),(263,f263),(285,f285),(296,f296),(297,f297),(300,f300)):
        assert digest(path/'verified.json')==meta['f'+str(n)]
        data = previous[n] = load(path/'verified.json')
        assert data==load(path/'scores.json') and data['setup']==digest(path/'setup.json')
        cfg = load(path/'setup.json')
        for key in ('f257','f263','f285','f297'):
            if key in cfg:
                assert cfg[key]==meta[key]
        if n==257:
            for key,h in cfg['artifacts'].items():
                assert digest(path/key)==h
        else:
            assert cfg['device']==meta['device'] and '4090' in meta['device']
        for key in {285:['panel','read-F263','keys-F263'],297:['fit','scores-F263','keys-F263'],
                    300:['wire','margins','votes']}.get(n,[]):
            assert digest(path/(key+'.npz'))==data['raw'][key]
    for name in ARMS:
        ref = name=='Reference'
        upd = previous[263]['updates']['Mean'] if ref else previous[296]['updates'][name]
        file = f263/'Mean.pt' if ref else f296/(name+'.pt')
        assert digest(file)==upd['weights']==meta['weights'][name]
        assert meta['steps'][name]==r['steps'][name]==upd['steps']
    return r,previous


def markers(f296,prior,pieces,info):
    assert len(info)==4
    for name in ('F259',*ARMS):
        file = f296/(name+'-markers.npz')
        assert digest(file)==prior['markers'][name]
        with np.load(file) as data:
            pred = data['pred']
        assert pred.shape==(10000,4,8)
        for actor in labels.ACTORS:
            j = pieces.index((' '+actor).encode())
            assert info[name][actor]==np.count_nonzero(pred[j]==j)


def fields(a,wire,flags,pieces,report):
    """Use literal slot bytes and actor order independent of the runner's parser."""
    for s in 'qpe':
        orig = labels.target(a,s,a[s])
        decoded = wire['read_'+s]
        assert decoded.dtype==np.uint16 and decoded.shape==a[s].shape and decoded.max()<10000
        rows = labels.target(a,s,decoded)
        i = 1 if s=='q' else 4
        voice = ((b' gave',b' to'),(b' got',b' from')) if i==1 else (
            (b' handed',b' to'),(b' received',b' from'))
        stats = {name:[0,0] for name in labels.ACTORS}
        fresh = []
        for truth,got in zip(orig,rows,strict=True):
            expected = labels.parsed(truth,s,pieces)
            actual = labels.parsed(got,s,pieces)
            assert expected is not None
            verb = pieces[got[i+1]],pieces[got[i+5]]
            actors = tuple(pieces[got[j]] for j in (i,i+6))
            if verb==voice[1]:
                actors = actors[::-1]
            who = tuple((' '+x).encode() for x in expected[:2])
            role = verb in voice and actors==who
            ok = truth==got
            for slot in (i,i+6):
                name = pieces[truth[slot]].decode().strip()
                stats[name][0] += 1
                stats[name][1] += int(ok[slot])
            fresh.append([expected==actual,actual is None,role,ok[i+4],verb in voice,ok[i],ok[i+6],ok.all()])
        bits = np.array(fresh)
        assert flags[s].dtype==bool
        eq(bits,flags[s])
        names = ('arguments','invalid','roles_only','noun_slot','syntax','first','last','exact')
        rec = report[s]
        assert len(bits)==rec['n'] and bits[:,0].sum()==rec['correct']
        close(bits.mean(0),[rec[k] for k in names])
        close([(rows==orig).mean(),(decoded==a[s]).mean()],[rec['event_tokens'],rec['tokens']])
        assert rec['names']=={k:dict(n=v[0],correct=v[1]) for k,v in stats.items()}


def vectors(packet):
    assert packet.dtype==np.uint8 and packet.shape==(len(packet),1024)
    values = np.ascontiguousarray(packet).view('<f2').astype(np.float64)
    assert np.isfinite(values).all() and np.max(np.abs(np.linalg.norm(values.reshape(-1,256),axis=1)-1))<.001
    return values


def fidelity(a,wire,rec):
    sequence = np.arange(len(a['p'])),a['positions']
    original,opened = [vectors(wire[k]).reshape(-1,4,512) for k in ('Stored','Expanded')]
    eq(wire['Stored'].reshape(-1,4,1024)[sequence][a['pi']],wire['e'][a['ei']])
    for i in range(4):
        background = original[a['positions']==i][:,np.arange(4)!=i]
        assert (background==background[:1]).all()
    normalize = lambda x: x/np.linalg.norm(x,axis=-1,keepdims=True)
    cosine = np.einsum('ijk,ijk->ij',normalize(original),normalize(opened))
    hit = (wire['read_p']==a['p']).reshape(-1,4,16)[sequence]
    close([cosine.mean(),cosine[sequence].mean(),hit.mean(),hit.all(1).mean()],
          [rec[k] for k in ('cosine','event_cosine','token','exact')])


def assignment(sim,q,p):
    """Gather assigned and crossed pairs directly from physical rows and columns."""
    rows = np.arange(len(q))
    def cell(i,j):
        return sim[:,rows,(q==i).argmax(1),(p==j).argmax(1)]
    scores = []
    for j in (0,1):
        k = j+2
        scores.append((cell(j,j)+cell(k,k)-cell(j,k)-cell(k,j))/2)
    return np.stack(scores,axis=2)


def check_scores(sim,oq,op,recorded,credit,assisted):
    gap = dual.gap(sim,oq,op)
    np.testing.assert_allclose(gap,recorded,rtol=1e-8,atol=1e-8)
    eq(dual.votes(recorded),credit)
    eq(dual.votes(gap),credit)
    pair = assignment(sim,oq,op)
    combined = (recorded[...,:2]+recorded[...,2:]).sum(2)/4
    np.testing.assert_allclose(pair,combined,rtol=1e-8,atol=1e-8)
    eq(dual.votes(combined),assisted)
    eq(dual.votes(pair),assisted)


def replay(a,fit,bank,packets,legacy,gaps,votes):
    """Fit with signed row sums. Solve for the evaluation vectors, then form compatibility."""
    assert set(gaps)==set(ORDINARY+EXTRA)
    assert set(votes)==set(gaps)|{k+'_pair' for k in gaps}
    assert set(packets)=={'q','p','e','Stored','Expanded','Retyped','read_p','read_q','read_e'}
    assert set(bank)==set(legacy)==set('qpe')
    for k,margin in gaps.items():
        assert margin.shape==(9,1536,2,4) and margin.dtype==np.float64 and np.isfinite(margin).all()
        assert votes[k].shape==margin.shape and votes[k+'_pair'].shape==(9,1536,2)
        assert votes[k].dtype==votes[k+'_pair'].dtype==np.uint8
    test = {s:vectors(packets[s]) for s in 'qpe'}
    children = {k:vectors(packets[k]).reshape(-1,4,512) for k in ('Stored','Expanded','Retyped')}
    sources = [{s:vectors(data[s]) for s in 'qpe'} for data in (bank,legacy)]
    for h in range(8):
        where = np.flatnonzero(a['cells'][:,1]==h)
        assert len(where)==192
        grammar = a['cells'][where,2:4]
        qi,pi,ei = [a[s+'i'][where] for s in 'qpe']
        def verify(k,score):
            check_scores(score,a['oq'][where],a['op'][where],gaps[k][:,where],
                         votes[k][:,where],votes[k+'_pair'][:,where])
        for prefix,data in zip(('','Legacy'),sources,strict=True):
            def project(s,uses):
                return dual.fitted_projection(data[s],fit[s+'meta'],fit['shuffles'][:,'qpe'.index(s)],
                                              h,uses)
            query, = project('q',[(test['q'],qi)])
            def combine(target):
                return dual.compatibility(query,target,grammar)[0][9:18]
            paths = ('Expanded',) if prefix else ('Expanded','Stored','Retyped')
            targets = [(test['e'],ei)]
            targets += [(children[k][:,j],pi) for k in paths for j in range(4)]
            if not prefix:
                targets.append((test['p'],pi))
                passage, = project('p',[(test['p'],pi)])
                verify('Direct',combine(passage))
            e = project('e',targets)
            verify(prefix+'Isolated',combine(e[0]))
            for j,k in enumerate(paths):
                parts = [combine(v) for v in e[1+4*j:5+4*j]]
                verify(prefix+k,sum(parts))
                if k=='Expanded' and not prefix:
                    selected = np.stack([parts[pos][:,i] for i,pos in enumerate(a['cells'][where,4])],axis=1)
                    verify('Located',selected)
            if not prefix:
                verify('Transfer',combine(e[-1]))
    eq(votes['Stored_pair'],votes['Isolated_pair'])
    eq(votes['Stored'][:,:,0],votes['Isolated'][:,:,0])


def rates(draws,x,report):
    rows = x.reshape(1536,-1).mean(1)
    labels.grouped(rows,report)
    labels.confidence(draws,rows,report)
    close(rows.reshape(-1,4)[:,[1,3]].mean(),report['withheld'])
    if x.ndim==3:
        assert x.shape==(1536,2,4)
        close(x.mean((0,2)),[report['forward'],report['backward']])


def decisions(draws,votes,arm):
    primary = arm['ordinary']
    legacy = arm['legacy']
    expanded = votes['Expanded'][0]/2
    for k in ORDINARY+EXTRA:
        all_scores = votes[k]/2
        report = (primary['scores'] if k in ORDINARY else legacy)[k]
        rates(draws,all_scores[0],report)
        close(all_scores[1:].mean((1,2,3)).max(),report['damaged_max'])
        assert report['ties']==(all_scores[0]==.5).sum()
        assisted = votes[k+'_pair']/2
        item = arm['assisted'][k]
        rates(draws,assisted[0],item)
        close(assisted[1:].mean((1,2)).max(),item['damaged_max'])
        assert item['ties']==(assisted[0]==.5).sum()
        labels.confidence(draws,assisted[0].mean(1)-all_scores[0].mean((1,2)),item['over_ordinary'])
        if k in EXTRA:
            view = k.removeprefix('Legacy')
            labels.confidence(draws,(votes[view][0]/2-all_scores[0]).mean((1,2)),legacy['refit_gain_'+view])
        elif k!='Expanded':
            diff = (expanded-all_scores[0]).mean((1,2))
            labels.confidence(draws,diff,primary['paired'][k])
            labels.confidence(draws,diff.reshape(-1,4)[:,[1,3]].ravel(),primary['held'][k])
    located = (votes['Expanded_pair'][0]/2-votes['Located_pair'][0]/2).mean(1)
    labels.confidence(draws,located,arm['assisted_over_located'])
    rec = primary['scores']['Expanded']
    checks = dict(total=rec['estimate']>=.8,position=all(x>=.75 for x in rec['position']),
                  order=rec['same']>=.75 and rec['opposite']>=.75,
                  direction=rec['forward']>=.75 and rec['backward']>=.75,
                  shuffle=rec['estimate']-rec['damaged_max']>=.05,
                  direct=primary['paired']['Direct']['ci95'][0]>0,
                  transfer=primary['paired']['Transfer']['ci95'][0]>0)
    assert checks==primary['checks']
    assert primary['decision']==('success' if all(checks.values()) else 'negative')
    assert primary['secondary']==(rec['forward']>.5 and rec['backward']>.5 and primary['held']['Direct']['ci95'][0]>0)


def destinations(a,s):
    indices = np.empty((1536,4),dtype=np.int64)
    indices[np.arange(1536)[:,None],a['oq' if s=='q' else 'op']] = a[s+'i']
    eq(np.bincount(indices.ravel()),np.full(len(a[s]),indices.size//len(a[s])))
    return indices


def outcomes(a,draws,flags,votes,summary):
    query = flags['q'][destinations(a,'q'),0]
    passage = flags['p'][destinations(a,'p'),0]
    rates(draws,passage,summary['arguments'])
    expanded = votes['Expanded'][0]/2
    ok = np.stack([passage,query],axis=1)
    joint = np.where(ok,expanded,0.)
    rates(draws,joint,summary['joint'])
    close(np.mean(ok)*.5,summary['joint']['uniform'])
    labels.confidence(draws,(joint-ok*.5).mean((1,2)),summary['joint']['gain'])
    return dict(arguments=flags['p'][:,0],roles_only=flags['p'][:,2],expanded=expanded,joint=joint)


def compare(a,draws,base,data,paired):
    for k in ('arguments','roles_only'):
        before,after = base[k],data[k]
        diff = after.astype('i4')-before.astype('i4')
        rates(draws,diff[destinations(a,'p')],paired[k])
        assert paired[k]['fixed']==int((diff>0).sum()) and paired[k]['damaged']==int((diff<0).sum())
    for k in ('expanded','joint'):
        rates(draws,data[k]-base[k],paired[k])


def judgment(steps,diff,summary):
    x,y = diff['arguments'],diff['expanded']
    checks = dict(completed=steps==30000,arguments=x['estimate']>=.1,expanded=y['estimate']>=.05,
                  direction=min(summary['forward'],summary['backward'])>.5,
                  order=min(summary['same'],summary['opposite'])>.5,withheld=summary['withheld']>.5,
                  damaged=summary['estimate']>=summary['damaged_max']+.05-1.e-12)
    decision = 'negative'
    if not checks['completed']:
        decision = 'inconclusive'
    elif all(checks.values()):
        decision = 'success' if min(x['ci95'][0],y['ci95'][0])>0 else 'inconclusive'
    checks.update(argument_bound=x['ci95'][0]>0,expanded_bound=y['ci95'][0]>0)
    return dict(checks=checks,decision=decision)


def reference(f285,f297,f300,prior,packets,bank,gaps,votes,summary):
    assert summary['weights']==prior[297]['weights']['F263']['held']
    with np.load(f285/'keys-F263.npz') as test,np.load(f285/'read-F263.npz') as readout:
        for s in 'qpe':
            eq(packets[s],test[s])
            eq(packets['read_'+s],readout[s])
    with np.load(f297/'keys-F263.npz') as train,np.load(f297/'scores-F263.npz') as scores:
        for s in 'qpe':
            eq(bank[s],train[s])
        for i,k in enumerate(('Direct','Isolated','Transfer')):
            eq(votes[k],scores['credit'][0,i,9:18])
    for k in ('Expanded','Isolated'):
        eq(votes[k],votes['Legacy'+k])
    with np.load(f300/'wire.npz') as wire:
        for k in wire:
            eq(wire[k],packets['read_p' if k=='decoded' else k])
    with np.load(f300/'margins.npz') as saved,np.load(f300/'votes.npz') as prior_votes:
        for k in saved:
            np.testing.assert_allclose(saved[k],gaps[k],atol=1e-10,rtol=1e-10)
        for k in prior_votes:
            eq(prior_votes[k],votes[k])
    assert summary['fidelity']==prior[300]['fidelity']
    assert all(prior[300][k]==row for k,row in summary['ordinary'].items())


def check(out,f257,f263,f285,f296,f297,f300):
    result,prior = bindings(out,f257,f263,f285,f296,f297,f300)
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    markers(f296,prior[296],pieces,result['markers'])
    a = read(f285/'panel.npz')
    fit = read(f297/'fit.npz')
    dual.check_fit(fit,a,f257)
    legacy = read(f297/'keys-F263.npz')
    draws = dual.draws()
    for name in ARMS:
        packets,bank,flags,gaps,votes = [read(out/(name+'-'+suffix+'.npz'))
                                        for suffix in ('packets','fit','fields','margins','votes')]
        report = result['arms'][name]
        assert set(report['weights'])=={f'{h}_{s}' for h in range(8) for s in 'qpe'}
        assert all(len(bytes.fromhex(v))==32 for v in report['weights'].values())
        if name=='Reference':
            reference(f285,f297,f300,prior,packets,bank,gaps,votes,report)
        fields(a,packets,flags,pieces,report['fields'])
        fidelity(a,packets,report['fidelity'])
        replay(a,fit,bank,packets,legacy,gaps,votes)
        decisions(draws,votes,report)
        row = outcomes(a,draws,flags,votes,report)
        if name=='Reference':
            base = row
        else:
            changes = result['paired'][name]
            compare(a,draws,base,row,changes)
            rec = report['ordinary']['scores']['Expanded']
            assert judgment(result['steps'][name],changes,rec)==result['judgments'][name]
        print('Checked',name,flush=True)
    assert result['decision']==result['judgments']['Uniform']['decision']
    print('F302 independent CPU replay passed',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    check(*map(Path,sys.argv[1:]))
