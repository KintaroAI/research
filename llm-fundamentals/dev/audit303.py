"""F303. CPU-only recount of addresses, returned details and re-encoded views."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from audit257 import load,digest
from audit286 import close,spread
from audit290 import BANK,OPPOSITE,check_view,estimate

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00291-subword-samepacket.json'
NAMES = ('Mean','Next','Synopsis','Current','Both')
FIELDS = ('original','query','candidates','both')


def episodes(x,report):
    estimate(np.asarray(x).reshape(42,8).mean(1),report)


def gap(a,b,record):
    estimate(np.asarray(a['episodes'])-np.asarray(b['episodes']),record)


def readback(data,read,stats):
    truth,pos = data['ids'][0],data['pos']
    pred = read['decoded']
    assert pred.shape==truth.shape and pred.dtype==np.uint16 and pred.max()<10000
    ok = pred==truth
    hot = pos[:,None]==np.arange(16)
    other = ok[~hot].reshape(336,15)
    donors = np.stack([np.roll(pred.reshape(84,4,16),-i,1).reshape(336,16) for i in (1,2,3)])
    np.testing.assert_array_equal(read['swapped'],donors)
    d = truth==donors
    for key,values in dict(exact=ok.all(1),token=ok.mean(1),marker=ok[hot],
                           other15=other.all(1),other_token=other.mean(1),
                           donor_token=d.mean((0,2)),donor_exact=d.all(2).mean(0),
                           donor_marker=d[:,hot].mean(0)).items():
        episodes(values,stats[key])
    return ok.all(1)


def outcomes(votes,data,pred,ref,report):
    """Independent row-by-row recount. The receiver is fixed as ranks change."""
    rows = data['ids'][0]
    word = [int(r[p]) for r,p in zip(pred,data['pos'],strict=True)]
    marks = [int(r[p]) for r,p in zip(rows,data['pos'],strict=True)]
    flags = [np.array_equal(x,y) for x,y in zip(rows,pred,strict=True)]
    checks = []
    for i,w in enumerate(votes):
        dest = OPPOSITE[i]
        t = dest[i%4]
        target = marks[t]
        hit = w[i%4]
        others = [j for j in dest if j!=t]
        selected = sum(u for u,j in zip(w,dest,strict=True) if flags[j])
        known = sum(u for u,j in zip(w,dest,strict=True) if marks[j]==word[j])
        invented = sum(u for u,j in zip(w,dest,strict=True) if j!=t and word[j]==target)
        right = hit*flags[t]
        donor = hit*np.mean([np.array_equal(pred[j],rows[t]) for j in others])
        donor_marker = hit*np.mean([word[j]==target for j in others])
        oracle = hit*np.array_equal(ref[t],rows[t])
        checks.append(dict(address=hit,joint=right,marker=hit*(word[t]==target),
                      both_joint=right*flags[i],both_marker=hit*(word[i]==marks[i] and word[t]==target),
                      uniform_joint=flags[t]/4,uniform_marker=(word[t]==target)/4,uniform_both=(flags[i] and flags[t])/4,
                      swapped_joint=donor,swapped_marker=donor_marker,false_marker=invented,
                      over_uniform=right-flags[t]/4,over_swapped=right-donor,selected=selected,
                      selected_marker=known,selected_both=selected*flags[i],
                      exact_bias=selected-np.mean([flags[j] for j in dest]),
                      marker_bias=known-np.mean([word[j]==marks[j] for j in dest]),
                      separate=oracle,over_separate=right-oracle))
    for key in checks[0]:
        episodes([c[key] for c in checks],report[key])
    reads = sum(v['selected_both'] for v in checks)
    if reads>0:
        close(sum(v['both_joint'] for v in checks)/reads,report['precision_both'])
    else:
        assert report['precision_both'] is None


def replay(view,again,data,pred,ref,result):
    """Start with serialized original and re-encoded vectors and repeat all directions."""
    assert again['wire'].shape==(336,1024) and again['wire'].dtype==np.uint8
    x = np.vstack((view['wire'][:336],again['wire'])).view('<f2').astype(float)
    assert np.isfinite(x).all() and np.max(abs(np.linalg.norm(x.reshape(-1,256),axis=1)-1))<.001
    spread(again['wire'],x[336:],result['spread'])
    function = {}
    for row,b in zip(np.vstack((data['ids'][0],pred)),x,strict=True):
        assert function.setdefault(row.tobytes(),b.tobytes())==b.tobytes()
    y = x-view['center']
    y /= np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-30)
    for k,mode in enumerate(FIELDS):
        q = y[(k%2)*336:][:336]
        d = y[(k//2)*336:][:336]
        sim = np.einsum('id,ijd->ij',q,d[OPPOSITE])
        close(sim,again['sim'][k])
        # Use the saved FP64 score on either side of the 1e-9 tie threshold.
        s = again['sim'][k]
        keep = s>=s.max(axis=1)[:,None]-1e-9
        w = keep/keep.sum(1)[:,None]
        close(w,again['votes'][k])
        part = result[mode]
        outcomes(w,data,pred,ref,part)
        if k==0:
            before = w
        else:
            episodes(abs(w-before).sum(1)*.5,part['changed'])
            for field in ('address','joint','marker','both_joint','exact_bias','marker_bias'):
                gap(part[field],result['original'][field],part['delta'][field])


def examples(stream,key,data,pred,pieces,view,again):
    texts = [b''.join(pieces[v] for v in row).decode(errors='replace') for row in pred]
    def field(r,j):
        eq = pred[j]==data['ids'][0,j]
        assert r['row']==j and r['read']==texts[j] and r['text']==data['text'][j]
        assert r['family']==BANK[j%8] and r['marker']==eq[data['pos'][j]] and r['exact']==eq.all()
    for i in range(336):
        record = json.loads(stream.readline())
        assert record['key']==key
        field(record['query'],i)
        field(record['pooled'],view['nearest'][i,0])
        for label,k in (('choice',0),('both',3)):
            item = record[label]
            y = again['sim'][k,i]
            field(item,OPPOSITE[i,np.argmax(y)])
            assert item['cosine']==y.max() and item['ties']==(y>=y.max()-1e-9).sum()
            assert item['credit']==again['votes'][k,i,i%4]


def decision(info,prior):
    r = info['returns']
    primary = r['Both']['original']
    for name in ('Mean','Next','Synopsis','Current','BothRoot'):
        for key in ('address','joint','marker','both_joint'):
            gap(primary[key],r[name]['original'][key],info['paired'][name][key])
    for name in ('BothWord','Trigram','Shift','Frequency'):
        view = (info if name=='BothWord' else prior)['views'][name]['full']['intact']
        gap(primary['address'],view,info['paired'][name]['address'])
    full = info['views']['Both']['full']
    score = full['intact']
    g = dict(rate=score['estimate']>=.4,lower=score['ci95'][0]>.25,
             directions=min(score['directions'])>.25,orientations=min(score['orientations'])>.25,
             pool=full['pool']['p5']['estimate']>.25,neutral=full['over_neutral']['ci95'][0]>0,
             spread=not any(info['views'][v]['spread']['collapsed'] for v in ('Both','BothRoot')))
    for other in ('Mean','Shift','Trigram'):
        g[other] = info['paired'][other]['address']['ci95'][0]>0
    h = dict(rate=primary['joint']['estimate']>=.30,uniform=primary['over_uniform']['ci95'][0]>0,
             swapped=primary['over_swapped']['ci95'][0]>0)
    assert info['checks']==dict(address=g,readable=h)
    assert info['search']==all(g.values()) and info['readable']==all(h.values())
    assert info['decision']==('success' if all(g.values()) and all(h.values()) else 'negative')


def audit(out,f257,f263,f284,f289,f290):
    info,config = load(out/'verified.json'),load(out/'setup.json')
    assert info==load(out/'scores.json') and info['setup']==digest(out/'setup.json')
    plan = load(SPEC)
    assert config['spec_sha256']==digest(SPEC) and digest(SPEC.with_suffix('.md'))==plan['plan_sha256']
    for k,h in config['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for g,v in zip(plan['input']+plan['control']+plan['measurement'],config['observations'],strict=True):
        assert v['metric']==g['metric'] and v['group']==g['group'] and v['count']>=g['min_count']
        assert v['value']==g['limit']==0 and g['op']=='=='
    for n,path in zip((257,263,284,289,290),(f257,f263,f284,f289,f290),strict=True):
        assert digest(path/'verified.json')==config['f'+str(n)]
        assert digest(path/'setup.json')==load(path/'verified.json')['setup']
    for k,h in info['raw'].items():
        assert digest(out/(k+'.npz'))==h
    assert digest(out/'neighbors.jsonl')==info['examples']
    assert digest(f263/'Mean.pt')==load(f263/'verified.json')['updates']['Mean']['weights']
    assert digest(f257/'pieces.json')==load(f257/'setup.json')['artifacts']['pieces.json']
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    prior = load(f290/'verified.json')
    for k in ('detail','panel'):
        assert digest(f290/(k+'.npz'))==prior['raw'][k]
    with np.load(f290/'detail.npz') as f:
        ref = f['decoded']
    with np.load(f290/'panel.npz') as f:
        data = dict(f)
    assert config['panel']==load(f290/'setup.json')['panel']
    for k,h in config['panel'].items():
        assert sha256(np.ascontiguousarray(data[k])).hexdigest()==h
    with (out/'neighbors.jsonl').open() as stream:
        for name in NAMES:
            with np.load(out/(name+'-read.npz')) as f:
                read = dict(f)
            pred = read['decoded']
            available = readback(data,read,info['detail'][name])
            if name=='Mean':
                np.testing.assert_array_equal(pred,ref)
                keys = ['Mean']
            else:
                keys = [name+'Root',name]
                source = f284 if name in ('Next','Synopsis') else f289
                parent = load(source/'verified.json')
                assert digest(source/(name+'.pt'))==parent['training'][name]['weights']
                assert digest(source/(name+'-val.npz'))==parent['raw'][name+'-val']
                with np.load(source/(name+'-val.npz')) as f:
                    for key,label in zip(keys,('qroot','qwire'),strict=True):
                        center = f[label].view('<f2').astype(float).mean(0)
                        assert sha256(center).hexdigest()==config['centers'][key]
            for key in [*keys,name+'Word']:
                check_view(out,key,info,data,available,None,config['centers'],None)
                with np.load(out/(key+'.npz')) as f:
                    view = dict(f)
                if name in ('Mean','Next','Synopsis'):
                    assert digest(f290/(key+'.npz'))==prior['raw'][key]
                    with np.load(f290/(key+'.npz')) as f:
                        for k in ('wire','center','nearest'):
                            np.testing.assert_array_equal(f[k],view[k])
                    assert info['views'][key]['full']['intact']['episodes']==prior['views'][key]['full']['intact']['episodes']
                if key.endswith('Word'):
                    assert view['wire'].shape==(336,256)
                    assert (view['wire'].reshape(42,8,256)==view['wire'][:8]).all()
                    continue
                assert view['wire'].shape==(3696,1024) and view['wire'].dtype==np.uint8
                with np.load(out/(key+'-replay.npz')) as f:
                    again = dict(f)
                rec = info['returns'][key]
                replay(view,again,data,pred,ref,rec)
                examples(stream,key,data,pred,pieces,view,again)
                scores = info['views'][key]['full']['intact']
                assert scores['episodes']==rec['original']['address']['episodes']
                assert scores['joint']==rec['original']['joint']
                assert scores['joint_gain']==rec['original']['over_uniform']
        assert not stream.read()
    decision(info,prior)
    print('F303 CPU recount passed',info['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))
