"""Independent read-only F112 audit. Verify inputs, forecasts, decisions, costs and scores.

TREE FIXED MIXED BASE RETRO SINGLE OUT reads F101, F102, F107, F109, F110,
F111 and F112. --data TREE FIXED MIXED BASE OUT checks only sampling.
--compare OUT REPEAT compares two complete saved runs.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch

import verify_absence as va
import verify_single as vs

LOG2 = math.log(2)
PROBES = dict(development=vs.GROUPS,
              fresh={k:slice(3072+i*1024,4096+i*1024) for i,k in enumerate(('S','Sio','G','Gio','H'))})
METHODS = ('Original','Current','Alone','Plain','Guard','Loose','Half','Adaptive')
TABLES = {'SG':'c9a41916d50846eb5aeb5191a7fb5ecf7b0f324c3d3b4c99f7f4b85f4c38279b',
          'GS':'3d4903fb7d731292b05af13e1b6b79289a93e30d512bfe9c30924152e9418301'}


def digest(raw):
    return sha256(raw).hexdigest()


def normalized(text):
    return re.sub('[^a-z]+',' ',text.lower()).strip().encode()


def inputs(tree,fixed,mixed,base,out):
    train,dev,hashes = vs.data(base)
    for f,h in va.read(base/'data.json')['base'].items():
        assert digest((mixed/f).read_bytes()) == h
    _,prev,past = va.history(tree,fixed,mixed)
    np.testing.assert_array_equal(prev,dev[:2560],strict=True)
    for raw in (normalized(va.mt.read('S').decode()), train.tobytes(),dev.tobytes()):
        past.update(raw[i:i+48] for i in range(len(raw)-47))
    info = va.read(out/'fresh.json')
    a = (tree/'pg100.txt').read_bytes()
    b = va.mt.FILES['data03'][0].with_name('data06.json').read_bytes()
    assert digest(a)==info['book']=='eb61e33cab23dbe712ad57091ded6c7292ba91ac3bb2764f51a3223ec0068fe5'
    assert digest(b)==info['shard']=='b24dcde7800102bebab6186f41cb38e25da7959ca9b0a639670639441e5ab0b8'
    book = normalized(a[a.index(b'From fairest creatures'):a.index(b'*** END OF THE PROJECT')].decode())
    stories = json.loads(b)
    swap = bytes.maketrans(b'io',b'oi')
    letters = {k:[] for k in 'SGH'}
    offsets = {k:[] for k in 'SGH'}
    skips = {k:dict(within=0,pair=0,history_or_selected=0) for k in 'SGH'}
    records = set()

    def account(key,offset,row):
        texts = [row] if key=='H' else [row,row.translate(swap)]
        parts = [s[i:i+48] for s in texts for i in range(82)]
        if len(set(parts[:82]))!=82:
            skips[key]['within'] += 1
        elif len(set(parts))!=len(parts):
            skips[key]['pair'] += 1
        elif any(piece in past for piece in parts):
            skips[key]['history_or_selected'] += 1
        else:
            past.update(parts)
            offsets[key].append(offset)
            letters[key].append(row)
            if key!='S':
                source = normalized(stories[offset[0]]['story'])
                assert source not in records
                records.add(source)

    rng = np.random.default_rng(2944)
    for cell in rng.permutation(len(book)//129):
        start = int(cell)*129
        account('S',start,book[start:start+129])
        if len(letters['S']) == 1024:
            break
    for pos in rng.permutation(len(stories)):
        item = stories[pos]
        key = {'GPT-4':'G','GPT-3.5':'H'}.get(item['source'])
        if not key or len(letters[key]) == 1024:
            continue
        text = normalized(item['story'])
        if len(text) >= 129:
            start = int(rng.integers(len(text)-128))
            account(key,[int(pos),start],text[start:start+129])
        if len(records)==2048:
            break
    assert info['seed']==2944 and info['sources']==offsets and info['rejected']==skips
    assert info['groups']==list(PROBES['fresh']) and info['n']==1024
    expected = letters['S']+[s.translate(swap) for s in letters['S']]
    expected += letters['G']+[s.translate(swap) for s in letters['G']]+letters['H']
    fresh = np.load(out/'fresh.npy')
    assert fresh.shape==(5120,129) and fresh.dtype==np.uint8 and fresh.tobytes()==b''.join(expected)
    assert digest(fresh.tobytes())==info['hash']
    print('Rebuilt 5120 passages, offsets and rejections. Disjoint 48-character windows.',info['hash'])
    return train,np.vstack((dev,fresh)),hashes


def eligible(fixed,base,order,train,rows,info):
    file = fixed/(order+'.npz')
    assert digest(file.read_bytes())==info['table']==TABLES[order]
    with np.load(file) as archive:
        bi,tri,limit = archive['bi'],archive['tri'],archive['cutoffs'][0,0]
    assert bi.nbytes+tri.nbytes==326592 and info['cutoff']==limit
    alphabet = b' abcdefghijklmnopqrstuvwxyz'
    def price(chars):
        x = [alphabet.index(i) for i in chars]
        return [math.fsum([bi[x[0],x[1],j]]+[tri[u,v,w,j] for u,v,w in
                           zip(x,x[1:],x[2:])])/32 for j in (0,1)]
    scores = [price(row[:33].tobytes()) for row in np.vstack((train[:64],rows))]
    with np.load(base/order/'table.npz') as table:
        np.testing.assert_allclose(scores[:64],table['train'][:64],atol=1e-11,rtol=0)
        np.testing.assert_allclose(scores[64:3136],table['test'],atol=1e-11,rtol=0)
    pools = [(0,1,2,3) if abs(x-y)<=limit else ((0,1) if x<y else (2,3)) for x,y in scores]
    with np.load(base/order/'00064/Table.npz') as path:
        counts = [0]*4
        for pool,losses,winner in zip(pools[:64],path['prefix'],path['winner'],strict=True):
            assert pool==tuple(i for i,p in enumerate(losses) if np.isfinite(p).all())
            picked = min(pool,key=lambda j:math.fsum(losses[j]))
            assert picked==winner
            counts[picked] += 1
    assert counts==info['counts'] and vs.select(counts)==info['chosen']
    return pools[64:]


def forecasts(base,single,order,rows,pools,out,info,hashes):
    with np.load(out/(order+'.npz')) as archive:
        raw = archive['nats']
        mask = archive['eligible']
    assert raw.dtype==np.float32 and raw.shape==(8192,128,10) and np.isfinite(raw).all()
    assert raw.min()>=0 and digest(raw.tobytes())==info['raw']
    np.testing.assert_array_equal(mask,[[i in p for i in range(4)] for p in pools],strict=True)
    assert digest(mask.tobytes())==info['mask']
    assert info['data']==hashes and info['fresh']==digest(rows[3072:].tobytes())
    env = va.read(base/order/'00000/state.json')['provenance']
    va.provenance(env,order,hashes,info['cutoff'])
    for key in ('order','torch','cuda','gpu','seed'):
        assert info[key]==env[key]
    sample = [i for groups in PROBES.values() for s in groups.values() for i in (s.start,s.stop-1)]
    ids = []
    for root,n,arm in ((base,0,'Table'),(base,65536,'Table'),
                       (single,65536,'Most'),(single,65536,'Least')):
        folder = root/order/str(n).zfill(5)
        record = va.read(folder/'state.json')
        assert record['end']==n
        state = va.load(folder/(arm+'.pt'))
        if arm=='Table':
            va.provenance(record['provenance'],order,hashes,info['cutoff'])
            fingerprints = va.identify(state)
        else:
            vs.provenance(record['provenance'],env,info['chosen'])
            fingerprints = vs.identify(state)
        assert fingerprints==record['arms'][arm]['fingerprints']
        probe = np.load(folder/(arm+'-test.npy')).reshape(3072,128,len(state))
        np.testing.assert_array_equal(raw[:3072,:,len(ids):len(ids)+len(state)],probe,strict=True)
        for child in state:
            net = va.te.Model(200,0,2701)
            net.load_state_dict(child['model'])
            stamp = va.te.model_hash(net)
            # Match F111's higher precision reference, with the original tolerances.
            va.cpu_sample(net.eval().double(),rows[sample],raw[sample,:,len(ids)])
            ids.append(stamp)
    assert ids==info['weights']
    print(order,'Checked selectors, 10 frozen states, all saved development forecasts and',
          len(ids)*len(sample)*128,'sampled CPU forecasts')
    return raw


def replay(raw,pools,child):
    """Reconstruct hard winners by explicit rankings. Integrate fixed suffix paths directly."""
    w = np.empty((6,len(pools)),np.uint8)
    diff = np.empty(len(pools))
    for i,pool in enumerate(pools):
        cost = {j:math.fsum(raw[i,:32,j]) for j in (*pool,*(4+k for k in pool),child)}
        old = min(pool,key=cost.__getitem__)
        moving = min((p+4 for p in pool),key=cost.__getitem__)
        diff[i] = (cost[old]-cost[child])/LOG2
        w[:,i] = [old,moving,child,child if cost[child]<cost[old] else old,
                  child if cost[child]+math.log(4)<cost[old] else old,
                  child if cost[child]-math.log(4)<cost[old] else old]
    vals = raw[:,32:].astype(float)
    total = vals.sum(1)
    hard = total[np.arange(len(pools)),w]
    a,b = vals[np.arange(len(pools)),:,w[0]],vals[:,:,child]
    half = (np.minimum(a,b)+LOG2-np.log1p(np.exp(-np.abs(a-b)))).sum(1)
    adaptive = LOG2-np.logaddexp(-hard[0],-hard[2])
    assert (adaptive<=np.minimum(hard[0],hard[2])+LOG2+1e-11).all()
    return diff,w,np.vstack((hard,half,adaptive))/(96*LOG2)


def bootstrap_counts():
    rng = np.random.default_rng(2945)
    return {n:np.stack([np.bincount(rng.integers(n,size=n),minlength=n)
                       for _ in range(4000)]).astype(float) for n in (256,512,1024)}


def interval(x,counts):
    n = len(x)
    return np.quantile((counts[n]@x)/n,[.025,.975]).tolist()


def summarize(groups,counts,pools,child,who,bpc):
    result = {}
    total = sum(s.stop-s.start for s in groups.values())
    base = sum(len(p) for s in groups.values() for p in pools[s])
    for m,key in enumerate(METHODS):
        detail = {}
        for k,s in groups.items():
            values = bpc[m,s]
            n = len(values)
            ref,curr,plain = bpc[0,s],bpc[1,s],bpc[3,s]
            d = detail[k] = dict(n=n,bpc=float(values.mean()),
                    delta=float((values-ref).mean()),vs_current=float((values-curr).mean()),
                    vs_plain=float((values-plain).mean()),helped=int(sum(ref>values)),
                    hurt=int(sum(ref<values)),better=int(sum(plain>values)),worse=int(sum(plain<values)))
            if 3<=m<=5:
                d.update(wins=int(sum(who[m,s]==child)),switches=int(sum(who[m,s]!=who[3,s])))
            if m==4:
                d['ci'] = dict(delta=interval(values-ref,counts),vs_plain=interval(values-plain,counts))
                if k=='H':
                    d['ci']['vs_current'] = interval(values-curr,counts)
        worst = max((k for k in groups if k!='H'),key=lambda k:detail[k]['delta'])
        ok = dict(acquire=detail['H']['delta']<=-.03,near_current=detail['H']['vs_current']<=.03,
                  retain=all(v['delta']<=.03 for k,v in detail.items() if k!='H'))
        prefixes = 0 if m==2 else base+total if m>=3 else base
        passes = total*(2 if m>=6 else 1)
        cost = dict(prefixes=prefixes,passes=passes,targets=prefixes*32+passes*128,
                    weight_bytes=[4,4,1,5,5,5,5,5][m]*2248704,table_bytes=0 if m==2 else 326592)
        result[key] = dict(groups=detail,worst=worst,checks=ok,passed=all(ok.values()),cost=cost)
    return result


def references(base,retro,single,order,arm,who,bpc,report):
    """Check F109 Current, F110 Most and F111 choices and suffix losses per passage."""
    current = va.read(base/'summary.json')[order]['points']['65536']['test']['Table']['Table']
    for k,item in current.items():
        va.equal(item['bpc'],report['Current']['groups'][k]['bpc'])
    if arm=='Retro':
        case = order+'_Table_Table'
        with np.load(retro/'choices.npz') as choices:
            np.testing.assert_array_equal(who[[0,1,3],:3072],choices[case][-1,:3],strict=True)
        prev = va.read(retro/'summary.json')['cases'][case]['65536']['methods']
        for source,name in [('Most','Plain'),('Original','Original'),('Current','Current')]:
            assert prev[source]['forward_targets']==report[name]['cost']['targets']
            for k,item in prev[source]['groups'].items():
                va.equal(item['loss'],report[name]['groups'][k]['bpc'])
    branch = 'Most' if arm=='Retro' else arm
    prior = va.read(single/'summary.json')[order]['points']['65536'][branch]['tests']['Table']
    checks = [('Retrospective',3)] if arm=='Retro' else [('Original',0),('Current',1),('Alone',2),('Add',3)]
    with np.load(single/order/'answers.npz') as choices:
        for source,m in checks:
            key = f'Table_{branch}_65536_{source}'
            ids = who[m,:3072].copy()
            if m==1:
                ids += 2
            elif m>=2:
                ids[ids>=4] = 5 if arm=='Retro' else 4
            np.testing.assert_array_equal(ids,choices[key+'_who'],strict=True)
            np.testing.assert_allclose(bpc[m,:3072],choices[key+'_loss'],rtol=0,atol=1e-12)
            for k,item in prior[source]['groups'].items():
                va.equal(item['bpc'],report[METHODS[m]]['groups'][k]['bpc'])


def audit(tree,fixed,mixed,base,retro,single,out):
    train,rows,hashes = inputs(tree,fixed,mixed,base,out)
    torch.set_num_threads(2)
    counts = bootstrap_counts()
    answers = va.read(out/'summary.json')
    assert answers['rules']==list(METHODS) and set(answers['cases'])=={'SG','GS'}
    joint = {k:dict.fromkeys(METHODS,True) for k in ('Most','Least','Retro')}
    consistent = True
    with np.load(out/'answers.npz') as saved:
        assert len(saved.files)==18
        for order in ('SG','GS'):
            info = va.read(out/(order+'.json'))
            pools = eligible(fixed,base,order,train,rows,info)
            raw = forecasts(base,single,order,rows,pools,out,info,hashes)
            for arm,child in [('Most',8),('Least',9),('Retro',4+info['chosen']['Most'])]:
                diff,who,losses = replay(raw,pools,child)
                key = order+'_'+arm+'_'
                np.testing.assert_array_equal(saved[key+'who'],who,strict=True)
                np.testing.assert_allclose(saved[key+'loss'],losses,atol=1e-12,rtol=0)
                np.testing.assert_allclose(saved[key+'advantage'],diff,atol=1e-12,rtol=0)
                case = {p:summarize(g,counts,pools,child,who,losses) for p,g in PROBES.items()}
                references(base,retro,single,order,arm,who,losses,case['development'])
                va.equal(answers['cases'][order][arm],case,key)
                for m in METHODS:
                    joint[arm][m] &= all(c[m]['passed'] for c in case.values())
                if arm=='Most':
                    fresh = case['fresh']
                    worst = {m:max(d['delta'] for k,d in r['groups'].items() if k!='H')
                             for m,r in fresh.items()}
                    consistent &= (worst['Guard']<worst['Plain'] and worst['Guard']<worst['Loose']
                                   and fresh['Guard']['groups']['H']['vs_plain']<=.03)
                print(order,arm,'all choices, 65536 losses, margins, intervals and controls agree')
    primary = joint['Most']['Guard']
    va.equal(answers['decision'],dict(passed=joint,primary=primary,consistent=consistent,
                                      rescue=primary and not joint['Most']['Plain']))
    print('Confirmed verdict',answers['decision'])


def compare(out,repeat):
    for file in ('fresh.json','fresh.npy','SG.json','GS.json','SG.npz','GS.npz',
                 'answers.npz','summary.json','comparison.html'):
        assert (out/file).read_bytes()==(repeat/file).read_bytes(),file
        print('Identical',file,digest((out/file).read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    mode = sys.argv[1] if sys.argv[1].startswith('--') else ''
    {'--data':inputs,'--compare':compare,'':audit}[mode](*map(Path,sys.argv[2 if mode else 1:]))
