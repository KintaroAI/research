"""F381 train and verify a query-conditioned sparse reader for frozen F357 histories."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import bitdepth_wire as wire
import subword_bitdepth as deep
import subword_usefulbits as text
import traverse_path as path
from subword_common import HERE,Step,bind,cosine,digest,fingerprint,load,observations,stream,vector,write
from subword_consequence import frozen_hash
from subword_open import store

SPEC = HERE.parent/'tasks/00369-subword-traverse.json'
MODULES = [*text.MODULES,'traverse_path','subword_traverse','test_subword_traverse','audit381']
CHECKS = (0,500,2000,4000,8000,path.STEPS)
PILOT = 512
REPORT = 8192
SLOTS = np.arange(8)


def inputs(f257,f348,f357):
    cfg = bind(f257,SPEC,MODULES)
    for name,base in (('f348',f348),('f357',f357)):
        prior = load(base/'verified.json')
        assert prior==load(base/'scores.json') and prior['setup']==digest(base/'setup.json')
        meta = load(base/'setup.json')
        assert meta['f257']==cfg['f257']
        cfg[name] = digest(base/'verified.json')
        if name=='f348':
            assert digest(base/'source.json')==meta['source']
            assert digest(base/'panel.npz')==load(base/'source.json')['panels']['source']
        else:
            assert cfg['device']==meta['device']
            for key in cfg['code'].keys() & meta['code'].keys():
                assert cfg['code'][key]==meta['code'][key]
            for label in ('Three','Control'):
                item = prior['training'][label]
                assert item['reason']=='complete' and digest(base/(label+'.pt'))==item['weights']
                key = label+str(path.MODES[label])+'.npz'
                assert digest(base/key)==prior['raw'][key]
    with np.load(f348/'panel.npz') as z:
        arrival = z['arrival'].ravel()
        np.testing.assert_array_equal(np.sort(arrival),np.arange(PILOT+REPORT))
        ids = z['windows'][arrival,:128].astype('i8')
    assert ids.shape==(PILOT+REPORT,128) and ids.max()<10000
    assert len(np.unique(ids,axis=0))==len(ids)
    source = stream(f257,'train')
    starts,batches,swap = path.schedules(len(source))
    rows = source[starts[:,None]+np.arange(128)].astype('i8')
    assert rows.shape==(path.TRAIN,128) and rows.max()<10000
    np.testing.assert_array_equal(np.sort(batches.reshape(8,-1),axis=1),
                                  np.tile(np.arange(path.TRAIN),(8,1)))
    np.testing.assert_array_equal(np.sort(swap,axis=-1),np.tile(SLOTS,(path.STEPS,path.BATCH,1)))
    rate = cosine(path.STEPS,500,.0005)
    cfg['draws'] = {k:fingerprint(v) for k,v in dict(starts=starts,rows=rows,batches=batches,swap=swap,
                       rates=rate,pilot=ids[:PILOT],report=ids[PILOT:]).items()}
    cfg['unchanged_assignments'] = float((swap==SLOTS).mean())
    assert .124<cfg['unchanged_assignments']<.126
    freq = load(f257/'verified.json')['splits']['train']['frequencies']
    return cfg,ids[:PILOT],ids[PILOT:],freq,(rows,batches,swap,rate)


def writer(f357,name):
    label = 'Three' if name=='Shuffled' else name
    model = deep.Middle(path.MODES[label])
    model.load_state_dict(torch.load(f357/(label+'.pt'),map_location='cpu',weights_only=True))
    return model.cuda().eval().requires_grad_(False)


def fresh(features):
    torch.manual_seed(3814)
    return path.Router(path.standardize(features)).cuda()


def split(ids):
    x = ids.reshape(-1,8,16)
    return x[:,:,:8],x[:,:,8:]


def decode(tree,packet):
    return deep.decode(tree,packet.reshape(-1,128*tree.bits),tree.bits)[0].reshape(-1,128)


def read(values,locations):
    return values[np.arange(len(values))[:,None],locations]


def exercise(tree,net,packet,cue,full,beam,scores):
    expected = path.replay(scores,beam)
    addr,answers,log = path.live(tree,net,packet,cue,beam)
    assert torch.equal(expected,addr)
    place = addr.cpu().numpy().astype('u1')
    words = answers.cpu().numpy().astype('<u2')
    np.testing.assert_array_equal(words,read(split(full)[1],place))
    return dict(address=place,answer=words,log=log.cpu().numpy())


def qualify(out,cfg,f257,f357,pilot,freq):
    previous = stream(f257,'report')[np.arange(512)[:,None]*3072+np.arange(256)].astype('i8')
    q,a = split(pilot)
    cell = path.literal(pilot)
    assert cell.nbytes==192*PILOT and len(text.huffman(pilot,freq))>10000
    key,exact = path.unpack(cell)
    np.testing.assert_array_equal(key,q[:,:,:6])
    np.testing.assert_array_equal(exact,a)
    np.testing.assert_array_equal(text.unpack(text.pack(pilot),128),pilot)
    assert np.all(path.prefix(q,q)[path.unique(q)]==np.broadcast_to(SLOTS,q.shape[:2])[path.unique(q)])
    place = path.prefix(q,key)
    assert np.array_equal(read(key,place),q[:,:,:6])
    assert (place==SLOTS).mean()>.95 and (path.wrong(q)==q).mean()<.10
    for beam in (1,2):
        assert path.replay(torch.zeros(16,8,7,2),beam).eq(0).all()
    checks = {}
    for name in ('Three','Control'):
        tree = writer(f357,name)
        before = frozen_hash(tree)
        packet = wire.pack(deep.encode(tree,previous),tree.bits)
        with np.load(f357/(name+str(tree.bits)+'.npz')) as z:
            np.testing.assert_array_equal(packet.reshape(512,-1),z['wire'])
            np.testing.assert_array_equal(decode(tree,packet).reshape(512,-1),z['pred'])
        root = deep.encode(tree,pilot)
        packet = wire.pack(root,tree.bits)
        restored = decode(tree,packet)
        answers = split(restored)[1]
        exact_count = int((answers==a).all(-1).sum())
        donor = float((np.roll(answers,len(a)//2,0)==a).mean())
        acc = float((answers==a).mean())
        assert exact_count>=100 and acc-donor>=.30
        values = path.atlas(tree,packet,q)
        net = fresh(values)
        old = vector(net)
        initial = fingerprint(old.cpu().numpy())
        step = Step(net,values[:path.BATCH],path.update)
        assert torch.equal(vector(net),old)
        batch = values[:path.BATCH]
        zero = step(batch,torch.zeros((),device='cuda')).clone()
        assert torch.equal(vector(net),old)
        one = step(batch,torch.tensor(.00001,device='cuda')).clone()
        assert torch.isfinite(one).all() and one[1]>0 and torch.equal(zero,one)
        assert not torch.equal(vector(net),old)
        scores = path.exhaustive(net,values)
        for beam in (1,2):
            known = exercise(tree,net,packet,q,restored,beam,scores)
            shifted = np.roll(q,1,axis=1)
            replay = exercise(tree,net,packet,shifted,restored,beam,scores.roll(1,1))
            for key in known:
                np.testing.assert_array_equal(np.roll(known[key],1,1),replay[key])
        assert before==frozen_hash(tree)
        checks[name] = dict(opportunities=exact_count,acc=acc,donor=donor,gradient=one[1].item(),
                            frozen=before,initial=initial,parameters=len(old),writer_bytes=(f357/(name+'.pt')).stat().st_size)
        print(name,checks[name],flush=True)
    assert checks['Three']['initial']==checks['Control']['initial']
    counts = dict(archives=3,pilot=PILOT,panel=REPORT,starts=path.TRAIN,prior=2,
                  three=checks['Three']['opportunities'],fp=checks['Control']['opportunities'],
                  damage=2,gradient=2,access=place.size,paths=4,ties=2)
    cfg.update(qualification=checks,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    write(out/'setup.json',cfg)


def school(tree,rows):
    result = torch.empty((len(rows),15,512),device='cuda',dtype=torch.half)
    for start in range(0,len(rows),2048):
        result[start:start+2048] = path.features(tree,rows[start:start+2048])
        if (start+2048)%32768==0:
            print('Encoded training reads',start+2048,flush=True)
    assert torch.isfinite(result).all()
    return result


def stop(history,i,shuffled):
    return (not shuffled and i==4000 and history['2000']<.25 and history['4000']<.25)


def validation(net,values):
    return path.replay(path.exhaustive(net,values),1).cpu().numpy().astype('u1')


def fit(out,label,features,pilot,draws,check,expires):
    _,order,permutation,rates = draws
    net = fresh(features)
    initial = check['initial']
    assert fingerprint(vector(net).cpu().numpy())==initial
    order = torch.as_tensor(order,device='cuda')
    swap = torch.as_tensor(permutation,device='cuda') if label=='Shuffled' else None
    rate = torch.as_tensor(rates,device='cuda')
    trace = torch.empty((path.STEPS,5),device='cuda')
    step = Step(net,features[:path.BATCH],path.update)
    assert fingerprint(vector(net).cpu().numpy())==initial
    start = time.monotonic()
    history,checkpoints = {},{}
    reason = 'complete'
    for i in range(path.STEPS+1):
        if i:
            batch = features.index_select(0,order[i-1])
            if swap is not None:
                batch[:,7:] = batch[:,7:].gather(1,swap[i-1,:,:,None].expand(-1,-1,512))
            trace[i-1].copy_(step(batch,rate[i-1]))
        if i%100==0 or i==path.STEPS:
            assert torch.isfinite(trace[max(0,i-100):i]).all()
            now = time.monotonic()
            if i<path.STEPS and (now-start>=1400 or now>=expires):
                reason = 'timeout'
            if i%1000==0 and i:
                print(label,i,round(now-start,2),trace[i-100:i].mean(0).tolist(),flush=True)
        if i in CHECKS or reason!='complete':
            keys = validation(net,pilot)
            checkpoints[str(i)] = keys
            history[str(i)] = float((keys==SLOTS).mean())
            print(label,'validation',i,history[str(i)],flush=True)
            if stop(history,i,label=='Shuffled'):
                reason = 'pilot below 25%'
            if reason!='complete':
                break
    elapsed = time.monotonic()-start
    weights = out/(label+'.pt')
    log = out/(label+'-steps.npz')
    with weights.open('xb') as f:
        torch.save(net.state_dict(),f)
    with log.open('xb') as f:
        np.savez(f,trace=trace[:i].cpu().numpy(),rates=rates[:i],**checkpoints)
    return dict(reason=reason,steps=i,initial=initial,seconds=elapsed,history=history,weights=digest(weights),
                bytes=weights.stat().st_size,log=digest(log))


def fits(out,f357,pilot,draws,qualification,verify):
    expires = time.monotonic()+4500
    training = load(out/'scores.json')['training'] if verify else {}
    for name,readers in [('Three',('Three','Shuffled')),('Control',('Control',))]:
        tree = writer(f357,name)
        check = qualification[name]
        assert frozen_hash(tree)==check['frozen']
        val = path.features(tree,pilot)
        start = time.monotonic()
        archive = school(tree,draws[0])
        code = fingerprint(archive.cpu().numpy())
        seconds = time.monotonic()-start
        print(name,'training inputs',seconds,code,flush=True)
        for label in readers:
            if not verify:
                item = fit(out,label,archive,val,draws,check,expires)
                item.update(features=code,feature_seconds=seconds)
                training[label] = item
            else:
                item = training[label]
                assert code==item['features'] and check['initial']==item['initial']
                net = fresh(archive)
                assert fingerprint(vector(net).cpu().numpy())==item['initial']
                weights = torch.load(out/(label+'.pt'),map_location='cpu',weights_only=True)
                for key in ('center','scale'):
                    assert torch.equal(getattr(net,key).cpu(),weights[key])
                net.load_state_dict(weights)
                with np.load(out/(label+'-steps.npz')) as z:
                    np.testing.assert_array_equal(validation(net,val),z[str(item['steps'])])
                    np.testing.assert_array_equal(z['rates'],draws[-1][:item['steps']])
        assert frozen_hash(tree)==check['frozen']
        del archive
    return training


def summarize(choice,answer,truth,unique):
    address = choice==SLOTS
    right = answer==truth
    exact = right.all(-1)
    joint = address&exact
    return dict(found=int(address.sum()),exact=int(exact.sum()),joint=int(joint.sum()),
                ids=int(right.sum()),by_position=address.sum(0).tolist(),
                found_unique=int(address[unique].sum()),joint_unique=int(joint[unique].sum()),
                cumulative=[int(((choice//v)==(SLOTS//v)).sum()) for v in (4,2,1)])


def paired(x,y):
    delta = ((x==SLOTS).astype(int)-(y==SLOTS)).mean(1)
    rng = np.random.default_rng(3811)
    boot = np.concatenate([delta[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(50)])
    return [float(delta.mean()),*np.quantile(boot,[.025,.975]).tolist()]


def verdict(checks,training):
    if any(training[k]['reason']!='complete' for k in ('Three','Shuffled')):
        return 'inconclusive'
    return 'success' if all(checks.values()) else 'negative'


def compare(scores,readers,training,total):
    intervals = {k:paired(readers['Three'],readers[k]) for k in ('Shuffled','Wrong')}
    checks = dict(found=scores['Three']['found']>=.6*total,
                  preserved=scores['Three']['joint']>=.70*scores['ThreeOracle']['joint'],
                  shuffled=intervals['Shuffled'][1]>=.30,wrong=intervals['Wrong'][1]>=.30)
    return dict(checks=checks,paired=intervals,decision=verdict(checks,training))


@torch.no_grad()
def route(net,tree,packet,q,restored,beams):
    parts = {}
    for i in range(0,len(packet),512):
        sl = slice(i,i+512)
        # All scores below are for auditing. The live routine only gets the wire and the cue.
        matrix = path.exhaustive(net,path.atlas(tree,packet[sl],q[sl]))
        parts.setdefault('matrix',[]).append(matrix.cpu().numpy())
        for width in beams:
            data = exercise(tree,net,packet[sl],q[sl],restored[sl],width,matrix)
            for k,v in data.items():
                parts.setdefault(k+str(width),[]).append(v)
    return {k:np.concatenate(v) for k,v in parts.items()}


@torch.no_grad()
def evaluate(out,f357,ids,freq,training,qualification,verify):
    q,a = split(ids)
    unique = path.unique(q)
    direct = np.tile(SLOTS,(len(q),1))
    scores,raw,bytes_,readers = {},{},{},{}
    def send(name,packet):
        p = out/(name+'.bin')
        data = text.exchange(p,packet,verify)
        bytes_[name] = len(data)
        raw[p.name] = digest(p)
        return data
    def measure(label,choice,answer):
        scores[label] = summarize(choice,answer,a,unique)
        readers[label] = choice
        print(label,scores[label],flush=True)
    send('Huffman',text.huffman(ids,freq))
    exact = np.frombuffer(send('Packed',text.pack(ids).tobytes()),dtype='u1').reshape(len(q),224)
    np.testing.assert_array_equal(text.unpack(exact,128),ids)
    stored = send('Literal',path.literal(ids).tobytes())
    prefix,values = path.unpack(np.frombuffer(stored,dtype='u1').reshape(len(q),192))
    measure('LiteralDirect',direct,read(values,direct))
    choice = path.prefix(q,prefix)
    measure('LiteralPrefix',choice,read(values,choice))
    choice = path.prefix(q,q)
    measure('ExactPrefix',choice,read(a,choice))
    for name,modes in [('Three',('Three','Wrong','Shuffled')),('Control',('Control',))]:
        tree = writer(f357,name)
        expected = qualification[name]['frozen']
        assert frozen_hash(tree)==expected
        root = deep.encode(tree,ids)
        packet = wire.pack(root,tree.bits)
        saved = send(name,packet.tobytes())
        del packet
        packet = np.frombuffer(saved,dtype='u1').reshape(len(ids),tree.bits*64)
        restored = decode(tree,packet)
        # Audit data are never a source for a query or a charged root.
        raw[name+'-audit.npz'] = store(out,name+'-audit',dict(root=wire.pack(root,16),pred=restored),verify)
        del root
        decoded_q,decoded_a = split(restored)
        measure(name+'Oracle',direct,read(decoded_a,direct))
        choice = path.prefix(q,decoded_q)
        measure(name+'Full',choice,read(decoded_a,choice))
        for key in modes:
            label = name if key=='Wrong' else key
            check = training[label]
            weights = out/(label+'.pt')
            assert digest(weights)==check['weights'] and digest(out/(label+'-steps.npz'))==check['log']
            net = path.Router((torch.empty(4,512),torch.empty(4,512)))
            net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
            net.cuda().eval().requires_grad_(False)
            beams = (1,2) if key==name else (1,)
            cue = path.wrong(q) if key=='Wrong' else q
            test = route(net,tree,packet,cue,restored,beams)
            test['cue_digest'] = np.array(fingerprint(cue))
            raw[key+'.npz'] = store(out,key,test,verify)
            for width in beams:
                measure(key+('Beam' if width==2 else ''),test['address'+str(width)],test['answer'+str(width)])
        assert frozen_hash(tree)==expected
    return dict(rows=scores,raw=raw,bytes=bytes_,queries=unique.size,unique=int(unique.sum()),
                **compare(scores,readers,training,unique.size))


def run(mode,out,f257,f348,f357):
    torch.set_float32_matmul_precision('highest')
    cfg,pilot,ids,freq,draws = inputs(f257,f348,f357)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,cfg,f257,f357,pilot,freq)
    verify = mode=='verify'
    known = load(out/'setup.json')
    qualification = known.pop('qualification')
    assert known.pop('observations') and cfg==known
    if not verify:
        assert {p.name for p in out.iterdir()}=={'setup.json'}
    training = fits(out,f357,pilot,draws,qualification,verify)
    summary = evaluate(out,f357,ids,freq,training,qualification,verify)
    result = dict(setup=digest(out/'setup.json'),training=training,**summary)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F381',result['decision'],result['checks'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
