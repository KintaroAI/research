"""F398. Compare two 96-byte messages against F381's single 192-byte history."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import subword_shortbits as short
import subword_traverse as prior
import traverse_path as path
import twinroots_path as twin
from subword_common import HERE,Step,bind,digest,fingerprint,load,observations,stream,vector,write
from subword_consequence import frozen_hash
from subword_open import store
from subword_traverse import CHECKS,SLOTS,read,split,stop

SPEC = HERE.parent/'tasks/00386-subword-twinroots.json'
MODULES = [*prior.MODULES,'audit381_paths','twinroots_path','subword_twinroots','test_subword_twinroots','audit398']


def inputs(f257,f348,f357,f367,f381):
    cfg,pilot,report,_,draws = prior.inputs(f257,f348,f357)
    archive = load(f381/'setup.json')
    for k in cfg:
        assert cfg[k]==archive[k]
    cfg.update(bind(f257,SPEC,MODULES))
    for key,base in [('f367',f367),('f381',f381)]:
        setup = load(base/'setup.json')
        source = load(base/'verified.json')
        assert source==load(base/'scores.json') and source['setup']==digest(base/'setup.json')
        for name in ('device','torch','numpy','f257','f357'):
            assert cfg[name]==setup[name]
        for k in cfg['code'].keys()&setup['code'].keys():
            assert cfg['code'][k]==setup['code'][k]
        for filename,h in source['raw'].items():
            assert digest(base/filename)==h
        for name,item in source['training'].items():
            assert item['reason']=='complete' and digest(base/(name+'.pt'))==item['weights']
        cfg[key] = digest(base/'verified.json')
    assert source['decision']=='success' and source['queries']==len(report)*8
    return cfg,pilot,report,draws


def writer(f367):
    tree = short.wire_model('Hybrid')
    tree.load_state_dict(torch.load(f367/'Hybrid.pt',map_location='cpu',weights_only=True))
    return tree.cuda().eval().requires_grad_(False)


def fresh(features):
    torch.manual_seed(3814)
    return twin.Twin(twin.standardize(features)).cuda()


def exercise(tree,net,packet,cue,full,beam,scores):
    expected = path.replay(scores,beam)
    addr,answers,log = twin.live(tree,net,packet,cue,beam)
    assert torch.equal(expected,addr)
    place = addr.cpu().numpy().astype('u1')
    words = answers.cpu().numpy().astype('<u2')
    np.testing.assert_array_equal(words,read(split(full)[1],place))
    return dict(address=place,answer=words,log=log.cpu().numpy())


def symmetry(matrix,address,answer,changed,moved,swapped):
    """Exchanging messages must only exchange the two root logits and whole subtrees."""
    eq = np.testing.assert_array_equal
    eq(matrix[:,:,0,::-1],changed[:,:,0])
    eq(matrix[:,:,[2,1,5,6,3,4]],changed[:,:,1:])
    unique = matrix[:,:,0,0]!=matrix[:,:,0,1]
    eq(moved[unique],address[unique]^4)
    eq(swapped[unique],answer[unique])
    return int((~unique).sum())


def qualify(out,cfg,f257,f367,pilot):
    previous = stream(f257,'report')[np.arange(512)[:,None]*3072+np.arange(256)].astype('i8')
    tree = writer(f367)
    before = frozen_hash(tree)
    _,records,_ = short.encode(tree,previous,'Hybrid')
    with np.load(f367/'Hybrid-Hybrid.npz') as z:
        np.testing.assert_array_equal(records,z['wire'])
        assert records.tobytes()==(f367/'Hybrid-Hybrid.bin').read_bytes()
        np.testing.assert_array_equal(short.choices(tree,records,'Hybrid'),z['pred'])
    q,a = split(pilot)
    _,packet,_ = short.encode(tree,pilot,'Hybrid')
    restored = short.choices(tree,packet,'Hybrid').reshape(-1,128)
    packet = packet.reshape(-1,192)
    answers = split(restored)[1]
    exact_count = int((answers==a).all(-1).sum())
    other = np.roll(packet,len(packet)//2,axis=0)
    donor = short.choices(tree,other.reshape(-1,96),'Hybrid').reshape(-1,128)
    np.testing.assert_array_equal(donor,np.roll(restored,len(packet)//2,axis=0))
    donor_acc = float((split(donor)[1]==a).mean())
    acc = float((answers==a).mean())
    assert exact_count>=100 and acc-donor_acc>=.30
    assert (path.wrong(q)==q).mean()<.1
    values = twin.atlas(tree,packet,q)
    assert torch.equal(values,twin.features(tree,pilot))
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
    matrix = twin.exhaustive(net,values)
    flip = twin.swap(packet)
    changed = twin.exhaustive(net,twin.atlas(tree,flip,q))
    for beam in (1,2):
        assert path.replay(torch.zeros(16,8,7,2),beam).eq(0).all()
        known = exercise(tree,net,packet,q,restored,beam,matrix)
        shifted = exercise(tree,net,packet,np.roll(q,1,1),restored,beam,matrix.roll(1,1))
        for k in known:
            np.testing.assert_array_equal(np.roll(known[k],1,1),shifted[k])
        if beam==1:
            moved = exercise(tree,net,flip,q,np.roll(restored,64,1),beam,changed)
            ties = symmetry(matrix.cpu().numpy(),known['address'],known['answer'],
                            changed.cpu().numpy(),moved['address'],moved['answer'])
    assert ties<q.shape[0] and before==frozen_hash(tree)
    check = dict(opportunities=exact_count,acc=acc,donor=donor_acc,gradient=one[1].item(),ties=ties,
                 frozen=before,initial=initial,parameters=len(old),writer_bytes=(f367/'Hybrid.pt').stat().st_size)
    counts = dict(archives=5,train=path.TRAIN,pilot=len(pilot),open=prior.REPORT,hybrid=len(previous),
                  chance=exact_count,undo=len(q)*8,grad=1,swap=len(q)*8,read=len(q)*8,tie=2)
    cfg.update(qualification=check,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    write(out/'setup.json',cfg)
    print('F398',check,flush=True)


def school(tree,rows):
    result = torch.empty((len(rows),14,512),device='cuda',dtype=torch.half)
    for start in range(0,len(rows),2048):
        result[start:start+2048] = twin.features(tree,rows[start:start+2048])
        if (start+2048)%32768==0:
            print('Encoded training reads',start+2048,flush=True)
    assert torch.isfinite(result).all()
    return result


def validation(net,values):
    return path.replay(twin.exhaustive(net,values),1).cpu().numpy().astype('u1')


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
                batch[:,6:] = batch[:,6:].gather(1,swap[i-1,:,:,None].expand(-1,-1,512))
            trace[i-1].copy_(step(batch,rate[i-1]))
        if i%100==0 or i==path.STEPS:
            assert torch.isfinite(trace[max(0,i-100):i]).all()
            now = time.monotonic()
            if i<path.STEPS and (now-start>=900 or now>=expires):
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


def fits(out,f367,pilot,draws,check,verify):
    expires = time.monotonic()+2600
    training = load(out/'scores.json')['training'] if verify else {}
    tree = writer(f367)
    assert frozen_hash(tree)==check['frozen']
    val = twin.features(tree,pilot)
    start = time.monotonic()
    archive = school(tree,draws[0])
    code = fingerprint(archive.cpu().numpy())
    seconds = time.monotonic()-start
    print('Hybrid','training inputs',seconds,code,flush=True)
    for label in ('Hybrid','Shuffled'):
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


def paired(metrics):
    h,b = metrics['Hybrid'],metrics['Three']
    diff = np.column_stack([h[0]-b[0],h[1]-b[1],
                            h[2]-metrics['Shuffled'][2],h[2]-metrics['Wrong'][2]])
    rng = np.random.default_rng(3981)
    draws = np.concatenate([diff[rng.integers(len(diff),size=(100,len(diff)))].mean(1) for _ in range(50)])
    values = np.vstack([diff.mean(0),np.quantile(draws,[.025,.975],axis=0)]).T
    return dict(zip(('joint','ids','shuffled','wrong'),values.tolist(),strict=True))


def verdict(rows,total,intervals,training):
    complete = all(x['reason']=='complete' for x in training.values())
    checks = {k:intervals[k][1]>=(.02 if k in ('joint','ids') else .30) for k in intervals}
    checks.update(found=rows['Hybrid']['found']>=.95*total,
                  preserved=rows['Hybrid']['joint']>=.70*rows['HybridOracle']['joint'])
    decision = ('success' if all(checks.values()) else 'negative') if complete else 'inconclusive'
    return dict(decision=decision,checks=checks,paired=intervals)


@torch.no_grad()
def route(net,tree,packet,q,restored,beams):
    parts = {}
    for i in range(0,len(packet),512):
        sl = slice(i,i+512)
        matrix = twin.exhaustive(net,twin.atlas(tree,packet[sl],q[sl]))
        assert torch.isfinite(matrix).all()
        parts.setdefault('matrix',[]).append(matrix.cpu().numpy())
        for width in beams:
            data = exercise(tree,net,packet[sl],q[sl],restored[sl],width,matrix)
            for k,v in data.items():
                parts.setdefault(k+str(width),[]).append(v)
    return {k:np.concatenate(v) for k,v in parts.items()}


@torch.no_grad()
def evaluate(out,f367,f381,ids,training,qualification,verify):
    q,a = split(ids)
    unique = path.unique(q)
    direct = np.tile(SLOTS,(len(q),1))
    rows,raw,metrics = {},{},{}
    def measure(label,choice,answer):
        rows[label] = prior.summarize(choice,answer,a,unique)
        address = choice==SLOTS
        hits = answer==a
        metrics[label] = ((address&hits.all(-1)).mean(1),hits.mean((1,2)),address.mean(1))
        print(label,rows[label],flush=True)
    archive = load(f381/'verified.json')
    with np.load(f381/'Three.npz') as earlier:
        measure('Three',earlier['address1'],earlier['answer1'])
    assert rows['Three']==archive['rows']['Three']
    for k in ('ThreeBeam','ThreeOracle','ThreeFull','ExactPrefix','LiteralPrefix','LiteralDirect'):
        rows[k] = archive['rows'][k]
    tree = writer(f367)
    assert frozen_hash(tree)==qualification['frozen']
    root,wire,_ = short.encode(tree,ids,'Hybrid')
    saved = prior.text.exchange(out/'Hybrid.bin',wire.tobytes(),verify)
    raw['Hybrid.bin'] = digest(out/'Hybrid.bin')
    del wire
    packet = np.frombuffer(saved,dtype='u1').reshape(len(ids),192)
    restored = short.choices(tree,packet.reshape(-1,96),'Hybrid').reshape(-1,128)
    raw['Hybrid-audit.npz'] = store(out,'Hybrid-audit',dict(root=root.half().cpu().numpy(),pred=restored),verify)
    del root
    decoded_q,decoded_a = split(restored)
    measure('HybridOracle',direct,read(decoded_a,direct))
    choice = path.prefix(q,decoded_q)
    measure('HybridFull',choice,read(decoded_a,choice))
    for key in ('Hybrid','Swap','Wrong','Shuffled'):
        label = 'Shuffled' if key=='Shuffled' else 'Hybrid'
        check = training[label]
        weights = out/(label+'.pt')
        assert digest(weights)==check['weights'] and digest(out/(label+'-steps.npz'))==check['log']
        net = twin.Twin((torch.empty(4,512),torch.empty(4,512)))
        net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        net.cuda().eval().requires_grad_(False)
        beams = (1,2) if key=='Hybrid' else (1,)
        cue = path.wrong(q) if key=='Wrong' else q
        actual,all_words = (twin.swap(packet),np.roll(restored,64,1)) if key=='Swap' else (packet,restored)
        test = route(net,tree,actual,cue,all_words,beams)
        test.update(cue_digest=np.array(fingerprint(cue)),wire_digest=np.array(fingerprint(actual)))
        raw[key+'.npz'] = store(out,key,test,verify)
        if key=='Swap':
            ties = symmetry(known['matrix'],known['address1'],known['answer1'],
                            test['matrix'],test['address1'],test['answer1'])
            # Score the swapped experiment at the original locations.
            measure('Swap',test['address1']^4,test['answer1'])
        else:
            if key=='Hybrid':
                known = test
            for width in beams:
                measure(key+('Beam' if width==2 else ''),test['address'+str(width)],test['answer'+str(width)])
    assert frozen_hash(tree)==qualification['frozen']
    return dict(rows=rows,raw=raw,ties=ties,bytes=len(saved),queries=unique.size,unique=int(unique.sum()),
                **verdict(rows,unique.size,paired(metrics),training))


def run(mode,out,f257,f348,f357,f367,f381):
    torch.set_float32_matmul_precision('highest')
    cfg,pilot,ids,draws = inputs(f257,f348,f357,f367,f381)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,cfg,f257,f367,pilot)
    verify = mode=='verify'
    known = load(out/'setup.json')
    qualification = known.pop('qualification')
    assert known.pop('observations') and cfg==known
    if not verify:
        assert {p.name for p in out.iterdir()}=={'setup.json'}
    training = fits(out,f367,pilot,draws,qualification,verify)
    summary = evaluate(out,f367,f381,ids,training,qualification,verify)
    result = dict(setup=digest(out/'setup.json'),training=training,**summary)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F398',result['decision'],result['checks'],result['paired'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
