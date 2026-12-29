"""F152. Isolate the effect of a name on scoring its next mention."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch
import time

from crossed_graph import digest,write
from story_corpus import BASE,canonical,fingerprint
from check_story_depth import load_model
from story_sample import Stream

SPEC = Path(__file__).resolve().parents[1]/'tasks/00140-story-name.json'
PAIRS=(('Lily','Lucy'),('Tom','Sam'),('Ben','Max'),('Mia','Amy'),('Tim','Bob'),
       ('Anna','Emma'),('Sara','Rose'),('Jack','John'))
GROUPS=('0–127','128–255','256–511','640+')
N, PILOT, T=128,32,2048
WORD=re.compile(r'\b(?:'+'|'.join(name for pair in PAIRS for name in pair)+r')\b')


def proposals(text):
    """Yield only whole words. Reject alternative evidence inside other words."""
    positions={}
    for match in WORD.finditer(text):
        positions.setdefault(match.group(),[]).append(match.span())
    for pair in PAIRS:
        for i,name in enumerate(pair):
            spans=positions.get(name,[])
            if len(spans)<2:
                continue
            (first,after),(query,end)=spans[:2]
            before=text[:first].encode()
            gap=text[after:query].encode()
            n=len(gap)
            if (511<n<640) or len(text[:end].encode())>T:
                continue
            prefix=text[:query].casefold()
            if prefix.count(name.casefold())!=1 or pair[1-i].casefold() in prefix:
                continue
            group=next(j for j,v in enumerate((127,255,511,T)) if n<=v)
            yield dict(pair=pair,original=i,first=len(before),target=len(text[:query].encode()),
                       gap=n,group=group,template=canonical((before+b'\0'+gap).decode()).hex())


def select(prior):
    used=set()
    for file in sorted(prior['shards']):
        blob=(BASE/file).read_bytes()
        assert fingerprint(blob)==prior['shards'][file]
        # Exclude every source document in these shards. A strict superset
        # of the training and validation abbreviations, including last tails.
        used.update(canonical(item['story']) for item in json.loads(blob))
    candidates=Counter()
    keep=[[] for _ in GROUPS]
    templates=set()
    blob=(BASE/'data01.json').read_bytes()
    for i,item in enumerate(json.loads(blob)):
        text=item['story'].strip()
        h=canonical(text)
        if h in used:
            continue
        used.add(h)
        p=max(proposals(text),key=lambda r:r['gap'],default=None)
        if p is None or p['template'] in templates:
            continue
        templates.add(p['template'])
        g=p['group']
        candidates[g]+=1
        if len(keep[g])<N+(PILOT if g==0 else 0):
            keep[g].append(dict(p,index=i,doc=h.hex()))
    return (sum([g[:N] for g in keep],[]), keep[0][N:],
            dict(eligible=[candidates[i] for i in range(4)],data01=fingerprint(blob)))


def expand(rows,data):
    """[story, earlier name, candidate, context]. Right padding is ignored."""
    x=torch.zeros(len(rows),2,2,T,dtype=torch.uint8)
    for i,r in enumerate(rows):
        source=data[r['index']]['story'].strip()
        assert canonical(source).hex()==r['doc']
        raw=source.encode()
        n=len(r['pair'][0])
        start,t=r['first'],r['target']
        assert start+n+r['gap']==t and raw[start:start+n]==raw[t:t+n]==r['pair'][r['original']].encode()
        for j,a in enumerate(r['pair']):
            for k,b in enumerate(r['pair']):
                y=raw[:start]+a.encode()+raw[start+n:t]+b.encode()
                assert len(y)==t+n and len(y)<=T
                x[i,j,k,:len(y)]=torch.tensor(list(y),dtype=torch.uint8)
        assert torch.equal(x[i,0,:,:start],x[i,1,:,:start])
        assert torch.equal(x[i,0,:,start+n:],x[i,1,:,start+n:])
        assert torch.equal(x[i,:,0,:t],x[i,:,1,:t])
    return x


def differences(scores):
    """Rows are contexts. Columns are candidate log2 probabilities."""
    a,b=(scores[:,:,0]-scores[:,:,1]).T
    return a,b


def measures(scores,rows):
    a,b=differences(scores)
    correct=((a>0).astype(float)+(b<0)+.5*(a==0)+.5*(b==0))/2
    both=(a>0)&(b<0)
    opposite=(a<0)&(b>0)
    difference=(a-b)/2
    orig=np.where([r['original']==0 for r in rows],a,-b)
    result=dict(n=len(scores),accuracy=float(correct.mean()),both=int(both.sum()),
                reversed=int(opposite.sum()),positive=int((difference>0).sum()),
                median=float(np.median(difference)),mean=float(difference.mean()),
                original=float(((orig>0)+.5*(orig==0)).mean()))
    return result,both,correct


@torch.inference_mode()
def score(m,rows,ids,erase=False,device='cuda',pad=0):
    results=[]
    for i in range(0,len(rows),2):
        chunk=rows[i:i+2]
        data=ids[i:i+2].flatten(0,2).to(device=device,dtype=torch.long)
        pos=torch.tensor([r['target'] for r in chunk],device=device).repeat_interleave(4)
        width=torch.tensor([len(r['pair'][0]) for r in chunk],device=device).repeat_interleave(4)
        if pad:
            data.masked_fill_(torch.arange(T,device=device)[None,:]>=(pos+width)[:,None],pad)
        z=m(data,erase=erase)
        ix=torch.arange(len(data),device=device)[:,None]
        offset=torch.arange(4,device=device)
        where=(pos[:,None]+offset).clamp_max(T-1)
        logits=z[ix,where-1].double().log_softmax(-1)
        lp=logits.gather(-1,data[ix,where].unsqueeze(-1)).squeeze(-1)
        log2p=lp.masked_fill(offset>=width[:,None],0).sum(-1)/math.log(2)
        results.append(log2p.view(-1,2,2))
    return torch.cat(results).cpu().numpy()


@torch.inference_mode()
def stream_error(model,row,x):
    end=row['target']+len(row['pair'][0])
    data=x.flatten(0,1).long()
    parallel=model(data)
    serial=Stream(model,4)
    error=0
    for i in range(end-1):
        z=serial.step(data[:,i])
        if i>=row['target']-1:
            error=max(error,float((z-parallel[:,i]).abs().max()))
    return error


def evidence(paths):
    prior=read(paths/'verified.json')
    assert prior['qualified'] and all(prior['stable'][arm+'-'+str(s)]
              for s in (1461,1462) for arm in ('Dense','Cross'))
    # The primary gates stand independently of failures of optional controls.
    # A comparison reader is usable only as a complete, healthy pair.
    keep={arm for arm in {k.split('-')[0] for k in prior['fits']}
          if all(f'{arm}-{s}' in prior['fits'] and prior['stable'][f'{arm}-{s}']
                 for s in (1461,1462))}
    prior['skipped']=[k for k in prior['fits'] if k.split('-')[0] not in keep]
    prior['fits']={k:v for k,v in prior['fits'].items() if k not in prior['skipped']}
    return prior


def read(path):
    return json.loads(path.read_text())


def names(prior):
    return [key for key in prior['fits'] if key.split('-')[0] in ('Dense','Cross')]


def reader(paths,prior,label):
    file=paths/(label+'-final.pt')
    assert digest(file)==prior['fits'][label]['final']['checkpoint_sha']
    return load_model(file,label.split('-')[0])


def prepare(paths):
    prior=evidence(paths)
    rows,pilot,meta=select(prior['corpus'])
    assert len(rows)==4*N and len(pilot)==PILOT and len(names(prior))==4
    assert len(set(r['doc'] for r in rows+pilot))==len(rows)+len(pilot)
    inputs=expand(rows+pilot,read(BASE/'data01.json'))
    return prior,rows,pilot,meta,inputs


def configure():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert '4090' in torch.cuda.get_device_name()
    assert torch.get_float32_matmul_precision()=='highest'


def identities(paths):
    return dict(spec_sha256=digest(SPEC),prior=digest(paths/'verified.json'),
                code={k:digest(Path(__file__).with_name(k+'.py')) for k in
                      ('story_name','crossed','story_corpus','check_story_depth','story_sample')})


def controls(rows):
    oracle=np.tile(np.eye(2),(len(rows),1,1))
    reverse=oracle[:,:,::-1].copy()
    bias=np.tile([1.,0.],(len(rows),2,1))
    result=[measures(case,rows)[0] for case in (oracle,reverse,bias)]
    assert result[0]['both']==len(rows) and result[1]['reversed']==len(rows)
    return result


@torch.inference_mode()
def future_error(reader,rows,ids):
    # Change the target and the whole suffix, retaining only the legal prefix.
    # Check the logits that the scorer reads, including the last name byte.
    batch=ids.flatten(0,2).long().cuda()
    answer=reader(batch)
    maxerr=0
    for j in range(4):
        x=batch.clone()
        where=torch.tensor([r['target']+min(j,len(r['pair'][0])-1) for r in rows],
                           device='cuda').repeat_interleave(4)
        mask=torch.arange(T,device='cuda')[None,:]>=where[:,None]
        x[mask]=(x[mask]+19)%256
        z=reader(x)
        at=(torch.arange(len(x),device='cuda'),where-1)
        maxerr=max(maxerr,float((answer[at]-z[at]).abs().max()))
    return maxerr


def setup(out,paths):
    configure()
    out.mkdir(exist_ok=True,parents=True)
    assert not (out/'setup.json').exists()
    prior,rows,pilot,meta,x=prepare(paths)
    far=slice(3*N,4*N)
    sizes=Counter(r['group'] for r in rows)
    assert len(sizes)==4
    obs=[]
    def add(metric,group,value,count):
        obs.append(dict(metric=metric,group=group,value=value,count=count))
    n=len(rows)+len(pilot)
    add('errors','paired inputs',0,n)
    add('overlap','prior documents',0,n)
    add('smallest','gap stratum',min(sizes.values()),4)
    ids=x[-PILOT:]
    oracle,reverse,bias=controls(rows+pilot)
    add('accuracy','oracle',oracle['accuracy'],n*2)
    add('accuracy','wrong name',reverse['accuracy'],n*2)
    add('accuracy','prior',bias['accuracy'],n*2)
    add('both correct','prior',bias['both'],n)
    runs={}
    for label in names(prior):
        model=reader(paths,prior,label)
        gap=stream_error(model.double(),pilot[0],ids[0])
        model.float().cuda()
        near=score(model,pilot,ids)
        stats=measures(near,pilot)[0]
        item=dict(pilot=stats,cache=gap,future=future_error(model,pilot[:2],ids[:2]),
                  checkpoint=prior['fits'][label]['final']['checkpoint_sha'])
        if label.startswith('Cross'):
            erased=score(model,rows[far],x[far],erase=True)
            item['erased']=float(np.abs(erased[:,0]-erased[:,1]).max())
        runs[label]=item
        print(label,item)
    add('mismatch','primary weights',0,len(runs))
    add('min accuracy','near pilot',min(r['pilot']['accuracy'] for r in runs.values()),len(runs))
    erased=[r['erased'] for r in runs.values() if 'erased' in r]
    add('erased difference','far',max(erased),N*len(erased))
    add('future effect','logits',max(r['future'] for r in runs.values()),len(runs))
    add('cache error','FP64',max(r['cache'] for r in runs.values()),len(runs))
    data=dict(**identities(paths),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
              rows=rows,pilot=pilot,inputs=fingerprint(x.numpy()),selection=meta,
              fits=runs,observations=obs,skipped=prior['skipped'])
    print(meta,obs)
    write(out/'setup.json',data)


def check_setup(out,paths):
    info=read(out/'setup.json')
    assert all(info[k]==v for k,v in identities(paths).items())
    obs={(o['group'],o['metric']):o for o in info['observations']}
    limits=read(SPEC)
    assert len(obs)==sum(len(limits[k]) for k in ('input','control','measurement'))
    for section in ('input','control','measurement'):
        for rule in limits[section]:
            o=obs[rule['group'],rule['metric']]
            assert o['count']>=rule['min_count']
            a,b=o['value'],rule['limit']
            assert {'>=':a>=b,'<=':a<=b,'==':a==b}[rule['op']],o
    rows=info['rows']
    cases=rows+info['pilot']
    data=(BASE/'data01.json').read_bytes()
    assert fingerprint(data)==info['selection']['data01']
    x=expand(cases,json.loads(data))
    assert fingerprint(x.numpy())==info['inputs']
    return rows,x[:len(rows)]


def run(out,paths):
    from check_story_depth import fp64_check
    configure()
    prior=evidence(paths)
    rows,x=check_setup(out,paths)
    times={}
    results={}
    for label in prior['fits']:
        arm,seed=label.split('-')
        assert prior['stable'][label],label
        for erase in ([False,True] if arm in ('Cross','Tree') else [False]):
            key=(arm+('Erased' if erase else '')+'-'+seed)
            model=reader(paths,prior,label)
            sample=x[3*N,0,1].long()
            err=fp64_check(model,arm,sample,erase=erase)
            model.cuda()
            torch.cuda.synchronize()
            start=time.perf_counter()
            raw=score(model,rows,x,erase=erase)
            times[key]=time.perf_counter()-start
            assert np.isfinite(raw).all()
            if erase or arm=='Local':
                assert np.abs(raw[3*N:,0]-raw[3*N:,1]).max()<=1e-6
            stats=[measures(raw[i:i+N],rows[i:i+N])[0] for i in range(0,4*N,N)]
            results[key]=dict(label=label,erase=erase,error=err,
                              checkpoint=prior['fits'][label]['final']['checkpoint_sha'],
                              scores=raw.tolist(),stats=stats)
            print(key,'seconds',round(times[key],2),'both',[s['both'] for s in stats],
                  'far',stats[-1])
    write(out/'scores.json',dict(setup=digest(out/'setup.json'),fits=results,times=times))


if __name__=='__main__':
    {'setup':setup,'run':run}[sys.argv[1]](*map(Path,sys.argv[2:]))
