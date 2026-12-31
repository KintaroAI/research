"""F503. Dense-only rotary controls, measurements and paired decisions."""
import numpy as np
import torch

from recsa_prefix import inputs,ends,forecast,logits,prompt

N = 16384
NAMES = ('Original','Uniform','Graded','Bands')
CASES = ('Lead','Gap')


def frequency(name,n,device):
    assert name in NAMES and n>=4096
    j = torch.arange(32,device=device)
    base = 10000.**(-j/32)
    power = dict(Original=j*0.,Uniform=j*0.+1.,Graded=j/31,Bands=((j-15)/9).clamp(0,1))[name]
    return base/(n/4096)**power


def rotations(name,n,device):
    angle = torch.arange(n,device=device)[:,None]*frequency(name,n,device)
    return torch.stack((angle.cos(),angle.sin()))


def words(model,stream,rot):
    rows = []
    for end in ends(N):
        x,y = inputs(stream,int(end),N)
        rows.append(forecast(logits(model,None,x,rot),y))
    bits,choice = [torch.stack(z).cpu().numpy() for z in zip(*rows)]
    return dict(bits=bits,choice=choice.astype('i2'))


def names(model,data,placement,rot):
    x,q,cue = prompt.extend(data,N,placement=='Gap')
    words = torch.as_tensor(x.reshape(-1,N),device='cuda')
    pos = torch.as_tensor(q.repeat(2),device='cuda')
    answers = torch.as_tensor(data['tgt'].repeat(2,axis=0),device='cuda')
    model.rot = rot
    scores,first = [],[]
    for i in range(0,256,4):
        j = slice(i,i+4)
        z,_ = prompt.batch_read(model,words[j],pos[j],None)
        scores.append(z.double().log_softmax(-1).gather(-1,answers[j])/np.log(2))
        first.append(z.argmax(-1))
    return dict(scores=torch.cat(scores).view(128,2,2).cpu().numpy(),
                first=torch.cat(first).view(128,2).cpu().numpy().astype('i2'),cue=cue,q=q)


def interval(a):
    draws = np.random.default_rng(5031).integers(len(a),size=(5000,len(a)))
    return [float(a.mean()),*np.quantile(a[draws].mean(1),[.025,.975]).tolist()]


def strict(score):
    return ((score[:,0,0]>score[:,0,1]) & (score[:,1,1]>score[:,1,0])).astype(int)


def decide(row,benchmark):
    point = (row['margin'][0]>=0 and row['Lead']['pairs']*10>=benchmark*9
             and row['Lead']['gain'][0]>=10)
    lo = min(row['margin'][1],row['Lead']['gain'][1])
    def judge(p,b):
        return 'negative' if not p else 'success' if b else 'inconclusive'
    return dict(recovery=judge(point,lo>0),
                practical=judge(point and row['extra'][0]<.03,lo>0 and row['extra'][2]<.03))


def summary(raw):
    reset = raw['reset'].mean(1)
    base = raw['Original_bits'].mean(1)
    wins4k = strict(raw['Lead4k'])
    info,verdict = {},{}
    assert (base-reset).mean()>0
    for name in NAMES:
        current = raw[name+'_bits'].mean(1)
        row = dict(bits=float(current.mean()),extra=interval(current-reset),
                   margin=interval(base-current-.9*(base-reset)),
                   restored=float((base-current).mean()/(base-reset).mean()))
        for case in CASES:
            key = name+'_'+case
            score = raw[key+'_scores']
            wins = strict(score)
            shift = (score[:,0,0]+score[:,1,1]-score[:,0,1]-score[:,1,0])/2
            ref = strict(raw['Original_'+case+'_scores'])
            row[case] = dict(pairs=int(wins.sum()),gain=interval(128*(wins-ref)),
                             first=int((raw[key+'_first']==raw['tgt']).sum()),
                             positive=int((shift>0).sum()),median=float(np.median(shift)))
            if case=='Lead':
                row[case]['retained'] = int((wins*wins4k).sum())
        info[name] = row
        verdict[name] = decide(row,int(wins4k.sum()))
    return dict(results=info,decision=verdict,reset=float(reset.mean()),lead4k=int(wins4k.sum()))
