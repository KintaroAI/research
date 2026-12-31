"""F511. Change only the destination of the eight supplied keys within F510."""
from unittest.mock import patch
import torch
import numpy as np
import recsa_expose as access
from recsa_scales import strict

AGES = (256,128,512,1024)


def place(pos,age):
    """Use the identical group start on both addresses. Leave the real origin alone."""
    original = access.places
    def slots(cue,arm):
        src,_ = original(cue,arm)
        return src,pos-age
    return patch.object(access,'places',slots)


def run(model,x,a,key,age=0,wrong=False):
    n = len(x)
    ids = torch.as_tensor(x.reshape(n*2,-1),device='cuda')
    pos = torch.as_tensor(a['q'].repeat(2),device='cuda')
    cue = torch.as_tensor(a['cue'].repeat(2),device='cuda')
    tgt = torch.as_tensor(a['tgt'].repeat(2,axis=0),device='cuda')
    scores,first,attention = [],[],[]
    arm = 'WrongNear' if wrong else 'TrueNear'
    for i in range(0,2*n,4):
        sl = slice(i,i+4)
        inputs = model,ids[sl],pos[sl],cue[sl]
        if key=='Age4':
            z = access.age.forward(model,ids[sl],'Age4',pos[sl])
        else:
            if age:
                with place(pos[sl],age):
                    z,read = access.forward(*inputs,arm)
            else:
                z,read = access.forward(*inputs,arm)
            attention.append(read)
        scores.append(z.double().log_softmax(-1).gather(-1,tgt[sl])/np.log(2))
        first.append(z.argmax(-1))
    a[key+'_scores'] = torch.cat(scores).reshape(n,2,2).cpu().numpy()
    a[key+'_first'] = torch.cat(first).reshape(n,2).cpu().numpy().astype('i2')
    if attention:
        a[key+'_attention'] = torch.cat(attention).reshape(n,2,4,4,8).cpu().numpy()
        assert np.isfinite(a[key+'_attention']).all()
    assert np.isfinite(a[key+'_scores']).all()
    wins = int(strict(a[key+'_scores']).sum())
    print(n,key,'pairs',wins,flush=True)
    return wins


def interval(x):
    draw = np.random.default_rng(5111).integers(len(x),size=(5000,len(x)))
    return [int(x.sum()),*np.quantile(x[draw].sum(1),[.025,.975]).tolist()]


def decision(n,gain,over,same,total):
    point = min(gain[0],over[0])>=n//128*10
    sure = min(gain[1],over[1])>0
    result = 'negative' if not point else 'success' if sure else 'inconclusive'
    return dict(access=result,retention='success' if same*5>=4*total else 'negative')


def report(a,ages):
    wins,rows,verdict = {},{},{}
    for key in ['Age4','TrueNear']+[s+str(i) for i in ages for s in ('True','Wrong')]:
        z = a[key+'_scores']
        win = wins[key] = strict(z)
        row = rows[key] = dict(pairs=int(win.sum()),first=int((a[key+'_first']==a['tgt']).sum()))
        if key!='Age4':
            w = a[key+'_attention']
            focus = np.take_along_axis(w,a['cue'][:,None,None,None,None]%8,axis=-1)
            row['peak'] = float(focus.max((2,3,4)).mean())
            row['gain'] = interval(win-wins['Age4'])
            row['over_near'] = interval(win-wins['TrueNear'])
            row['same'] = int((win*wins['TrueNear']).sum())
    for age in ages:
        key = 'True'+str(age)
        row = rows[key]
        row['over_wrong'] = interval(wins[key]-wins['Wrong'+str(age)])
        verdict[str(age)] = decision(len(a['cue']),row['gain'],row['over_wrong'],
                                     row['same'],rows['TrueNear']['pairs'])
    return dict(rows=rows,decision=verdict)
