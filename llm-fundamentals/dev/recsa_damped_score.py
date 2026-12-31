"""F577. Fixed forecast mixture and preregistered paired comparisons."""
import math
import numpy as np
import torch
from recsa_damped_read import ARMS
from recsa_contstory import REPORT,GROUPS
from recsa_gridread import decode
from recsa_gridscore import row
from recsa_contmeasure import confidence,forecast
from recsa_protect import TOL
from subword_common import fingerprint

LIMIT = -math.log2((1+2*2**(-.05))/3)


def mix(plain,guarded):
    return (plain+2*guarded)/3


def distributions(z):
    info,guarded = forecast(z)
    base = (z[:,:1].double()-info['normal'][:,:1,:,None]).exp()
    damped = mix(base,guarded)
    harmful = -(damped/base).amin(-1).log2()
    error = (damped.sum(-1)-1).abs()
    assert float(harmful.max())<=LIMIT+TOL and float(error.max())<=TOL
    info['top'] = torch.cat((info['top'],damped.argmax(-1)),1)
    info['mixed_worst'] = harmful
    info['mixed_error'] = error
    return info,guarded,damped


def costs(data):
    raw = (data['normal']-decode(data['raw']))/np.log(2.)
    base = raw[:,:1]
    floor = np.minimum(base+.05,raw[:,1:]-np.log2(data['scale']))
    joint = np.log2(3.)-np.logaddexp2(-base,1-floor)
    return np.concatenate((raw,floor,joint),axis=1)


def pack(z,targets,codes):
    info,guarded,blended = distributions(z)
    raw = z.gather(-1,targets[:,None,:,None].expand(-1,4,-1,-1))[...,0]
    items = dict(raw=raw.contiguous().view(torch.uint16),
         peak=info['peak'].bfloat16().contiguous().view(torch.uint16),
         top=info['top'].to(torch.int16),normal=info['normal'],scale=info['scale'],
         offset=codes)
    for k in ('worst','error','mixed_worst','mixed_error'):
        items[k] = info[k].amax(-1)
    out = {k:x.cpu().numpy() for k,x in items.items()}
    out['hash'] = np.array([fingerprint(x) for x in z.view(torch.uint16).cpu().numpy()])
    prices = costs(out)
    for p,i in [(guarded,4),(blended,7)]:
        true = -p.gather(-1,targets[:,None,:,None].expand(-1,3,-1,-1))[...,0].log2()
        np.testing.assert_allclose(true.cpu().numpy(),prices[:,i:i+3],rtol=0,atol=TOL)
    return out


def decision(g,s,left,right,main,specific,removed,intact):
    def mark(ok,clear):
        return 'negative' if not ok else 'success' if clear else 'inconclusive'
    return dict(retention=mark(min(g,s)>=.8,min(left[1],right[1])>0),
                selection=mark(min(main[0],specific[0])>=.005,min(main[1],specific[1])>0),
                safety=mark(min(removed[0],intact[0])>=-.001,min(removed[1],intact[1])>=-.001))


def evaluate(panel,records):
    draw = np.random.default_rng(5771).integers(REPORT,size=(5000,REPORT))
    y = panel['target'][128:]
    events = panel['cue'][128:]>=0
    result,gains = {},{}
    for group in GROUPS:
        data = records[group]
        score = costs(data)
        base = score[:,0]
        top = data['top'][:,0]
        table = result[group] = dict(baseline=float(base.mean()),first=int((top==y).sum()))
        g = gains[group] = {}
        for k,prefix in enumerate(('Raw','Floor','Mix')):
            for j,arm in enumerate(ARMS):
                name = prefix+arm
                i = 1+k*3+j
                delta = g[name] = base-score[:,i]
                table[name] = row(delta,top,data['top'][:,i],y,events,draw)
    x = gains['Interrupted']
    effect = {k:v-gains['Removed'][k] for k,v in x.items()}
    result['source'] = {name:confidence(x,draw) for name,x in effect.items()}
    new,ref = 'MixValue','FloorFull'
    g,s = float(x[new].mean()/x[ref].mean()),float(effect[new].mean()/effect[ref].mean())
    assert x[ref].mean()>0 and effect[ref].mean()>0
    a = confidence(x[new]-.7*x[ref],draw)
    b = confidence(effect[new]-.7*effect[ref],draw)
    c = confidence(x[new]-x['MixShift'],draw)
    d = confidence(effect[new]-effect['MixShift'],draw)
    result['criteria'] = dict(gain_ratio=g,source_ratio=s,margin=a,specific=b,shift=c,shift_source=d,
        full=confidence(x[new]-x['MixFull'],draw),unmixed=confidence(x['FloorValue']-x[ref],draw))
    result['decision'] = decision(g,s,a,b,c,d,result['Removed'][new]['saved'],result['Intact'][new]['saved'])
    return result
