"""F568. Count exact key exposures, score predicted subwords and compare paired histories."""
import torch
import numpy as np
from recsa_headcache_read import ARMS,OLD,ROWS,KEEP
from recsa_contstory import REPORT,GROUPS,BANK,EQ
from recsa_gridread import decode,costs as prior_cost
from recsa_gridscore import row
from recsa_contmeasure import confidence
from subword_common import fingerprint

METHODS = ('Full','Stride',*ARMS)


def storage():
    key_bytes = 4*64
    value_bytes = 2*64
    pairs = 4*4
    return dict(raw=BANK*pairs*(key_bytes+value_bytes),pairs=ROWS*pairs,
                keys=ROWS*pairs*key_bytes,values=ROWS*pairs*value_bytes,
                offset_bytes=KEEP*pairs,old=OLD,exact=BANK-OLD)


def pack(z,targets,base,forecast,codes):
    raw = z.gather(-1,targets[:,None,:,None].expand(-1,5,-1,-1))[...,0]
    EQ(raw[:,0].float().cpu().numpy(),base['raw'][:,0])
    for k in ('top','peak','normal'):
        EQ(forecast[k][:,0].cpu().numpy(),base[k][:,0])
    items = dict(raw=raw[:,1:].contiguous().view(torch.uint16),
         peak=forecast['peak'][:,1:].bfloat16().contiguous().view(torch.uint16),
         top=forecast['top'][:,1:].to(torch.int16),normal=forecast['normal'][:,1:],
         scale=forecast['scale'],error=forecast['error'].amax(-1),
         worst=forecast['worst'].amax(-1),offset=codes)
    out = {k:x.cpu().numpy() for k,x in items.items()}
    out['hash'] = np.array([fingerprint(item) for item in z.view(torch.uint16).cpu().numpy()])
    return out


def costs(data,base):
    raw = (data['normal']-decode(data['raw']))/np.log(2.)
    protected = np.minimum(raw-np.log2(data['scale']),base['loss'][:,:1]+.05)
    return np.concatenate([raw,protected],axis=1)


def assess(g,s,main,source,r,i):
    def label(ok,clear):
        return 'negative' if not ok else 'success' if clear else 'inconclusive'
    return dict(retention=label(min(g,s)>=.80,min(main[1],source[1])>0),
                safety=label(min(r[0],i[0])>=-.001,min(r[1],i[1])>=-.001))


def attribute(matched,stride):
    if min(matched[0],stride[0])<.0005:
        return 'negative'
    return 'success' if min(matched[1],stride[1])>0 else 'inconclusive'


def repeat_detail(panel,lex,loc,packed):
    """At measured prior whole-word uses only, count access by any layer and head."""
    offsets = np.arange(4)*2
    l,h = np.indices((4,4))
    out = {name:dict(hits=0,visits=0) for name in METHODS}
    for i,j in zip(*np.nonzero(panel['cue'][128:]>=0)):
        left,right = panel['source'][128+i]
        x = panel['Interrupted'][128+i]
        ids = np.arange(left,right-24)
        good = ids[(x[ids]==panel['target'][128+i,j])&lex['complete'][x[ids+1]]]
        assert good[-1]==panel['cue'][128+i,j]
        pos = loc[i,j]
        width = 32 if pos<OLD else 8
        active = np.arange(width)+pos//width*width
        exact = np.broadcast_to(active,(4,4,width))
        if width==8:
            where = dict.fromkeys(METHODS,exact)
        else:
            value = ((packed[i,:,:,j,:,None]>>offsets)&3).reshape(4,4,8)
            source = active[::4]
            where = dict(Full=exact,Stride=np.broadcast_to(source+1,(4,4,8)),
                 Spread=source+((1+l+h)%4)[...,None],Layer=source+((1+l)%4)[...,None],
                 Value=source+value,Shift=source+value[...,np.arange(8)^1])
        for key,arr in where.items():
            seen = np.isin(arr,good).any(-1)
            out[key]['hits'] += int(seen.any())
            out[key]['visits'] += int(seen.sum())
    assert out['Full']['hits']==out['Layer']['hits']==out['Spread']['hits']==1226
    assert out['Stride']['hits']==353
    return out


def evaluate(panel,lex,at,prior,span,now):
    draw = np.random.default_rng(5681).integers(REPORT,size=(5000,REPORT))
    y = panel['target'][128:]
    repeated = panel['cue'][128:]>=0
    report,gains = {},{}
    for group in GROUPS:
        base = prior[group]
        reference = prior_cost(span[group],base)
        fresh = costs(now[group],base)
        before = base['top'][:,0]
        results = report[group] = {}
        gain = gains[group] = {}
        for j,name in enumerate(METHODS):
            if j<2:
                price,top,ix,width = reference,span[group]['top'],2*j,3
            else:
                price,top,ix,width = fresh,now[group]['top'],j-2,4
            info = results[name] = {}
            for offset,key in ((0,'raw'),(width,'floor')):
                delta = base['loss'][:,0]-price[:,ix+offset]
                info[key] = row(delta,before,top[:,ix+offset],y,repeated,draw)
            assert info['floor']['over']==0
            gain[name] = delta
    report['repeats'] = repeat_detail(panel,lex,at['Interrupted'],now['Interrupted']['offset'])
    inter = gains['Interrupted']
    source = {m:inter[m]-gains['Removed'][m] for m in METHODS}
    tests = report['criteria'] = {}
    for method in METHODS:
        a,b = inter[method],source[method]
        g,s = float(a.mean()/inter['Full'].mean()),float(b.mean()/source['Full'].mean())
        entry = tests[method] = dict(gain_ratio=g,source_ratio=s,source=confidence(b,draw))
        if method in ARMS:
            left = confidence(a-.7*inter['Full'],draw)
            right = confidence(b-.7*source['Full'],draw)
            verdict = assess(g,s,left,right,report['Removed'][method]['floor']['saved'],
                             report['Intact'][method]['floor']['saved'])
            entry.update(margin=left,specific=right,decision=verdict,
                         stride=confidence(a-inter['Stride'],draw))
    for method,control in [('Spread','Layer'),('Value','Shift')]:
        entry = tests[method]
        delta = confidence(inter[method]-inter[control],draw)
        entry.update(matched=delta,matched_source=confidence(source[method]-source[control],draw))
        entry['decision']['attribution'] = attribute(delta,entry['stride'])
    report['decision'] = tests['Spread']['decision']
    return report
