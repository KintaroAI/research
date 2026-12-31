"""F568. Independent CPU audit of compact selectors, samples and all forecast prices."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
from audit552 import EQ,TOL,fp,decode,close,costs as three,interval
from audit559 import check_geometry
import recsa_contcheck as source
import recsa_contstory as src

ARMS = ('Full','Stride','Spread','Layer','Value','Shift')


def unpack(bits):
    powers = np.array([1,4,16,64],dtype=int)
    x = ((bits[...,None]//powers)%4)
    return x.reshape(*bits.shape[:-1],8)


def samples(data,base,at,y):
    for i in (0,1024):
        # A narrow fallback does not consult any packed offsets.
        v = decode(data['v'+str(i)])
        assert v.shape==(4,4,8,32,64)
        values = (v*v).sum(-1).reshape(4,4,8,8,4)
        winner = values.argmax(-1)
        winner[:,:,at[i,:8]>=15360] = 0
        EQ(unpack(data['offset'][i,:,:,:8]),winner)
        z = data['z'+str(i)]
        assert fp(z)==data['hash'][i]
        logits = decode(z)
        highest = logits.max(-1)
        EQ(highest[0],base['peak'][i,0])
        EQ(highest[1:],decode(data['peak'][i]))
        true = logits[:,np.arange(128),y[i]]
        EQ(true[0],base['raw'][i,0])
        EQ(true[1:],decode(data['raw'][i]))
        normal = np.logaddexp.reduce(logits,axis=-1)
        close(normal[0],base['normal'][i,0])
        close(normal[1:],data['normal'][i])
        prob = np.exp(logits-highest[...,None])
        prob /= prob.sum(-1,keepdims=True)
        scaled = np.maximum(prob[:1]*2**(-.05),prob[1:]*data['scale'][i,:,:,None])
        close(scaled.sum(-1),1.)
        assert np.log2(prob[:1]/scaled).max()<=.05+TOL
        EQ(scaled.argmax(-1),data['top'][i,4:])
        EQ(prob[1:].argmax(-1),data['top'][i,:4])


def price(a,b):
    assert a['error'].max()<=TOL and a['worst'].max()<=.05+TOL
    assert len(set(a['hash']))==2048
    assert np.all((a['scale']>0)&(a['scale']<=1.))
    orig = np.exp(b['raw'][:,:1]-b['normal'][:,:1])
    prob = np.exp(decode(a['raw'])-a['normal'])
    guarded = np.maximum(2**(-.05)*orig,a['scale']*prob)
    total = -np.log2(np.concatenate([prob,guarded],axis=1))
    assert (total[:,4:]-b['loss'][:,:1]).max()<=.05+TOL
    raw = np.exp(decode(a['peak'])-a['normal'])*a['scale']
    old = np.exp(b['peak'][:,:1]-b['normal'][:,:1])*2**(-.05)
    winner = a['top'][:,4:]
    assert np.all(((raw>=old-TOL)&(a['top'][:,:4]==winner))|
                  ((old>=raw-TOL)&(b['top'][:,:1]==winner)))
    return total


def exposures(raw,loc,panel,lex):
    output = {name:{'hits':0,'visits':0} for name in ARMS}
    layer,head = np.indices((4,4))
    for i,j in zip(*np.nonzero(panel['cue'][128:]>=0)):
        v = unpack(raw['offset'][i,:,:,j])
        target = panel['target'][128+i,j]
        x = panel['Interrupted'][128+i]
        a,b = panel['source'][128+i]
        at = loc[i,j]
        size = 8 if at>=15360 else 32
        start = at-at%size
        count = {name:np.zeros((4,4),bool) for name in ARMS}
        for t in range(start,start+size):
            if t<a or t>=b-24 or x[t]!=target or not lex['complete'][x[t+1]]:
                continue
            if size==8:
                for name in ARMS:
                    count[name][:] = True
                break
            k,phase = divmod(t-start,4)
            count['Full'][:] = True
            count['Stride'] |= phase==1
            count['Spread'] |= (head+layer+1)%4==phase
            count['Layer'] |= (layer+1)%4==phase
            count['Value'] |= v[:,:,k]==phase
            count['Shift'] |= v[:,:,k+1 if k%2==0 else k-1]==phase
        for name,mask in count.items():
            output[name]['hits'] += int(mask.any())
            output[name]['visits'] += int(mask.sum())
    return output


def verify(report,bases,record,earlier,panel):
    draw = np.random.default_rng(5681).integers(2048,size=(5000,2048))
    y = panel['target'][128:]
    repeated = panel['cue'][128:]>=0
    savings = {}
    for g in src.GROUPS:
        old = bases[g]
        base = old['loss'][:,0]
        correct = old['top'][:,0]==y
        ref,now = earlier[g],record[g]
        before,after = three(ref,old,y),price(now,old)
        results = savings[g] = {}
        for j,name in enumerate(ARMS):
            for k,mode in enumerate(('raw','floor')):
                if j<2:
                    index = 2*j+3*k
                    p,top = before[:,index],ref['top'][:,index]
                else:
                    index = j-2+4*k
                    p,top = after[:,index],now['top'][:,index]
                gain = base-p
                r = report[g][name][mode]
                close(interval(gain,draw),r['saved'])
                close(gain[repeated].mean(),r['repeated'])
                close(gain[~repeated].mean(),r['other'])
                close(-gain.min(),r['worst'])
                assert (gain.sum(1)<0).sum()==r['stories']
                assert (gain<-.05-TOL).sum()==r['over']
                yes = top==y
                assert r['first']==yes.sum()
                assert r['fixed']==(yes&~correct).sum()
                assert r['lost']==(~yes&correct).sum()
            results[name] = gain
    inter = savings['Interrupted']
    signal = {a:inter[a]-savings['Removed'][a] for a in ARMS}
    match = dict(Spread='Layer',Value='Shift')
    def judge(miss,weak):
        return 'negative' if miss else 'inconclusive' if weak else 'success'
    for arm in ARMS:
        x = report['criteria'][arm]
        close(inter[arm].sum()/inter['Full'].sum(),x['gain_ratio'])
        close(signal[arm].sum()/signal['Full'].sum(),x['source_ratio'])
        close(interval(signal[arm],draw),x['source'])
        if arm not in ARMS[2:]:
            continue
        close(interval(inter[arm]-.70*inter['Full'],draw),x['margin'])
        close(interval(signal[arm]-.70*signal['Full'],draw),x['specific'])
        close(interval(inter[arm]-inter['Stride'],draw),x['stride'])
        ctrl = [report[g][arm]['floor']['saved'] for g in ('Removed','Intact')]
        test = dict(retention=judge(min(x['gain_ratio'],x['source_ratio'])<.8,
                                    min(x['margin'][1],x['specific'][1])<=0),
                    safety=judge(any(z[0]<-.001 for z in ctrl),any(z[1]<-.001 for z in ctrl)))
        if arm in match:
            close(interval(inter[arm]-inter[match[arm]],draw),x['matched'])
            close(interval(signal[arm]-signal[match[arm]],draw),x['matched_source'])
            test['attribution'] = judge(min(x['matched'][0],x['stride'][0])<.0005,
                                      min(x['matched'][1],x['stride'][1])<=0)
        assert test==x['decision']
    assert report['decision']==report['criteria']['Spread']['decision']


def main(out,root):
    cfg = load(out/'setup.json')
    report = load(out/'verified.json')
    f543 = root/'exp_00543/001_continuous'
    f552 = root/'exp_00552/001_grid'
    f559 = root/'exp_00559/001_span'
    for name,folder in [('f543',f543),('f552',f552),('f559',f559),('new',out)]:
        path = folder/'verified.json'
        if name!='new':
            assert digest(path)==cfg[name]
        ref = load(path)
        assert ref==load(folder/'scores.json')
        assert ref['setup']==digest(folder/'setup.json')
        for file,h in ref['files'].items():
            assert digest(folder/file)==h
    for file,h in cfg['code'].items():
        assert digest(src.HERE/(file+'.py'))==h
    assert cfg['pilot']==digest(out/'pilot.npz') and all(x['value']==0 for x in cfg['observations'])
    assert cfg['storage']==dict(raw=96731136,pairs=67584,keys=17301504,values=8650752,
                                 offset_bytes=61440,old=15360,exact=384)
    panel = dict(np.load(f543/'panel.npz'))
    lex = dict(np.load(root/src.F534/'lex.npz'))
    assert source.check(f543,root,panel,lex)==cfg['support']
    bases,records,previous = {},{},{}
    targets = panel['target'][128:]
    for group in src.GROUPS:
        with np.load(f543/(group+'-scores.npz')) as f:
            base = bases[group] = {k:f[k] for k in ('loss','top','raw','normal','peak')}
        original = previous[group] = dict(np.load(f559/(group+'-outputs.npz')))
        raw = records[group] = dict(np.load(out/(group+'-outputs.npz')))
        bank = 'Removed' if group=='Intact' else group
        at = np.load(f552/(bank+'-Fixed.npz'))['at'].astype(int)
        short = check_geometry(cfg['coverage'][group],group,panel,lex,at)
        assert not raw['offset'].transpose(0,3,1,2,4)[short].any()
        samples(raw,base,at,targets)
        for j in range(4):
            for k in ('raw','peak','normal','top','scale'):
                EQ(raw[k][:,j][short],original[k][:,2][short])
            EQ(raw['top'][:,j+4][short],original['top'][:,5][short])
        if group=='Interrupted':
            assert exposures(raw,at,panel,lex)==report['repeats']
    verify(report,bases,records,previous,panel)
    print('F568 CPU audit passed. Cache data, sampled selectors, reach, outcomes and decisions match.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))
