"""F574. The two kinds of stream share a prediction clock and copy policy."""
import numpy as np
from subword_common import load,digest
from recsa_echo_index import CODE,estimate
from recsa_nested_mix import mix

TRIPLE=('Interrupted','Removed','Intact')
TEXTS=('Stories','Plays')
RULES=dict(Guard=(.05,512),Half=(.5,512),One=(.01,512),Short=(.05,128))


def bind(root):
    sources={'f564':'exp_00564/001_phase','f567':'exp_00567/001_tape',
             'f569':'exp_00569/001_echo','f572':'exp_00572/001_vspans'}
    cfg={}
    setup={}
    for key,file in sources.items():
        path=root/file
        result=load(path/'verified.json')
        setup[key]=load(path/'setup.json')
        assert result==load(path/'scores.json') and result['setup']==digest(path/'setup.json')
        cfg[key]=digest(path/'verified.json')
        for tag,h in result['files'].items():
            assert digest(path/(tag+'.npz'))==h
    assert setup['f572']['f564']==cfg['f564'] and setup['f572']['f569']==cfg['f569']
    assert setup['f569']['f567']==cfg['f567']
    assert setup['f569']['cpp']==setup['f572']['cpp']==digest(CODE)
    return cfg


def streams(root):
    target=None
    for tag in TRIPLE+TEXTS:
        edited=tag in TRIPLE
        price='exp_00564/001_phase' if edited else 'exp_00567/001_tape'
        carry='exp_00572/001_vspans' if edited else 'exp_00569/001_echo'
        with np.load(root/price/(tag+'.npz')) as f,np.load(root/carry/(tag+'.npz')) as g:
            n=len(f['target'])
            y=f['target'].reshape(n,512)
            if edited:
                end=f['end']
                suffix=y[np.arange(n)[:,None],end[:,None]-128+np.arange(128)]
                if target is None:
                    target=suffix
                np.testing.assert_array_equal(suffix,target)
                small,full=g['Small'],g['Full']
                refs={k:g[k] for k in ('Copy','Both')}
                for k in ('Local','History'):
                    np.testing.assert_array_equal(f[k].reshape(n,512),g[k])
            else:
                end=np.full(n,512)
                small=g['NearEvents'].reshape(n,512,8)
                full=g['LongEvents'].reshape(n,512,8)
                refs={'Carry':g['Near'].reshape(n,512)}
            extras=[] if edited else ['Displaced','Adjacent']
            data={k:f[k].reshape(n,512) for k in ['Local512','Local','History']+extras}
            assert small.shape==full.shape==(n,512,8)
            assert small[:,:,7].max()<=512 and full[:,:,7].max()<=16384
            for a in (full,small):
                assert (a[:,:,2]<=a[:,:,1]).all() and a[:,:,1].max()<=16
            yield tag,data,small,full,end,refs


def forecasts(lib,data,small,full,refs):
    def votes(key,events):
        return np.stack([estimate(lib,y,e)[0] for y,e in zip(data[key],events)])
    out=dict(Base=data['Local512'],Anchor=votes('Local512',small),
             Copy=votes('Local',full),Both=votes('History',full))
    if 'Carry' in refs:
        np.testing.assert_array_equal(estimate(lib,out['Base'],small.reshape(-1,8))[0],
                                      refs['Carry'].ravel())
        out.update(refs)
    else:
        for k,y in refs.items():
            np.testing.assert_array_equal(out[k],y)
    for rule,(p,clock) in RULES.items():
        for suffix,key in [('', 'Both'),('Copy','Copy')]:
            out[rule+suffix],w=mix(out['Anchor'],out[key],p,clock)
            if rule+suffix=='Guard':
                out['Weight']=w
    if 'Carry' in refs:
        for k in ('Displaced','Adjacent'):
            out[k]=mix(out['Anchor'],votes(k,full),.05,512)[0]
    return out
