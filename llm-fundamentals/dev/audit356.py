"""F356. Check all marked words, nested read outcomes and group assignments on CPU."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit350 import check


def main(out,root):
    c=load(out/'setup.json')
    s=load(out/'verified.json')
    assert s==load(out/'scores.json') and digest(out/'setup.json')==s['setup']
    assert all(digest(Path(__file__).with_name(k+'.py'))==v for k,v in c['code'].items())
    old=root/'exp_00353/001_placement'
    assert digest(old/'verified.json')==c['f353']
    src=np.load(old/'inputs.npz')
    bg=np.fromfile(root/'exp_00257/001_corpus/validation.bin','<u2',count=768*64).reshape(768,64)
    col=np.random.default_rng(3561).permutation(np.arange(768)%4)
    target=np.tile(bg,(64,1))
    for j in range(4):
        ix=np.tile(col==j,64)
        target[ix,16*j:16*(j+1)]=src['ids'][1536:][ix]
    pos=np.tile(col*16+src['pos'][:768],64)
    a=np.load(out/'inputs.npz')
    np.testing.assert_array_equal(target,a['ids'])
    np.testing.assert_array_equal(pos,a['pos'])
    rng=np.random.default_rng(3501)
    order=rng.permutation(64)
    labels=np.concatenate([rng.permuted(np.tile(np.arange(32)//4,(5000,1)),axis=1)
                            for _ in range(2)],axis=1)
    for name,sha in s['raw'].items():
        path=out/(name+'.npz')
        assert digest(path)==sha
        if name=='inputs':continue
        arm,variant=name.split('-',1)
        with np.load(path) as data:
            if '-' in variant:
                np.testing.assert_array_equal(order,data['order'])
                check(data,s['views'][arm][variant],labels)
                continue
            length=int(variant)
            local=pos%length
            rows=np.arange(len(pos))
            target_ids=target[rows[:,None],(pos-local)[:,None]+np.arange(length)]
            correct=data['read']==target_ids
            intact=correct[rows[:,None],(local//16*16)[:,None]+np.arange(16)].all(1)
            word=correct[rows,local]
            assert dict(token=correct.mean(),whole=correct.all(1).mean(),piece=intact.mean(),
                   noun=word.mean(),by_slot=[word[local//16==i].mean() for i in range(length//16)]
                   )==s['views'][arm]['read'+variant]
    assert len(s['tests'])==8
    for k,result in s['tests'].items():
        v=s['views']['Paired'][k]
        reads=s['views']['Paired']['read'+k[:2]]
        gain=min(v['purity']-s['views'][i][k]['purity'] for i in ('Unpaired','Copy'))
        point=v['purity']>=.35 and gain>=.1-1e-12 and v['hit']>=.375 and min(v['by_bank'])>=.25
        point=point and sum(h>.125 for h in v['by_group'])>=6 and min(reads['noun'],reads['piece'])>=.95
        assert result['decision']==('negative' if not point else
                                   'success' if v['purity']>v['q99'] else 'inconclusive')
    assert s['decision']==s['tests']['64-Reopen']['decision']
    print('Checked reads, positions, grouping and controls.',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
