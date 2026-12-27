"""Export a synchronized playback of measured choices, with no simulated learning."""
import argparse
import json
from pathlib import Path

import numpy as np

from third_branch import te, pair, swapped

END=512


def slices(train,seed,metadata):
    starts=te.starts(len(train),pair.ROWS//te.BATCH,seed+2).flatten().numpy()
    assert te.digest(starts.tobytes())==metadata['order']
    assert len(set(starts.tolist()))==pair.ROWS
    return [train[i:i+te.T+1].decode('ascii') for i in starts[:END]]


def pack(path,arm,source):
    split=arm.get('split')
    cut=split['at'] if split else END
    probe=arm['at'][str(END)]
    old=arm['initial']
    assert old['old-G']['live']!=old['old-G']['saved']
    story=int(old['old-G']['live']>old['old-G']['saved'])
    assert story==int(old['old-S']['live']<old['old-S']['saved'])
    with np.load(path) as z:
        data={k:z[k][:END] for k in ('choice','live','saved','routed')}
        assert all(v.shape==(END,) and np.isfinite(v).all() for v in data.values())
        choice=data['choice']
        pair_loss=np.stack([data['live'],data['saved']],1)
        np.testing.assert_array_equal(choice[:cut],pair_loss[:cut].argmin(1))
        if split:
            third=z['clone'][:END-cut]
            prior=z['clone_prior'][:END-cut]
            assert third[0]==pair_loss[cut,split['parent']]
            assert np.isfinite(third).all() and np.all((prior>=0)&(prior<=1))
            ranking=np.column_stack([third,pair_loss[cut:]])
            np.testing.assert_array_equal(choice[cut:],np.array([2,0,1])[ranking.argmin(1)])
            np.testing.assert_array_equal(np.bincount(choice,minlength=3),probe['counts'])
            data.update(clone=third,share=prior)
        else:
            assert arm['end']==END
            np.testing.assert_array_equal(np.bincount(choice,minlength=2),arm['updates'])
        result=probe['result']
        before={k:v['routed'] for k,v in old.items()}
        after={k:v['routed'] for k,v in probe['probes'].items()}
        assert before['H']-after['H']==result['gain']
        assert max(after[k]-before[k] for k in old if k!='H')==result['peak']
        return dict(source=source,story=story,cut=cut,parent=split['parent'] if split else None,
                    before=before,after=after,**{k:d.tolist() for k,d in data.items()})


def audit_backup(baseline,arm,record,control):
    parent=record['parent']
    cut=record['cut']
    choices=record['choice']
    assert parent not in choices[cut:]
    assert [parent if k==2 else k for k in choices]==control['choice']
    first=choices.index(2)
    field=('live','saved')[parent]
    assert record['clone'][first-cut]==record[field][first]
    end=arm['at'][str(END)]
    ref=baseline['at'][str(END)]
    indexes=(2,1) if parent==0 else (0,2)
    for a,b in [('hashes','hashes'),('clocks','steps')]:
        assert [end[a][k] for k in indexes]==ref[b]
        assert end[a][parent]==arm['split'][a][parent]
    return dict(parent=parent,first_tie=first+1,parent_updates=0,matched_updates=END,
                matched_hashes=ref['hashes'],matched_clocks=ref['steps'])


def export(a):
    files={k:(getattr(a,k)/'summary.json').read_bytes() for k in ('prior','last','pilot','out')}
    prior,last,pilot,repeat=[json.loads(files[k]) for k in ('prior','last','pilot','out')]
    assert last['source']==pilot['source']
    assert te.digest(files['prior'])==pilot['source']['altered']==repeat['source']['prior']
    assert te.digest(files['pilot'])==repeat['source']['pilot']
    assert te.digest(files['last'])==json.loads((a.pilot/'audit.json').read_text())['prior']
    train,_,_=pair.ex.mt.corpora()
    assert te.digest(train['H'].translate(swapped.TABLE))==prior['changed']['train']['digest']
    assert prior['changed']==repeat['changed']
    output={}
    checks={}
    for label,record in [('first',prior),('repeat',repeat)]:
        seed=record['seed']
        text=slices(train['H'],seed,record['data'])
        output[label]=dict(text=text,seed=seed)
        for key in ('SG','GS'):
            baseline=record['arms'][key]['winner'] if label=='first' else record['controls']['altered'][key]
            folder=a.prior if label=='first' else a.out/'altered'
            group={'pair':pack(folder/(key+'-winner.npz'),baseline,74 if label=='first' else 85)}
            if label=='first':
                group['last']=pack(a.last/(key+'.npz'),last['arms'][key],81)
                group['window']=pack(a.pilot/(key+'.npz'),pilot['arms'][key],82)
            else:
                group['window']=pack(a.out/(key+'.npz'),repeat['arms'][key],85)
            cut=group['window']['cut']
            for item in group.values():
                assert item['story']==group['pair']['story'] and item['before']==group['pair']['before']
                for col in ('choice','live','saved','routed'):
                    assert item[col][:cut]==group['pair'][col][:cut]
            for name,recording in group.items():
                if name!='pair':
                    trial={81:last,82:pilot,85:repeat}[recording['source']]
                    checks[str(recording['source'])+key]=audit_backup(
                        baseline,trial['arms'][key],recording,group['pair'])
            output[label][key]=group
    assert len(checks)==6
    (a.out/'backup.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')
    page=Path(__file__).with_name('branch_playback.html.in').read_text()
    payload=json.dumps(output,allow_nan=False,separators=(',',':'))
    assert '<' not in payload and page.count('__TRACES__')==1
    (a.out/'branch-playback-v1.html').write_text(page.replace('__TRACES__',payload))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('prior','last','pilot','out'):
        cli.add_argument('--'+key,required=True,type=Path)
    export(cli.parse_args())
