"""F384. Can two readers of the same packet select their own regime?"""
from pathlib import Path
import sys
import numpy as np
import torch
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store
import subword_arrange as former
import subword_ordering as prior
import subword_sibling as base
import distance_probe as gap
import switchboard_policy as policy

SPEC=HERE.parent/'tasks/00372-subword-switchboard.json'
MODULES=former.MODULES+['subword_switchboard','switchboard_policy','test_subword_switchboard','audit384']


def inputs(root):
    _,p,norm,old=prior.inputs(root)
    cfg=bind(p[257],SPEC,MODULES)
    for n,name in ((379,'arrange'),(376,'width')):
        q=p[n]=root/f'exp_{n:05d}'/('001_'+name)
        s=load(q/'verified.json')
        assert s==load(q/'scores.json') and digest(q/'setup.json')==s['setup']
        c=load(q/'setup.json')
        assert c['f257']==cfg['f257'] and c['observations']
        cfg[f'f{n}']=digest(q/'verified.json')
        if n==379:
            assert s['decision']=='success'
            for k,v in c['code'].items():assert v==cfg['code'][k]
            for k in policy.BOTH:assert digest(q/(k+'.npz'))==s['raw'][k]
            path=q/'Link.pt'
            assert digest(path)==s['training']['Link']['checkpoint']
        else:
            assert digest(q/'source.json')==c['source']
            assert digest(q/'panel.npz')==load(q/'source.json')['panel']
    with np.load(p[348]/'panel.npz') as z:pilot=z['windows'][z['arrival'].ravel()[:512]]
    with np.load(p[376]/'panel.npz') as z:report=z['active'][256:,:224]
    assert report.shape==(3840,224) and pilot.shape==(512,224)
    assert len({a.tobytes() for a in np.vstack((pilot,report))})==4352
    vocab=[bytes.fromhex(k) for k in load(p[257]/'pieces.json')]
    def prep(w):return dict(policy.order.panels(w,vocab))
    dev={k:d for k,d in prep(pilot).items() if k in policy.BOTH}
    parts=prep(report)
    for g in (8,32):parts['Gap'+str(g)]=gap.other(report,g)
    cfg.update(pilot=fingerprint(pilot),test=fingerprint(report))
    head=policy.task.make('cuda')
    head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return cfg,p,norm,head.eval(),dev,parts,old


@torch.no_grad()
def predict(student,head,norm,data):
    a,wire=prior.packet(student,data['ids'])
    f=prior.scoring(a,norm,'Split','x')['Full']
    h=head.ff(a['x'].reshape(-1,4,512).float()).cpu().numpy()
    return dict(**data,raw=f,project=h,local=policy.path(f),
                link=policy.task.scores(h,'Link')['Link'])


def qualify(p,student,head,norm,old):
    policy.controls()
    for name in policy.BOTH:
        row=predict(student,head,norm,old[name])
        with np.load(p[379]/(name+'.npz')) as z:
            for k in ('ids','perm'):np.testing.assert_array_equal(z[k],row[k])
            np.testing.assert_array_equal(z['edges'],row['raw'])
            np.testing.assert_array_equal(z['outLink'],row['project'])
            np.testing.assert_array_equal(z['sLink'],row['link'])
            for key,arm in [('link','Link'),('local','Split')]:
                scores=policy.task.mark(row[key],row['perm'])[0]
                old_rate=load(p[379]/'verified.json')['views'][name][arm]
                for k,x in scores.items():assert abs(x-old_rate[k])<1.e-12
        print(name,'F379 forecasts reproduced',flush=True)


def readback(student,blocks):
    result={}
    for name in policy.BOTH:
        text=blocks[name]['ids'].reshape(-1,16)
        carrier=base.reader.send(student.tree,text,16)[0]
        got=base.reader.receive(student.tree,carrier,16,1)[1]
        rate=float((got==text).all(1).mean())
        assert rate>=.99
        result[name]=dict(count=len(text),exact=rate,read=fingerprint(got))
    return result


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,valid,head,dev,test,old=inputs(root)
    student=prior.reopen(p,'Split')
    initial=(base.state(student),base.state(head))
    norm=prior.packet(student,valid)[0]
    pilot={k:predict(student,head,norm,x) for k,x in dev.items()}
    settings=policy.fit(pilot)
    cfg.update(calibration=settings,dev=readback(student,dev),report=readback(student,test))
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(p,student,head,norm,old)
        assert initial==(base.state(student),base.state(head))
        cfg['observations']=observations(SPEC,{k:(0,n) for k,n in dict(
            calibration=512,report=3840,readers=2,placements=2,rules=5,decisions=3).items()})
        print('Pilot classification and Split weight',settings['accuracy'],settings['weight'])
        return write(setup,cfg)
    previous=load(setup)
    assert previous.pop('observations') and cfg==previous
    verify=mode=='verify'
    rows={k:predict(student,head,norm,x) for k,x in test.items()}
    assert initial==(base.state(student),base.state(head))
    raw={k:store(out,k,d,verify)[0] for k,d in rows.items()}
    for k,d in pilot.items():raw['pilot'+k]=store(out,'pilot'+k,d,verify)[0]
    t=policy.assess(rows,settings)
    result=dict(setup=digest(setup),calibration=settings,raw=raw,**t)
    if verify:assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(t['decision'],t['accuracy'],t['averages'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
