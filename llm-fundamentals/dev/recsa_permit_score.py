"""F465. Replay frozen logits through calibrated and displaced permissions."""
import numpy as np
import torch
import recsa_permission as gate
import recsa_budget as risk


def emit(old,ref,raw):
    yield 'ordinary',old['raw'].transpose(1,0,2,3).reshape(2,-1,10000),old['w'].ravel(),old['target'].ravel()
    for key in ('Lead4096','Lead16384','Gap4096','Gap16384'):
        yield key,raw[key+'_raw'],ref[key+'_Relative_weight'].repeat(2),ref['tgt'].ravel()


def views(bits,weights,flag,start,size):
    entry = slice(start,start+size)
    a,b = torch.as_tensor(bits[:,entry],device='cuda').view(torch.bfloat16).double().softmax(-1)
    w = torch.as_tensor(weights[entry],device='cuda')
    x,other = gate.explain(a,b,w,flag)
    return x,a,other,w


def read(bits,w,y,flag,paired,models,center,spread):
    x = torch.cat([views(bits,w,flag,i,128)[0].cpu() for i in range(0,len(w),128)])
    z = (x-center)/spread
    p = {k:model(z)[:,0].sigmoid() for k,model in models.items()}
    p.update({key+'Shift':v.roll(len(v)//2) for key,v in p.copy().items()})
    permissions = {**p,'Low':torch.zeros_like(z[:,0]),'Full':torch.ones_like(z[:,0])}
    values = []
    for i in range(0,len(y),128):
        a,r,c,weight = views(bits,w,flag,i,128)
        assert torch.equal(a.cpu(),x[i:i+128])
        ids = torch.tensor(y[i:i+128].astype('i8'),device='cuda')
        alt = ids.reshape(-1,2).flip(1).flatten() if paired else ids
        scores = []
        for k,u in permissions.items():
            mix = gate.variants(weight,u[i:i+128].cuda())[:,None]
            prob = torch.where(flag,(1-mix)*r+mix*c,r)
            assert (abs(prob.sum(1)-1)<1.e-10).all()
            correct = prob.gather(1,ids[:,None])[:,0]
            other = prob.gather(1,alt[:,None])[:,0]
            scores.append(torch.stack([-correct.log2(),risk.order(prob,ids),correct>other],1))
        values.append(torch.stack(scores).cpu().numpy())
    yhat = np.concatenate(values,1)
    return dict(features=x.numpy(),**{k:v for k,v in zip(permissions,yhat,strict=True)},
                **{'permit'+k:v.numpy() for k,v in p.items()})


def score(inputs,models,center,spread,flag,raw):
    record = {}
    for label,bits,w,y in inputs:
        normal = label=='ordinary'
        data = read(bits,w,y,flag,not normal,models,center,spread)
        for k,anchor in [('Low','B4'),('Full','Typed')]:
            v = raw[label][risk.ARMS.index(anchor)].reshape(-1,3)
            np.testing.assert_allclose(v[:,0],data[k][:,0],atol=1e-10)
            np.testing.assert_array_equal(v[:,1:],data[k][:,1:])
        record.update({label+'_'+k:v for k,v in data.items()})
        print('Scored',label,flush=True)
    return record


def measure(record,raw,names):
    stats = {}
    for name in gate.WEIGHTS:
        results = {}
        for key in [name,name+'Shift']:
            panel = {}
            for task in ('Lead4096','Lead16384','Gap4096','Gap16384'):
                rows = raw[task]
                table = risk.question(np.concatenate((rows[:1],record[task+'_'+key][None],rows[2:])))
                ref = rows[int(task.startswith('Gap'))]
                retained = int(ref[:,2].reshape(384,2).all(1).sum())
                panel[task] = dict(table['Copy'],reference=retained,
                                    permission=float(record[task+'_permit'+key].mean()))
            row = raw['ordinary']
            guess = record['ordinary_'+key].reshape(120,128,3)
            counts = risk.running(np.concatenate((row[:1],guess[None],row[2:])),names)['Copy']
            hurt = int((guess[:,:,0]-row[0,:,:,0]>2).sum())
            results[key] = dict(panel=panel,normal=counts,harmed=hurt,
                         permission=float(record['ordinary_permit'+key].mean()))
        advantage = record['ordinary_'+name+'Shift'][:,0]-record['ordinary_'+name][:,0]
        delta = advantage.reshape(120,128)
        draws = np.random.default_rng(4591).integers(120,size=(5000,120))
        avg = (delta*names).sum(1)[draws].sum(1)/names.sum(1)[draws].sum(1)
        diff = [float(delta[names].mean()),*np.quantile(avg,[.025,.975]).tolist()]
        verdict = gate.decide(results[name]['panel'],results[name]['normal'],diff)
        stats[name] = dict(results,advantage=diff,gates=verdict)
    return dict(stats,decision=stats['Ten']['gates']['primary'])
