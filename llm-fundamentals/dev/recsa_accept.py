"""F448. Score prior words to choose how much to rely on a retrieved passage."""
import sys
from pathlib import Path
import numpy as np
import torch
import recsa_trust as gate
import recsa_reread as earlier
from recsa_reread import prior,dist,ev,contrast
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00436-recsa-accept.json'
MODULES = earlier.MODULES+['recsa_trust','recsa_accept','test_recsa_accept','audit448']
READS = ('Recent','Copy','Wrong')


@torch.no_grad()
def cost(model,pools,history,answers,verify):
    ids = torch.as_tensor(history.astype('i8').reshape(-1,1024),device='cuda')
    model.rot = dist.prompt.bench.rotations(1024,'cuda')
    target = torch.as_tensor(answers.repeat(2,axis=0),device='cuda')
    costs,forecasts = [],[]
    for i in range(0,len(ids),4):
        rows = ids[i:i+4]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = dist.prompt.kernel.hidden(model,rows,pools)
            z = model.read(h[:,-1])
            pred = model.read(h[:,-33:-1])
        lp = pred.double().log_softmax(-1)/np.log(2)
        observed = rows[:,-32:]
        actual = -lp.gather(-1,observed[...,None]).squeeze(-1)
        costs.append(actual)
        forecasts.append((z.double().log_softmax(-1)/np.log(2)).gather(1,target[i:i+4]))
        if verify and i==0:
            changed = rows.clone()
            changed[:,-17:] = (changed[:,-17:]+15)%10000
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h2 = dist.prompt.kernel.hidden(model,changed,pools)
                pred2 = model.read(h2[:,-33:-1])
            assert torch.equal(pred2[:,:16],pred[:,:16])
            for j in range(32):
                truth = -lp[0,j,rows[0,992+j]]
                assert torch.equal(truth,actual[0,j])
    y = torch.cat(costs).view(-1,2,32).cpu().numpy()
    z = torch.cat(forecasts).view(-1,2,2).cpu().numpy()
    assert np.isfinite(y).all() and np.isfinite(z).all()
    return y,z


def describe(name,costs,scores):
    outputs,saved = gate.merge(costs,scores)
    wins = {k:ev.wins(dict(scores=v)) for k,v in outputs.items()}
    ref = wins['Copy' if name.startswith('Lead') else 'WrongEqual']
    effects = {a:contrast(wins[a],ref) for a in ('Soft','Equal','Choose')}
    summary = dict(delta=effects,wins={k:int(v.sum()) for k,v in wins.items()},
                 n_copy=int((saved>0).sum()),weight=float(np.exp2(-np.logaddexp2(0.,-saved)).mean()),
                 gain=float(saved.mean()))
    return summary,wins,outputs


def main(mode,out,*args):
    setup,_,models = dist.sources(SPEC,MODULES,*args[:-4])
    model,pools = models['Learned']
    f431,f438,f441,f445 = args[-4:]
    for name,folder in [('f431',f431),('f441',f441),('f445',f445)]:
        record = load(folder/'verified.json')
        prev = load(folder/'setup.json')
        assert record==load(folder/'scores.json') and record['setup']==digest(folder/'setup.json')
        assert all(setup['code'][k]==v for k,v in prev['code'].items())
        setup[name] = digest(folder/'verified.json')
    assert record['raw']==digest(f445/'outputs.npz')
    assert prev['f431']==setup['f431'] and prev['f441']==setup['f441']
    assert load(f431/'verified.json')['raw']==digest(f431/'predictions.npz')
    answers = np.load(f431/'predictions.npz')['tgt']
    original = dict(np.load(f445/'outputs.npz'))
    pilot = mode=='preflight'
    out.mkdir(exist_ok=True,parents=True)
    if not pilot:
        prev = load(out/'setup.json')
        assert all(prev[k]==v for k,v in setup.items()) and all(o['value']==0 for o in prev['observations'])
    all_wins,records,raw = {},{},{}
    for name in prior.CASES:
        p = name+'_'
        costs,scores = {},{}
        for k in READS:
            prefix = p+k+'_'
            rows = original[prefix+'inputs']
            np.testing.assert_array_equal(rows[:,:,-32:],original[p+'Recent_inputs'][:,:,-32:])
            costs[k],scores[k] = cost(model,pools,rows,answers,pilot)
            np.testing.assert_array_equal(scores[k],original[prefix+'scores'])
            raw[prefix+'costs'] = costs[k]
        if not pilot:
            records[name],all_wins[name],outputs = describe(name,costs,scores)
            raw.update({p+k+'_scores':v for k,v in outputs.items()})
            print(name,records[name],flush=True)
    if pilot:
        gate.examples()
        setup['observations'] = observations(SPEC,dict(archives=(0,3),suffix=(0,512),parity=(0,3),
                                           aligned=(0,32),decisions=(0,3),limits=(0,3)))
        write(out/'setup.json',setup)
        print('All F445 scores reproduced. Suffix, alignment and gate checks passed.')
        return
    for size in ['4096','16384']:
        full = {k:all_wins['Lead'+size][k]+all_wins['Gap'+size][k] for k in gate.ARMS}
        records['combined'+size] = {a:contrast(full['Soft'],full[a]) for a in ['Shift','Equal']}
    path = out/'outputs.npz'
    if mode=='verify':
        stored = dict(np.load(path))
        assert raw.keys()==stored.keys()
        for k in raw:
            np.testing.assert_array_equal(raw[k],stored[k])
    else:
        assert mode=='run'
        np.savez(path,**raw)
    decision = gate.judge(records)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),dict(
        records,setup=digest(out/'setup.json'),raw=digest(path),decision=decision))
    print(decision)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
