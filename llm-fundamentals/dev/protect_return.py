"""F113. A single uninterrupted learner and alternative times to save its weights."""
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import torch

import learning_routes as lr
from learning_routes import eb, te, fr
from learning_text import check, FIXED
from learning_score import allowed
from tree_text import SWAP, windows
from one_learner import DATA, load

N, HISTORY, DURATION, CLOCK = 32768, 288, 16384, 64
OFFSETS = {'Plain': 276, 'Early': 276, 'Late': 308}
DEV = Path(__file__).resolve().parent


def inputs(base):
    with np.load(base/'data.npz') as z:
        assert {k:te.digest(z[k].tobytes()) for k in z.files} == DATA
        x, y = z['train'], z['test']
    swap = np.array(list(SWAP), np.uint8)
    tests = np.vstack((y,swap[y[-512:]]))
    assert tests.shape == (3584,129) and x.shape == (2*N,129)
    banned = {w for row in tests[-512:] for w in windows(row.tobytes(),48)}
    assert all(banned.isdisjoint(windows(row.tobytes(),48)) for row in x)
    banned.update(w for row in y for w in windows(row.tobytes(),48))
    altered = swap[x[N+min(OFFSETS.values()):N+max(OFFSETS.values())+DURATION]]
    assert all(banned.isdisjoint(windows(row.tobytes(),48)) for row in altered)
    return x[N-HISTORY:], tests, swap


def exchanged(rows, swap, case):
    result = rows.copy()
    if case != 'Plain':
        start = HISTORY + OFFSETS[case]
        result[start:start+DURATION] = swap[result[start:start+DURATION]]
    return result


def alarm_time(winners):
    """The alarm at update i uses only past winners and the current prefix."""
    assert len(winners)>HISTORY and np.isin(winners,np.arange(4)).all()
    sums = np.vstack((np.zeros((1,4),int),
                      (winners[:,None]==np.arange(4)).cumsum(0)))
    ends = np.arange(HISTORY+1,len(winners)+1)
    new = sums[ends] - sums[ends-32]
    past = sums[ends-32] - sums[ends-HISTORY]
    hits = np.flatnonzero(((new>=24) & (past<64)).any(axis=1))
    return int(hits[0])+1 if len(hits) else None


def clocks(alarm, trial):
    kept = dict(Store=0, Now=alarm, Recent=None if alarm is None else alarm//CLOCK*CLOCK,
                Trial=None if trial is None else trial-CLOCK)
    kept['None'] = None
    return kept, dict(kept, Recent=alarm, Trial=trial)


def first_trial(moving, trials):
    learner = moving.reshape(-1,CLOCK,128)[:,32:,32:]
    delta = (trials[:,:,32:].astype(np.float64)-learner).mean(axis=(1,2))/np.log(2)
    hit = np.flatnonzero(delta>.03)
    return CLOCK*(int(hit[0])+1) if len(hit) else None


def original_forecasts(nets, table, cutoff, rows):
    mask = allowed(fr.table_cost(table,rows[:,:33]),cutoff,'Table')
    losses = lr.inspect(nets, torch.as_tensor(rows,device='cuda',dtype=torch.long))
    prefix = losses[:,:32].sum(1,dtype=np.float64)
    who = np.where(mask,prefix,np.inf).argmin(1)
    return dict(mask=mask,originals=losses),who


def restore(path, expected):
    learner = eb.returns.restore(load(path),eb.SEED)
    assert eb.fingerprints(learner)==expected
    return learner


def common(fixed,base,single,order):
    check(fixed,FIXED,[order+'.npz'])
    with np.load(fixed/(order+'.npz')) as z:
        table,limit = (z['bi'],z['tri']),z['cutoffs'][0,0]
    start = base/order/'00000'
    originals = json.loads((start/'state.json').read_text())
    original = restore(start/'Table.pt',originals['arms']['Table']['fingerprints'])
    init = single/order/str(N)
    prior = json.loads((init/'state.json').read_text())
    for history in (originals, prior):
        env = history['provenance']
        assert env['data']==DATA and env['order']==order and env['seed']==eb.SEED
        assert (env['gpu'],env['torch'],env['cuda']) == (
            torch.cuda.get_device_name(),str(torch.__version__),torch.version.cuda)
        for key,digest in env['code'].items():
            assert te.digest((DEV/key).read_bytes())==digest,key
    assert prior['end']==N and float(limit)==originals['provenance']['cutoff']
    rows,tests,swap = inputs(base)
    before = eb.fingerprints(original)
    test,_ = original_forecasts(original[0],table,limit,tests)
    np.testing.assert_array_equal(test['originals'][:3072],np.load(start/'Table-test.npy'))
    return original, before, table, limit, rows, tests, swap, test, prior


def case_run(single,out,order,name,shared):
    """Fit one trajectory. The saved checkpoints never compete for updates."""
    folder = out/order/(name+'.writing')
    folder.mkdir(parents=True)
    bank, frozen, table, limit, x, tests, swap, old_test, prior = shared
    test = dict(old_test)
    rows = exchanged(x,swap,name)
    stream, winners = original_forecasts(bank[0],table,limit,rows)
    assert eb.fingerprints(bank)==frozen
    alarm = alarm_time(winners)
    offset = OFFSETS[name]
    probes = (offset,offset+DURATION,N)
    learner = restore(single/order/str(N)/'Most.pt',prior['arms']['Most']['fingerprints'])
    start = learner[2][0]
    moving = np.empty((N,128),np.float32)
    trials = np.empty((N//CLOCK,32,128),np.float32)
    stamps = {}
    checkpoints = {0,*range(4096,N+1,4096),*probes}
    if alarm is not None:
        checkpoints.update([alarm,alarm//CLOCK*CLOCK])
    train = torch.as_tensor(rows[HISTORY:],device='cuda',dtype=torch.long)
    held = torch.as_tensor(tests,device='cuda',dtype=torch.long)

    def save(n):
        torch.save(eb.fork.model_state(*learner),folder/f'{n:05}.pt')
        stamps[str(n)] = eb.fingerprints(learner)
        assert stamps[str(n)]['steps']==[start+n]

    print(order,name,'start',flush=True)
    began = time.monotonic()
    trial = None
    save(0)
    for lo in range(0,N,CLOCK):
        # Compute a frozen control batch for each trial. A keep decision is
        # applied only after its block, and no update reads the control.
        trials[lo//CLOCK] = lr.inspect(learner[0],train[lo+32:lo+CLOCK])[:,:,0]
        if trial is None:
            temporary = eb.snapshot(learner)
            initial = eb.fingerprints(learner)
        for i in range(lo,lo+CLOCK):
            moving[i] = lr.update(learner,0,train[i])
            if i+1 in checkpoints:
                save(i+1)
        end = lo+CLOCK
        if trial is None and first_trial(moving[lo:end],trials[lo//CLOCK:lo//CLOCK+1]):
            trial = end
            if str(lo) not in stamps:
                torch.save(temporary,folder/f'{lo:05}.pt')
                stamps[str(lo)] = initial
        if end%4096==0:
            if name=='Plain':
                ref = single/order/str(N+end)
                np.testing.assert_array_equal(moving[end-4096:end],np.load(ref/'Most.npy'))
                prior_end = json.loads((ref/'state.json').read_text())
                assert stamps[str(end)]==prior_end['arms']['Most']['fingerprints']
            print(order,name,end,'seconds',round(time.monotonic()-began,1),flush=True)
    assert first_trial(moving,trials)==trial
    keep, active = clocks(alarm,trial)
    stream.update(moving=moving,trial=trials)
    for n in sorted(set(probes).union(i for i in keep.values() if i is not None)):
        model = restore(folder/f'{n:05}.pt',stamps[str(n)])
        pred = lr.inspect(model[0],held)[:,:,0]
        if n in probes:
            test[f'moving_{n}'] = pred
        if n in keep.values():
            test[f'saved_{n}'] = pred
            stream[f'saved_{n}'] = lr.inspect(model[0],train)[:,:,0]
        assert eb.fingerprints(model)==stamps[str(n)]
    if name=='Plain':
        np.testing.assert_array_equal(test[f'moving_{N}'][:3072],
                                      np.load(single/order/str(2*N)/'Most-test.npy'))
    for filename, arrays in (('train',stream),('test',test)):
        assert all(np.isfinite(a).all() for a in arrays.values())
        np.savez(folder/(filename+'.npz'),**arrays)
    code = {Path(m.__file__).name:te.digest(Path(m.__file__).read_bytes())
            for m in list(sys.modules.values()) if getattr(m,'__file__',None)
            and Path(m.__file__).resolve().parent==DEV}
    info = dict(order=order,case=name,source=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=DEV,text=True).strip(),code=code,
        seed=eb.SEED,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        cuda=torch.version.cuda,data=dict(stream=te.digest(rows.tobytes()),tests=te.digest(tests.tobytes())),
        fingerprints=stamps,alarm=alarm,trial=trial,kept=keep,active=active)
    (folder/'state.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    folder.rename(out/order/name)
    print(order,name,'saved',keep,'activated',active,flush=True)


def main(fixed,base,single,out,order):
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert order in ('SG','GS')
    te.configure()
    shared = common(fixed,base,single,order)
    for name in OFFSETS:
        if not (out/order/name/'state.json').exists():
            case_run(single,out,order,name,shared)


if __name__=='__main__':
    main(*(Path(p) for p in sys.argv[1:5]),sys.argv[5])
