"""F119. Keep the first temporary copy beaten by practice, then train by outcome."""
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import torch

import protect_return as ref
from protect_return import (N, DURATION, HISTORY, OFFSETS, CLOCK, DEV, te, eb, lr,
                            first_trial, original_forecasts, restore)
from wake_parent import learn, read

KINDS = ('rs', 'Reverse')
CASES = ('Early', 'Late')


def passages(renderings, kind, name):
    """Only the data source sees a spelling type or start time."""
    assert kind in KINDS and name in CASES
    left = HISTORY + OFFSETS[name]
    full = renderings['Plain'][N-HISTORY:2*N].copy()
    changed = renderings[kind][N-HISTORY:2*N]
    full[left:left+DURATION] = changed[left:left+DURATION]
    assert full.shape == (HISTORY+N, 129)
    return full


def eligible(t, off):
    return t is not None and off < t <= off + DURATION


def silent(up, single, order, plain):
    source = up/order/'Plain'
    state = read(source/'state.json')
    assert state['data']['stream'] == te.digest(plain.tobytes())
    assert (state['order'], state['case'], state['seed']) == (order, 'Plain', eb.SEED)
    with np.load(source/'train.npz') as z:
        moving, trials = z['moving'], z['trial']
    assert moving.shape == (N,128) and trials.shape == (N//CLOCK,32,128)
    assert np.isfinite(moving).all() and np.isfinite(trials).all()
    for i in range(0,N,4096):
        before = np.load(single/order/str(N+i+4096)/'Most.npy')
        np.testing.assert_array_equal(moving[i:i+4096], before, strict=True)
    t = first_trial(moving,trials)
    assert t == state['trial'] == state['active']['Trial']
    return dict(order=order, trigger=t, moving=te.digest(moving.tobytes()),
                trial=te.digest(trials.tobytes()), stream=state['data']['stream'])


def branch(folder, model, train, probes):
    """Make one real update per passage and measure the temporary copy until kept.

    The predictions of the snapshot can be batched before the updates because
    it is frozen. Their scores only enter the decision at the end of a block.
    """
    start = model[2][0]
    moving = np.empty((N,128),np.float32)
    trials = []
    stamps = {}
    alarm = None
    began = time.monotonic()

    def keep(n, state=None, fingerprint=None):
        if state is None:
            state = eb.fork.model_state(*model)
            fingerprint = eb.fingerprints(model)
        assert fingerprint['steps'] == [start+n]
        torch.save(state, folder/f'{n:05}.pt')
        stamps[str(n)] = fingerprint

    keep(0)
    for lo in range(0,N,CLOCK):
        if alarm is None:
            copy = eb.snapshot(model)
            previous = eb.fingerprints(model)
            trials.append(lr.inspect(model[0],train[lo+32:lo+CLOCK])[:,:,0])
        end = lo+CLOCK
        for i in range(lo,end):
            moving[i] = lr.update(model,0,train[i])
            if i+1 in probes or (i+1)%4096 == 0:
                keep(i+1)
        if alarm is None:
            if first_trial(moving[lo:end], trials[-1][None]) is not None:
                alarm = end
                if str(lo) not in stamps:
                    keep(lo,copy,previous)
                assert previous == stamps[str(lo)]
                if str(end) not in stamps:
                    keep(end)
            del copy
        if end%4096 == 0:
            print(*folder.parts[-3:],end,'trigger',alarm,
                  round(time.monotonic()-began,1),flush=True)
    trials = np.stack(trials)
    assert first_trial(moving[:len(trials)*CLOCK],trials) == alarm
    return moving, trials, stamps, alarm


def fit(single, output, order, name, kind, rows, tests, shared):
    bank, frozen, table, limit, _, _, _, _, prior = shared
    path = output/order/(name+'.writing')
    path.mkdir(parents=True)
    offset = OFFSETS[name]
    probes = (offset,offset+DURATION,N)
    train = torch.as_tensor(rows[HISTORY:],device='cuda',dtype=torch.long)
    held = torch.as_tensor(tests,device='cuda',dtype=torch.long)
    model = restore(single/order/str(N)/'Most.pt',prior['arms']['Most']['fingerprints'])
    moving, trials, stamps, t = branch(path,model,train,probes)
    snapshot = None if t is None else t-CLOCK

    # Only the secondary readout uses these four frozen readers.
    stream, _ = original_forecasts(bank[0],table,limit,rows)
    test, _ = original_forecasts(bank[0],table,limit,tests)
    assert eb.fingerprints(bank) == frozen
    stream.update(moving=moving,trial=trials)
    for n in sorted({0,snapshot,*probes}-{None}):
        saved = restore(path/f'{n:05}.pt',stamps[str(n)])
        pred = lr.inspect(saved[0],held)[:,:,0]
        if n in probes:
            test[f'moving_{n}'] = pred
        if n in (0,snapshot):
            test[f'saved_{n}'] = pred
            stream[f'saved_{n}'] = lr.inspect(saved[0],train)[:,:,0]
        assert eb.fingerprints(saved) == stamps[str(n)]
    for filename, arrays in (('train',stream),('test',test)):
        assert all(np.isfinite(a).all() for a in arrays.values())
        np.savez(path/(filename+'.npz'),**arrays)
    code = {Path(m.__file__).name:te.digest(Path(m.__file__).read_bytes())
            for m in list(sys.modules.values()) if getattr(m,'__file__',None)
            and Path(m.__file__).resolve().parent==DEV}
    state = dict(order=order,case=name,kind=kind,code=code,source=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=DEV,text=True).strip(),seed=eb.SEED,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
        data=dict(stream=te.digest(rows.tobytes()),tests=te.digest(tests.tobytes())),
        fingerprints=stamps,alarm=t,snapshot=snapshot)
    (path/'state.json').write_text(json.dumps(state,indent=2,allow_nan=False)+'\n')
    path.rename(output/order/name)


def run(single, output, order, name, kind, rows, tests, shared):
    path = output/order/name
    if not (path/'state.json').exists():
        fit(single,output,order,name,kind,rows,tests,shared)
    meta = read(path/'state.json')
    assert (meta['order'],meta['case'],meta['kind']) == (order,name,kind)
    for key,digest in meta['code'].items():
        assert te.digest((DEV/key).read_bytes()) == digest,key
    assert meta['data']==dict(stream=te.digest(rows.tobytes()),tests=te.digest(tests.tobytes()))
    t = meta['alarm']
    if not eligible(t,OFFSETS[name]) or (path/'Winner/state.json').exists():
        return
    with np.load(path/'train.npz') as z:
        history = (meta,t,meta['snapshot'],z['moving'])
    train = torch.as_tensor(rows[HISTORY:],device='cuda',dtype=torch.long)
    held = torch.as_tensor(tests,device='cuda',dtype=torch.long)
    learn(output,output,order,name,'Winner',history,train,held)


def main(fixed, base, single, up, out, order):
    import shift_text
    if not __debug__:
        raise RuntimeError('Use assertions')
    assert order in ('SG','GS')
    te.configure()
    shared = ref.common(fixed,base,single,order)
    data = shift_text.render(base)
    shift_text.check_overlap(data,shared[5][:2560])
    np.testing.assert_array_equal(data['Plain'][N-HISTORY:2*N],shared[4],strict=True)
    np.testing.assert_array_equal(data['Plain'][2*N:],shared[5][2560:3072],strict=True)
    out.mkdir(parents=True,exist_ok=True)
    control = silent(up,single,order,shared[4])
    (out/(order+'.json')).write_text(json.dumps(control,indent=2)+'\n')
    for name in CASES:
        for kind in KINDS:
            ids = shift_text.held_indices()
            tests = np.vstack((shared[5][:2560], data['Plain'][2*N:][ids],
                               data[kind][2*N:][ids]))
            assert tests.shape == (3572,129)
            run(single,out/kind,order,name,kind,passages(data,kind,name),tests,shared)


if __name__ == '__main__':
    main(*(Path(p) for p in sys.argv[1:6]),sys.argv[6])
