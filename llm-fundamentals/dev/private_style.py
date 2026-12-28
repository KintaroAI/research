"""F124. Give each writing specialist a private subset with inherited Adam state."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

import teach_residual as job
from teach_residual import ORDERS, STEPS, MIXED, CHECKS, read, save
from notice_style import NATURAL

W = 562176
ARMS = ('Vectors','Interface','First','Middle','Last','Attention','Feedforward')
PINS = {'SG':'cc0073339f417823669b003f3b01ac75e0e54b09d6f22bd549a4b93f0c8c5891',
        'GS':'ca0eea01e1fc08c5eef1cf004eb750f6a7d53c23fa05cf1c62680337717f381b'}
SUMMARY = 'd6ce624217adfdecd1c86be4c99333d96e7bf07334504f8842385d9329666add'


def private(arm, key, tensor):
    if arm == 'Vectors':
        return tensor.ndim == 1
    if arm == 'Interface':
        return key.split('.')[0] in ('pos','embed','norm')
    if arm == 'Attention':
        return key.endswith(('.qkv.weight','.out.weight'))
    if arm == 'Feedforward':
        return '.ff.' in key
    return key.startswith({'First':'first.','Middle':'mid.','Last':'last.'}[arm])


def restrict(learner, arm):
    """Remove frozen parameters from AdamW and back both readers by the same storage."""
    nets, opts, _ = learner
    keys = []
    for j,(net,opt) in enumerate(zip(nets,opts,strict=True)):
        keep = []
        for name,p in net.named_parameters():
            if private(arm,name,p):
                keep.append(p)
                if j==0:
                    keys.append(name)
            else:
                del opt.state[p]
                p.requires_grad_(False)
                if j:
                    ref = nets[0].get_parameter(name)
                    assert torch.equal(p,ref)
                    with torch.no_grad():
                        p.set_(ref)
        opt.param_groups[0]['params'] = keep
    return keys


def inventory(learner, keys):
    nets, opts, clocks = learner
    addresses, arrays = {}, {}
    storage = set()
    for j,(net,opt) in enumerate(zip(nets,opts,strict=True)):
        assert len(opt.state) == len(keys)
        for k,p in net.named_parameters():
            assert (k in keys) == p.requires_grad == (p in opt.state)
            pointer = p.untyped_storage().data_ptr()
            assert (pointer in addresses) == (j==1 and k not in keys)
            if pointer in addresses:
                assert addresses[pointer] == k
            addresses[pointer] = k
            arrays[pointer] = p.numel()
            if p in opt.state:
                st = opt.state[p]
                assert st['step'].item()==clocks[j]
                for v in ('exp_avg','exp_avg_sq'):
                    a = st[v]
                    ptr = a.untyped_storage().data_ptr()
                    assert ptr not in storage and p.shape==a.shape and a.dtype==p.dtype==torch.float32
                    storage.add(ptr)
    assert not storage.intersection(addresses)
    n = sum(nets[0].get_parameter(k).numel() for k in keys)
    assert 0<n<W and W+n == sum(arrays.values()) and len(storage)==4*len(keys)
    return dict(private=n, weights=W+n, moments=4*n, bytes=4*(W+5*n))


def stamp(learner, keys):
    inventory(learner, keys)
    result = dict(steps=list(learner[2]), models=[], optimizers=[], fixed=None)
    for net,opt in zip(*learner[:2],strict=True):
        active,fixed,mom = sha256(),sha256(),sha256()
        for key,p in net.named_parameters():
            h = active if key in keys else fixed
            h.update(key.encode())
            h.update(p.detach().numpy().tobytes())
            if key in keys:
                for part in ('step','exp_avg','exp_avg_sq'):
                    mom.update(opt.state[p][part].numpy().tobytes())
        result['models'].append(active.hexdigest())
        result['optimizers'].append(mom.hexdigest())
        assert result['fixed'] in (None,fixed.hexdigest())
        result['fixed'] = fixed.hexdigest()
    return result


def original(mix, order):
    folder = mix/order/'Winner'
    assert job.te.digest((mix/'summary.json').read_bytes()) == SUMMARY
    assert job.te.digest((folder/'choices.npy').read_bytes()) == PINS[order]
    states = job.load(folder/'00000.pt')
    assert job.fingerprint(states) == read(folder/'state.json')['fingerprints']['0']
    assert job.fingerprint(states) == job.fingerprint(states[:1]*2)
    return states[:1], np.load(folder/'choices.npy')


def run(mix, root, order, arm, source):
    job.te.configure()
    torch.set_num_threads(1)
    initial, assignments = original(mix, order)
    learner = job.restore(initial,2)
    keys = restrict(learner, arm)
    counts = inventory(learner,keys)
    folder = root/order/(arm+'.writing')
    folder.mkdir(parents=True)
    with np.load(mix/'data.npz') as z:
        train, tests = (torch.tensor(z[k], dtype=torch.long) for k in ('train', 'tests'))
    raw = np.empty((STEPS,128,2), np.float32)
    choices = np.zeros(STEPS, np.uint8)
    marks = {}
    clock = monotonic()
    for i in range(STEPS+1):
        if i in CHECKS:
            marks[str(i)] = stamp(learner,keys)
            assert marks[str(i)]['fixed'] == marks['0']['fixed']
            assert learner[2] == [initial[0]['step']+int((choices[:i]==j).sum()) for j in (0,1)]
            torch.save(job.model_state(*learner), folder/f'{i:05}.pt')
            probe = job.probe(learner[0],tests)
            if i == 0:
                np.testing.assert_array_equal(probe, np.load(mix/order/'Winner'/'test_00000.npy'), strict=True)
            np.save(folder/f'test_{i:05}.npy',probe)
            assert marks[str(i)] == stamp(learner,keys)
            print(order,arm,i,counts['private'],round(monotonic()-clock,1),flush=True)
        if i<STEPS:
            # The Lag branch in F121 applies a supplied index only after scoring both forecasts.
            raw[i], choices[i] = job.step(learner, train[i], 'Lag', None, int(assignments[i]))
    np.testing.assert_array_equal(choices, assignments, strict=True)
    np.save(folder/'online.npy', raw)
    np.save(folder/'choices.npy', choices)
    save(folder/'state.json', dict(order=order, arm=arm, keys=keys, counts=counts,
                                    fingerprints=marks, source=source, torch=str(torch.__version__)))
    folder.rename(root/order/arm)


def main(mix, root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require assertions and CPU only')
    source = subprocess.check_output(['git','rev-parse','HEAD'], cwd=job.DEV,text=True).strip()
    with np.load(mix/'data.npz') as z:
        assert {k:job.te.digest(z[k].tobytes()) for k in z} == NATURAL
    root.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=14, mp_context=get_context('spawn')) as pool:
        fits = [pool.submit(run,mix,root,o,k,source) for o in ORDERS for k in ARMS]
        for task in as_completed(fits):
            task.result()


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
