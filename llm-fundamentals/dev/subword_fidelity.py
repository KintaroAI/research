"""F498. Hold a frozen QKV ranking up to two distinct all-layer targets."""
from pathlib import Path
import sys
import json

import numpy as np
import torch

import subword_replay as old
import fidelity_scores as scoring
import fidelity_prices as prices
from subword_common import HERE, digest, load, observations, stream, write

SPEC = HERE.parent/'tasks/00486-subword-fidelity.json'
PARENT = 'df7bb4c07f39dbd22c209d6fa95d43b7d2745c61f437abcd688af59087a956b2'
MODULES = ('subword_fidelity','fidelity_prices','fidelity_scores','audit498','test_subword_fidelity')
RANGES = dict(validation=(2,16),report=(17,64))
eq = np.testing.assert_array_equal


def verify_files(folder,mark):
    file = folder/'manifest.json'
    assert digest(file) == mark
    for case,c in load(file)['cases'].items():
        for k,v in c['files'].items():
            path = folder/f'{case}-{k}.npy'
            assert digest(path) == v['sha256'] and path.stat().st_size == v['bytes']


def windows(f257,split,old_rows):
    start,n = RANGES[split]
    assert start == len(old_rows)+1
    corpus = stream(f257,split)
    at = start*4096
    block = corpus[at:at+n*4096+1].astype('i8')
    recent = torch.as_tensor(block,device='cuda').unfold(0,4097,4096)
    assert recent.shape == (n,4097)
    eq(old_rows.cpu().numpy()[:,1:].reshape(-1),corpus[1:(start-1)*4096+1])
    eq(recent.cpu().numpy()[:,:-1].reshape(-1),corpus[at:at+n*4096])
    eq(recent.cpu().numpy()[:,1:].reshape(-1),corpus[at+1:at+n*4096+1])
    return recent


def inputs(f257,f435,f496):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    assert digest(f496/'verified.json') == digest(f496/'scores.json') == PARENT
    archived = load(f496/'verified.json')
    assert archived['setup'] == digest(f496/'setup.json')
    assert archived['raw'] == digest(f496/'outputs.npz')
    original = load(f496/'setup.json')
    assert all(x['value'] == 0 for x in original.pop('observations'))
    verify_files(f496/'pilot', original.pop('pilot'))
    verify_files(f496/'pack',archived['pack'])
    cfg,model,v,r = old.inputs(f257,f435)
    assert cfg == original and '3090' in cfg['device']
    previous = dict(np.load(f496/'outputs.npz'))
    eq(previous['target'],r[:,1:].cpu().numpy(),strict=True)
    replayed = json.loads(json.dumps(old.compare(previous)))
    assert replayed == {k:archived[k] for k in replayed}
    head = archived['ranking']
    check_rows = dict(validation=v,report=r)
    active = {}
    for split,rows in check_rows.items():
        eq(np.load(f496/'pack'/(split+'-text.npy')),rows[0,:-1].cpu().numpy())
        active[split] = windows(f257,split,rows)
    cfg.update(spec_sha256=digest(SPEC), f496=PARENT, head=head, seed=scoring.SEED,
               windows={k:list(v) for k,v in RANGES.items()}, sample=prices.AT.tolist())
    cfg['code'].update({m:digest(HERE/(m+'.py')) for m in MODULES})
    return cfg,model,r[0],previous,active


def record(out, name, fields, verify):
    path = out/(name+'.npz')
    if verify:
        with np.load(path) as saved:
            assert set(fields) == set(saved.files)
            for k,v in fields.items():
                eq(v,saved[k],strict=True)
    else:
        with path.open('xb') as f:
            np.savez(f,**fields)
    return digest(path)


@torch.inference_mode()
def main(mode,out,f257,f435,f496):
    torch.cuda.set_per_process_memory_fraction(.24)
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    cfg,model,anchor,legacy,rows = inputs(f257,f435,f496)
    out.mkdir(parents=True,exist_ok=True)
    file = out/'setup.json'
    if mode == 'preflight':
        from test_subword_fidelity import tests
        tests()
        cfg['controls'] = prices.qualification(model,anchor,legacy)
        cfg['observations'] = observations(SPEC,dict(
            archives=(0,3),offsets=(0,80),anchor=(0,6),causal=(0,6),probability=(0,6),
            fixtures=(0,4),decisions=(0,4),accounting=(0,6)))
        write(file,cfg)
        print('Exact FP32 anchors and independent CPU softmax passed',cfg['head'])
        return
    locked = load(file)
    assert all(v['value'] == 0 for v in locked.pop('observations'))
    assert len(locked.pop('controls')) == 6 and cfg == locked
    verify = mode == 'verify'
    work, marks = {}, {}
    for split,batch in rows.items():
        arrays = prices.score(model,batch,verify)
        arrays['indices'] = np.arange(len(batch))+RANGES[split][0]
        marks[split] = record(out,split,arrays,verify)
        work[split] = scoring.work(len(batch))
        if split == 'validation':
            fixed = scoring.freeze(arrays,cfg['head'])
            if verify:
                assert fixed == load(out/'fixed.json')
            else:
                write(out/'fixed.json',fixed)
            print('Validation rankings frozen',fixed['complete']['orders'],flush=True)
        else:
            results = scoring.assess(fixed,arrays)
        del arrays
    payload = dict(**results,raw=marks,fixed=digest(out/'fixed.json'),setup=digest(file),work=work)
    if verify:
        assert payload == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),payload)
    print('Primary',results['decision'],flush=True)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
