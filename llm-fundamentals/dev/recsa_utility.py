"""F524. Learn how to use two retrieved ordinary passages before seeing the next word."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_utility_data as data
import recsa_utility_model as model
import recsa_utility_score as score
from subword_common import HERE, digest, fingerprint, load, observations, vector, write

SPEC = HERE.parent/'tasks/00512-recsa-utility.json'
CODE = ('recsa_utility', 'recsa_utility_data', 'recsa_utility_model', 'recsa_utility_score',
        'test_recsa_utility', 'audit524', 'audit257', 'subword_model', 'subword_common')
OBJECTIVES = ('Identity', 'Utility')
eq = np.testing.assert_array_equal


def design(panels):
    raw = {n: model.features(a['observed'], a['reference'], a['cosine']) for n, a in panels.items()}
    mu = raw[376].mean((0, 1, 2))
    scale = raw[376].std((0, 1, 2))
    assert (scale > 0).all()
    inputs = {n: torch.from_numpy(np.clip((v-mu)/scale, -8., 8.)) for n, v in raw.items()}
    return inputs, mu, scale


def setup(root):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.30)
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    paths, panels, labels, docs = data.inputs(root)
    reader = data.reader(paths[258])
    assert '4090' in torch.cuda.get_device_name()
    cfg = dict(spec_sha256=digest(SPEC), torch=str(torch.__version__), numpy=np.__version__,
               code={k: digest(HERE/(k+'.py')) for k in CODE},
               archives={str(n): h for n, (_, h) in data.PINS.items()},
               device=torch.cuda.get_device_name(), docs=docs, frozen=fingerprint(vector(reader).cpu().numpy()),
               baseline=fingerprint(vector(model.start()).numpy()))
    return cfg, panels, labels, reader


def check_soft(a):
    p = np.zeros((len(a['ask']), 3))
    p[:, 0] = 1.
    w = model.policies(a['rank'], a['accepted'], p, p)['Soft']
    old = np.stack((a['suffix'], a['winner'], a['winner']), 1)
    np.testing.assert_allclose(model.issued(w, old), a['soft'], atol=1.e-10, rtol=0)


def qualify(cfg, panels, labels, reader):
    from test_recsa_utility import checks
    checks()
    inputs, _, _ = design(panels)
    facts = cfg['controls'] = {}
    initial = model.start().eval()
    for n, a in panels.items():
        check_soft(a)
        classes = np.bincount(a['truth'], minlength=3)
        assert classes.min() >= 100
        report = facts[str(n)] = dict(classes=classes.tolist(),
            located=float((a['suffix']-a['located']).mean()),
            plain=int((labels[a['query']] == 0).all(1).sum()//2))
        assert report['plain'] >= 50
        raw = data.continuations(reader, a, True)
        report['sample'] = fingerprint(raw)
        local = inputs[n][data.sample_rows(a)]
        left = model.predict(initial, local)
        right = model.predict(initial, local.flip(1))
        np.testing.assert_allclose(left, right[:, [0, 2, 1]], atol=1.e-13, rtol=0)
        if n == 376:
            total = []
            for key, target in zip(OBJECTIVES, (a['truth'][data.sample_rows(a)], raw), strict=True):
                updated, trace = model.fit(key, local, target, np.arange(128)[None], pilot=True)
                assert np.isfinite(trace).all() and trace[0, 2] > 0
                assert not torch.equal(vector(initial), vector(updated))
                total.append(trace[0].tolist())
            report['pilot'] = total
        print(n, report, flush=True)
    cfg['observations'] = observations(SPEC, dict(archives=(0, 8), disjoint=(0, 3), prices=(0, 6),
            opportunity=(0, 3), causal=(0, 3), training=(0, 2), arithmetic=(0, 5)))


def save(path, record, verify):
    if verify:
        with np.load(path) as prior:
            assert set(prior) == set(record)
            for k, v in record.items():
                eq(v, prior[k], strict=True, err_msg=k)
    else:
        with path.open('xb') as f:
            np.savez(f, **record)
    return digest(path)


def study(out, panels, labels, reader, verify):
    inputs, mean, scale = design(panels)
    train = panels[376]
    schedule = model.schedule(len(train['truth']))
    future = data.continuations(reader, train)
    record = dict(order=schedule, mean=mean, scale=scale, future=future)
    fitting, frozen = {}, {}
    for key, target in zip(OBJECTIVES, (train['truth'], future), strict=True):
        learned, log = model.fit(key, inputs[376], target, schedule)
        record[key] = log
        path = out/(key+'.pt')
        if verify:
            ref = torch.load(path, map_location='cpu', weights_only=True)
            for name, x in learned.state_dict().items():
                assert torch.equal(x, ref[name]), name
        else:
            with path.open('xb') as f:
                torch.save(learned.state_dict(), f)
        frozen[key] = learned
        fitting[key] = dict(weights=digest(path), parameters=vector(learned).numel(),
                            loss=[float(log[i:i+60, 1].mean()) for i in (0, 540)])
        print('Trained', key, fitting[key], flush=True)
    raw = dict(training=save(out/'training.npz', record, verify))
    choices = {}
    for n in (386, 478):
        a = panels[n]
        keys = [model.predict(frozen[tag], inputs[n]) for tag in OBJECTIVES]
        priors = model.policies(a['rank'], a['accepted'], *keys)
        for key in OBJECTIVES:
            reversed_pair = model.predict(frozen[key], inputs[n].flip(1))
            np.testing.assert_allclose(priors[key], reversed_pair[:, [0, 2, 1]], atol=1.e-12, rtol=0)
        raw[str(n)+'-prior'] = save(out/f'{n}-prior.npz', priors, verify)
        choices[n] = priors
    print('Both test panels have committed initial weights.', flush=True)
    results = {}
    for n, priors in choices.items():
        a = panels[n]
        read = data.continuations(reader, a)
        gain = score.evaluate(priors, read)
        np.testing.assert_allclose(a['suffix']-gain['Soft'], a['soft'], atol=1.e-10, rtol=0)
        raw[str(n)+'-reads'] = save(out/f'{n}-reads.npz', dict(read=read, **gain), verify)
        result = results[str(n)] = score.metrics(a, labels, priors, gain)
        print(n, result['decision'], result['objective'], result['effects'], flush=True)
    return dict(training=fitting, raw=raw, evaluation=results, decision=results['386']['decision'],
                objective=results['386']['objective'])


def main(mode, out, root):
    cfg, panels, labels, reader = setup(root)
    path = out/'setup.json'
    out.mkdir(parents=True, exist_ok=True)
    if mode == 'preflight':
        qualify(cfg, panels, labels, reader)
        assert cfg['frozen'] == fingerprint(vector(reader).cpu().numpy())
        write(path, cfg)
        return
    provenance = load(path)
    assert all(provenance[k] == v for k, v in cfg.items())
    assert all(row['value'] == 0 for row in provenance['observations'])
    result = study(out, panels, labels, reader, mode == 'verify')
    assert cfg['frozen'] == fingerprint(vector(reader).cpu().numpy())
    result['setup'] = digest(path)
    if mode == 'verify':
        assert result == load(out/'scores.json')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'), result)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
