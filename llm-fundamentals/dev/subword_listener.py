"""F418. A new adapter between a frozen tree and a frozen language model."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import listener_adapter as bridge
import listener_score as metrics
import subword_open as original
from subword_common import HERE, bind, cosine, digest, fingerprint, load, observations, stream, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00406-subword-bridge.json'
MODULES = ['subword_listener','listener_adapter','listener_score','audit418','test_subword_listener',
           'subword_tree','subword_open','subword_codec','subword_precision','subword_recursion',
           'subword_dense','subword_countwords']


def gpu(x):
    return torch.as_tensor(x, device='cuda')


def read_sources(root):
    p = {i:root/f'exp_{i:05d}'/('001_'+s) for i, s in
         [(257,'corpus'), (258,'dense'), (327,'sibling'), (348,'gap'),
          (354,'relative'), (379,'arrange')]}
    cfg = bind(p[257], SPEC, MODULES)
    assert '4090' in cfg['device']
    source, check = {}, {}
    for i, path in p.items():
        if i == 257:
            continue
        c, s = load(path/'setup.json'), load(path/'verified.json')
        assert s == load(path/'scores.json') and c['f257'] == cfg['f257']
        assert digest(path/'setup.json') == (s['training'] if i == 258 else s)['setup']
        cfg['f'+str(i)] = digest(path/'verified.json')
        for module in ('subword_model', 'subword_codec', 'subword_tree'):
            if module in c['code']:
                assert cfg['code'][module] == c['code'][module]
        source[i], check[i] = c, s
    assert source[327]['training'] == source[354]['schedule']
    assert source[327]['lr'] == source[354]['lr']
    assert digest(p[258]/'terminal.pt') == check[258]['training']['weights']
    writers = {}
    for name in bridge.TREES:
        i = 354 if name == 'Split' else 327
        path = writers[name] = p[i]/(name+'.pt')
        assert check[i]['training'][name]['steps'] == 8192
        assert digest(path) == check[i]['training'][name]['weights']
    raw = p[379]/'inputs.npz'
    assert digest(raw) == check[379]['raw']['inputs']
    with np.load(raw) as z:
        starts, steps = z['starts'], z['steps']
    assert len(starts) == len(np.unique(starts)) == 262144
    assert steps.shape == (4096, 256)
    for block in steps.reshape(4, -1):
        np.testing.assert_array_equal(np.sort(block), np.arange(len(starts)))
    train = stream(p[257],'train')[starts[:, None]+np.arange(40,64)]
    rates = cosine(4096, 128, .001)
    assert digest(p[348]/'source.json') == source[348]['source']
    row = load(p[348]/'source.json')
    assert digest(p[348]/'panel.npz') == row['panels']['source']
    assert digest(p[348]/'rows.json') == row['rows']
    assert len(set(x['doc'] for x in load(p[348]/'rows.json'))) == 8704
    with np.load(p[348]/'panel.npz') as z:
        ix = z['arrival'].ravel()
        np.testing.assert_array_equal(np.sort(ix), np.arange(8704))
        text = z['windows'][ix, 80:120]
    report, pilot = text[512:], text[:512]
    assert report.shape == (8192, 40)
    assert np.unique(report[:, :16], axis=0).shape[0] == len(report)
    design = metrics.design(report[:, :16], report[:, 16:24])
    assert not np.any(design['exchange'] == np.arange(len(report)))
    assert not np.any(design['ending'][design['eligible']] == np.arange(len(report))[design['eligible']])
    assert not np.intersect1d(np.ascontiguousarray(train).view('V48').ravel(),
                              np.ascontiguousarray(report[:, :24]).view('V48').ravel()).size
    lm = original.reader('Dense', p[258], None, None).requires_grad_(False)
    archive = dict(starts=starts, steps=steps, rates=rates, report=report, pilot=pilot, **design)
    cfg.update(inputs={k:fingerprint(v) for k, v in archive.items()}, train=fingerprint(train),
               frozen=bridge.state(lm), initial=bridge.state(bridge.fresh(lm)),
               parameters=sum(v.numel() for v in bridge.fresh(lm).parameters()),
               eligible=dict(stories=len(report), training=len(train), exclusive=int(design['strict'].sum()),
                             pairs=int(design['eligible'].sum()),
                             endings=len(np.unique(design['cluster'][design['eligible']])),
                             absent=int(design['neither'].sum())))
    return cfg, lm, writers, train, archive


def source_bank(name, tree, lm, x):
    z = bridge.messages(name, lm, tree, x)
    assert z.shape == (len(x), 2, 256) and z.dtype == torch.float16
    summary = dict(wire=fingerprint(z.cpu().numpy()))
    if tree is not None:
        root = z.cpu().numpy().reshape(len(x), 512).view('u1')
        _, ids = original.receive(tree, root, 16, 1)
        n = int((ids == x.cpu().numpy()).all(1).sum())
        assert n >= .99*len(x), (name, n)
        summary.update(decoded=fingerprint(ids), exact=n, state=bridge.state(tree))
    return z, summary


@torch.no_grad()
def qualify_reader(lm, pilot):
    src = pilot[:, :16]
    truth = pilot[:, 16:24]
    raw = lm.table(src)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        pred = bridge.predict(lm, raw, truth)
        direct = lm(torch.cat([src, truth[:, :-1]], 1))[:, 15:]
        assert torch.equal(pred, direct)
        changed = (truth+55) % 10000
        altered = bridge.predict(lm, raw, changed)
        assert torch.equal(pred[:, 0], altered[:, 0])
        assert (pred[:, 1] != altered[:, 1]).any(1).all()
    forecasts = [bridge.score(lm, x, truth) for x in (raw, raw.roll(256, 0))]
    savings = float(np.mean(metrics.bits(forecasts[1])-metrics.bits(forecasts[0])))
    assert savings >= .02
    for s in forecasts:
        np.testing.assert_allclose(metrics.bits(s)[:2],
            -torch.log_softmax(torch.from_numpy(s['sample']).double(), -1).gather(
                -1, truth[:2].cpu().unsqueeze(-1)).squeeze(-1).numpy()/np.log(2.), atol=1e-9)
    return savings


def qualify(cfg, lm, writers, train, arc):
    x = gpu(arc['report'][:, :16].astype('i8'))
    sample = gpu(train[:256].astype('i8'))
    idx = gpu(np.arange(len(sample)))
    cfg['pilot_saved'] = qualify_reader(lm, gpu(arc['pilot'].astype('i8')))
    cfg['report'] = {}
    for name in bridge.FITS:
        tree = bridge.writer(writers[name], 'cuda') if name in writers else None
        prior = bridge.state(tree) if tree is not None else None
        words, cfg['report'][name] = source_bank(name, tree, lm, x)
        if name == 'Blank':
            assert torch.equal(words[0].expand_as(words), words)
        if name in ('Last','Blank'):
            assert torch.equal(words, words[gpu(arc['ending'])])
        if tree is not None:
            alt = bridge.messages(name, lm, tree, x[:256].roll(7, 0))
            assert torch.equal(alt, words[:256].roll(7, 0))
        bank = bridge.messages(name, lm, tree, sample[:, :16])
        adapter = bridge.fresh(lm)
        with torch.no_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
            v = adapter(bank)
            a = bridge.predict(lm, v, sample[:, 16:])
            b = bridge.predict(lm, v, (sample[:, 16:]+99) % 10000)
            assert torch.equal(a[:, 0], b[:, 0])
            assert (a[:, 1] != b[:, 1]).any(-1).all()
        step = bridge.updater(adapter, lm, bank, sample[:, 16:], idx)
        assert bridge.state(adapter) == cfg['initial']
        assert all((v == 0).all() for st in step.opt.state.values() for v in st.values())
        upd = step(idx, gpu(.0001)).clone()
        assert torch.isfinite(upd).all() and upd[1] > 0
        assert bridge.state(adapter) != cfg['initial']
        assert bridge.state(lm) == cfg['frozen'] and all(w.grad is None for w in lm.parameters())
        if tree is not None:
            assert bridge.state(tree) == prior and all(w.grad is None for w in tree.parameters())
        print('Qualified', name, cfg['report'][name].get('exact'))
        del step, adapter, tree
    controls = {k:dict(mean=.02, ci95=[.001,.1]) for k in
                ('Copy','Shift','Blank','ending','strict','neither')}
    assert metrics.verdict(controls) == 'success'
    controls['ending']['ci95'][0]=0.
    assert metrics.verdict(controls) == 'inconclusive'
    controls['neither']['mean']=0.
    assert metrics.verdict(controls) == 'negative'
    n = dict(**cfg['eligible'], writers=4, fit=7, pilot=len(arc['pilot']),
             logits=len(sample), swaps=2, decisions=3)
    cfg['observations'] = observations(SPEC, {k:(0,v) for k,v in n.items()})


def fit(out, name, cfg, lm, table, targets, order, rates, verify):
    path, log = out/(name+'.pt'), out/(name+'.npy')
    model = bridge.fresh(lm)
    assert bridge.state(model) == cfg['initial']
    encoded = fingerprint(table.cpu().numpy())
    if verify:
        row = load(out/'scores.json')['training'][name]
        assert digest(path) == row['weights'] and digest(log) == row['log']
        assert row['messages'] == encoded
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        assert row['final'] == bridge.state(model)
        return model, row
    assert not path.exists() and not log.exists()
    step = bridge.updater(model, lm, table, targets, order[0])
    assert bridge.state(model) == cfg['initial']
    torch.cuda.synchronize()
    start = time.monotonic()
    trace = torch.empty((len(order), 2), device='cuda')
    for i in range(len(order)):
        trace[i].copy_(step(order[i], rates[i]))
        if (i+1) % 512 == 0:
            window = trace[i-511:i+1]
            assert torch.isfinite(window).all()
            print(name, i+1, 'train nats', round(window[:, 0].mean().item(),5),
                  'seconds', round(time.monotonic()-start,1))
    data = trace.cpu().numpy()
    row = dict(seconds=time.monotonic()-start, steps=len(trace), messages=encoded,
               final=bridge.state(model), epochs=data.astype('f8').reshape(4,-1,2).mean(1).tolist())
    assert row['final'] != cfg['initial']
    torch.save(model.state_dict(), path)
    np.save(log, data)
    row.update(weights=digest(path), log=digest(log))
    return model, row


def main(mode, out, root):
    out.mkdir(exist_ok=True, parents=True)
    cfg, lm, writers, train, arc = read_sources(root)
    setup = out/'setup.json'
    if mode == 'preflight':
        qualify(cfg, lm, writers, train, arc)
        print('Eligible', cfg['eligible'], 'pilot saved', cfg['pilot_saved'])
        return write(setup, cfg)
    admission = load(setup)
    assert admission.pop('observations') and admission.pop('pilot_saved') >= .02
    report = admission.pop('report')
    assert admission == cfg
    verify = mode == 'verify'
    assert verify or not (out/'scores.json').exists()
    raw, training, scores = {}, {}, {}
    def save(name, data):
        raw[name] = store(out, name, data, verify)[0]
    save('inputs', arc)
    data = gpu(train.astype('i8'))
    x = gpu(arc['report'].astype('i8'))
    orders, rates = gpu(arc['steps']), gpu(arc['rates'])
    for name in bridge.READERS:
        if name in bridge.FITS:
            tree = bridge.writer(writers[name], 'cuda') if name in writers else None
            state = bridge.state(tree) if tree is not None else None
            bank, info = source_bank(name, tree, lm, x[:, :16])
            assert info == report[name]
            messages = bridge.messages(name, lm, tree, data[:, :16])
            adapter, training[name] = fit(out, name, cfg, lm, messages, data[:, 16:],
                                          orders, rates, verify)
            if tree is not None:
                assert state == bridge.state(tree)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                prefix = torch.cat([adapter(part) for part in bank.split(256)])
            del messages, tree, adapter
        else:
            prefix = lm.table(x[:, (0 if name == 'Full' else 14):16])
        scores[name] = {}
        payload = {}
        for condition in metrics.CONDITIONS:
            v = prefix if condition == 'direct' else prefix[gpu(arc[condition])]
            rec = bridge.score(lm, v, x[:, 16:])
            scores[name][condition] = metrics.bits(rec)
            payload.update({condition+'_'+k:a for k,a in rec.items()})
        assert cfg['frozen'] == bridge.state(lm)
        if name in ('Blank','Last','Tail'):
            np.testing.assert_array_equal(scores[name]['direct'], scores[name]['ending'])
        save(name, payload)
        print(name, 'immediate bits', scores[name]['direct'][:, :8].mean())
    analysis = metrics.summarize(scores, arc)
    s = dict(training=training, setup=digest(setup), raw=raw, **analysis)
    if verify:
        assert s == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'), s)
    print('Replayed' if verify else 'Scored', s['results'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
