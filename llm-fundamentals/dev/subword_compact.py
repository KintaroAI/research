"""F304. Learn search maps over a fixed 96-byte root and open that same root."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import audit280
import bridge_probe as bridge
import compact_probe as probe
import neighbor_probe as animal
import subword_bridge as base
import subword_open as reader
import synopsis_gallery as gallery
import trit_wire as wire
from subword_codec import payload, restore
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_consequence import frozen_hash, key_wire
from subword_recursion import panel
from subword_trits import fresh as hybrid

SPEC = HERE.parent/'tasks/00292-subword-compact.json'
MODULES = [*base.MODULES, 'subword_binary', 'audit270', 'audit266', 'audit280',
           'subword_trits', 'trit_wire', 'neighbor_panel', 'neighbor_probe',
           'keyrate_probe', 'audit286', 'audit290', 'compact_probe', 'subword_compact',
           'test_subword_compact', 'audit304']


def inputs(f257, f278, f280, f281, f283, f290):
    meta = bind(f257, SPEC, MODULES)
    assert any(card in meta['device'] for card in ('3090', '4090'))
    assert reader.BATCH == 32 and base.BATCH == 256 and base.loss.TEMPERATURE == .1
    assert torch.get_float32_matmul_precision() == 'highest'
    for i, src in [(278, f278), (280, f280), (281, f281), (283, f283), (290, f290)]:
        setup = load(src/'setup.json')
        r = load(src/'verified.json')
        assert r == load(src/'scores.json') and r['setup'] == digest(src/'setup.json')
        for prev in ('f257', 'f278', 'f281', 'f283'):
            if prev in setup:
                assert setup[prev] == meta[prev]
        meta[f'f{i}'] = digest(src/'verified.json')
        if i == 278:
            assert r['decision'] == 'success'
            for k in ('inputs.npz', 'labels.npz'):
                assert digest(src/k) == r['raw'][k]
        elif i == 280:
            meta['f263'] = setup['f263']
            assert digest(src/'Hybrid.pt') == r['updates']['Hybrid']['weights']
            assert digest(src/'Hybrid.npz') == r['updates']['Hybrid']['raw']
        elif i == 281:
            assert r['decision'] == 'success' and digest(src/'pairs.npz') == r['raw']
        elif i == 283:
            assert setup['f263'] == meta['f263']
            for key in ('bridge_probe', 'subword_bridge', 'subword_contrast', 'subword_consequence'):
                assert setup['code'][key] == meta['code'][key]
            for name in probe.MAPS:
                for s in ('val', *bridge.SPLITS):
                    assert digest(src/f'{name}-{s}.npz') == r['raw'][name+'-'+s]
            assert digest(src/'updates.npz') == r['training']['raw']
            assert base.state(base.fresh()) == setup['initial']
            meta.update(initial=setup['initial'], order=setup['order'])
            assert meta['order'] == bridge.signature(bridge.schedule())
        else:
            for name in ('panel', 'detail', *probe.REFERENCES):
                assert digest(src/f'{name}.npz') == r['raw'][name]
    with np.load(f290/'panel.npz') as a:
        data = dict(a)
    assert {k:fingerprint(v) for k, v in data.items()} == setup['panel']
    assert data['ids'].shape == (11, 336, 16) and data['pool'].shape == (42, 2, 4, 42)
    model = hybrid(f280/'Hybrid.pt', 'Hybrid').requires_grad_(False).eval()
    meta.update(frozen=frozen_hash(model), parameters=sum(x.numel() for x in base.fresh().parameters()))
    return meta, model, bridge.fields(f281), data


@torch.no_grad()
def encode(model, rows):
    """FP16 at internal heights. Apply the actual F280 fields only at the final height."""
    assert rows.ndim == 2 and rows.shape[1] in (16, 64)
    # reader.send uses encode and merge, avoiding a second rounding of Compact.tree().
    raw = reader.send(model, rows, 16)[0]
    packed = wire.pack(restore(raw, 'cuda'), 'Hybrid')
    assert packed.dtype == np.uint8 and packed.shape == (len(rows), 96)
    return packed, raw


def expand(packet):
    """The recomputable FP16 input to the existing F283 scoring code."""
    return payload(wire.unpack(packet, 'Hybrid', 'cuda').cpu().numpy())


def decode(model, packet, depth):
    return reader.receive(model, expand(packet), 16, depth)[1]


def delivered(model, packet, depth):
    own = decode(model, packet, depth)
    offset = len(packet)//2
    other = decode(model, np.roll(packet, offset, axis=0), depth)
    np.testing.assert_array_equal(other, np.roll(own, offset, axis=0))
    return own


def record(model, q, p):
    q, p = q.reshape(-1, 16), p.reshape(-1, 64)
    q96, qfull = encode(model, q)
    p96 = encode(model, p)[0]
    # The original FP16 query remains separate for its explicit diagnostic.
    qread = reader.receive(model, qfull, 16, 1)[1]
    rolled = np.roll(qfull, len(qfull)//2, axis=0)
    np.testing.assert_array_equal(reader.receive(model, rolled, 16, 1)[1], np.roll(qread, len(qread)//2, axis=0))
    special = dict(q=q96, p=p96, qfull=qfull, qread=qread)
    normal = dict(qwire=expand(q96), pwire=expand(p96), qp=delivered(model, q96, 1), pp=delivered(model, p96, 3))
    scores = dict(query=probe.accuracy(q, normal['qp']), passage=probe.accuracy(p, normal['pp']),
                  query_fp16=probe.accuracy(q, special['qread']))
    return normal, special, scores


def replay_report(model, f257, f280, device):
    x = panel(f257, 'report')
    packet, raw = encode(model, x)
    predicted = decode(model, packet, 3)
    np.testing.assert_array_equal(packet, audit280.pack_reference(raw.view('<f2'), 'Hybrid'))
    np.testing.assert_array_equal(expand(packet), payload(audit280.unpack_reference(packet, 'Hybrid')))
    with np.load(f280/'Hybrid.npz') as r:
        agreement = dict(bit=float(1-np.unpackbits(packet ^ r['wire']).mean()),
                         id=float((predicted == r['pred']).mean()))
    assert min(agreement.values()) >= (1. if '4090' in device else .99)
    return agreement, dict(wire=packet, pred=predicted)


def check_references(f278, f283, f290, data):
    """Replay actual F283 terminal rankings, including on F290's animal probes."""
    old = load(f283/'verified.json')['views']
    ref = load(f290/'verified.json')['views']
    for name in probe.MAPS:
        with np.load(f283/f'{name}-val.npz') as val:
            centers = {k:bridge.vectors(val[k+'wire']) for k in 'qp'}
        for split, size in [('hard', 128), ('random', 512)]:
            labels = gallery.load_labels(f278, split)
            with np.load(f283/f'{name}-{split}.npz') as a:
                s = bridge.similarities(bridge.vectors(a['qwire']), bridge.vectors(a['pwire']), centers)
                assert s.shape == (size, 4, 4)
                np.testing.assert_allclose(s, a['sim'], rtol=0, atol=1e-12)
            assert gallery.evaluate(s, labels) == old[split][name]['key']
        tag = 'Mean' if name == 'Raw' else 'Fixed'+name
        with np.load(f290/f'{tag}.npz') as a:
            center = centers['q'].mean(0)
            np.testing.assert_allclose(center, a['center'], atol=1e-12, rtol=0)
            z = bridge.vectors(a['wire'])-center
            _, choices = animal.scores(z.reshape(11, 336, 512))
            np.testing.assert_allclose(choices['intact'], a['intact'], rtol=0, atol=1e-12)
        with np.load(f290/'detail.npz') as a:
            exact = (a['decoded'] == data['ids'][0]).all(1)
        assert animal.matched(choices['intact'], exact) == ref[tag]['full']['intact']


def preflight(meta, model, ids, data, f257, f278, f280, f283, f290):
    from test_subword_compact import controls
    controls()
    check_references(f278, f283, f290, data)
    order = bridge.schedule()
    with np.load(f283/'updates.npz') as a:
        np.testing.assert_array_equal(a['order'], order)
    assert all(np.array_equal(np.sort(x), np.arange(16, 1040)) for x in order.reshape(8, 1024))
    meta['agreement'] = replay_report(model, f257, f280, meta['device'])[0]
    v = panel(f257, 'validation')
    meta['validation'] = record(model, v.reshape(-1, 16), v)[2]
    print('F280 agreement', meta['agreement'], 'validation', meta['validation'])
    for rows, depth in [(v.reshape(-1, 16).copy(), 1), (v.copy(), 3)]:
        packet, raw = encode(model, rows)
        np.testing.assert_array_equal(packet, audit280.pack_reference(raw.view('<f2'), 'Hybrid'))
        expected = decode(model, packet, depth)
        head = base.fresh()
        keys = key_wire(head, expand(packet))
        rows[1:] = 0
        np.testing.assert_array_equal(packet[0], encode(model, rows)[0][0])
        rows.fill(0)
        raw.fill(0)
        saved = packet.copy()
        packet.fill(0)
        for offset in (0, len(rows)//2):
            physical = np.roll(saved, offset, 0)
            expanded = expand(physical)
            np.testing.assert_array_equal(expanded, payload(audit280.unpack_reference(physical, 'Hybrid')))
            np.testing.assert_array_equal(decode(model, physical, depth), np.roll(expected, offset, 0))
            np.testing.assert_array_equal(key_wire(head, expanded), np.roll(keys, offset, 0))
    base.loss.analytic('cuda')
    cache = {}
    for k in bridge.FIELDS:
        packet = encode(model, ids[k][order[0]])[0]
        cache[k] = wire.unpack(packet, 'Hybrid', 'cuda').unsqueeze(0)
    shifted = base.batch(cache, 'Shift', 0)[1]
    assert torch.equal(shifted.roll(-1, 0), cache['Synopsis'][0])
    assert (shifted != cache['Synopsis'][0]).flatten(1).any(1).all()
    for arm in bridge.FITS:
        for rate in (0., .001):
            head = base.fresh()
            assert base.state(head) == meta['initial']
            opt = torch.optim.AdamW(head.parameters(), lr=rate)
            assert not opt.state
            z = base.loss.step(head, opt, *base.batch(cache, arm, 0))
            assert torch.isfinite(z).all() and z.min() > 0
            assert (base.state(head) == meta['initial']) == (rate == 0)
    assert frozen_hash(model) == meta['frozen']
    counts = dict(sources=6, schedule=8192, panels=682, packet=2048, isolation=2, reference=3,
                  choices=5, updates=6, rates=2)
    meta['observations'] = observations(SPEC, {k:(0, n) for k, n in counts.items()})


def cache_bytes(model, ids, verify, save):
    """Cache the actual bytes in F281 order and expose only their dequantizations."""
    held, cache, hashes = {}, {}, {}
    for name in bridge.FIELDS:
        a = ids[name]
        assert a.shape[:2] == (1040, 256)
        physical = np.empty((1040, 256, 96), dtype='u1')
        if not verify:
            cache[name] = torch.empty((1024, 256, 2, 256), dtype=torch.float32, device='cuda')
        for j in range(0, len(a), 16):
            packet = encode(model, a[j:j+16].reshape(-1, a.shape[2]))[0]
            physical[j:j+16] = packet.reshape(16, 256, 96)
            if not j:
                held[name] = expand(packet)
            elif not verify:
                cache[name][j-16:j] = wire.unpack(packet, 'Hybrid', 'cuda').reshape(16, 256, 2, 256)
        hashes[name] = bridge.signature(physical[16:])
        save('train-'+name, dict(wire=physical))
        print('96-byte cache', name, hashes[name])
    save('Raw-held', held)
    return held, cache, hashes


def query_view(head, packets, full, f278, save, views):
    """Change only the input to the query side after the compact fit has ended."""
    for split in ('val', *bridge.SPLITS):
        z = dict(qwire=key_wire(head, full[split]['qfull']), pwire=key_wire(head, packets[split]['pwire']))
        x, y = (bridge.vectors(z[k+'wire']) for k in 'qp')
        if split == 'val':
            centers = dict(q=x, p=y)
        else:
            q, p = gallery.load_fields(f278, split)
            scores, extra = bridge.search(x, y, centers, gallery.load_labels(f278, split),
                                         dict(query=q, passage=p),
                                         dict(query=full[split]['qread'], passage=packets[split]['pp']))
            views[split]['QueryFP16'] = scores
            z.update(extra)
        save('QueryFP16-'+split, z)


def stories(out, models, model, f257, f278, f283, save, raw, verify):
    packets, special, detail, gains, baseline = {}, {}, {}, {}, {}
    for split in ('val', *bridge.SPLITS):
        if split == 'val':
            p = panel(f257, 'validation')
            q = p.reshape(-1, 16)
        else:
            q, p = gallery.load_fields(f278, split)
        packets[split], special[split], detail[split] = record(model, q, p)
        save('physical-'+split, special[split])
        if split == 'val':
            save('validation-read', {k:packets[split][k] for k in ('qp', 'pp')})
    # Every Raw-*.npz float is reconstructed from the corresponding physical-*.npz.
    views, archive = base.evaluate(out, models, packets, f278, verify)
    raw.update(archive)
    query_view(models['Synopsis'], packets, special, f278, save, views)
    for split in bridge.SPLITS:
        q, p = gallery.load_fields(f278, split)
        ids, labels = dict(query=q, passage=p), gallery.load_labels(f278, split)
        gains[split] = {}
        for k in probe.STORY:
            read = dict(qp=packets[split]['qp'], pp=packets[split]['pp'])
            if k == 'QueryFP16':
                read['qp'] = special[split]['qread']
            with np.load(out/f'{k}-{split}.npz') as a:
                gains[split][k] = probe.returns(a, labels, ids, read)
        with np.load(f283/f'Raw-{split}.npz') as old, np.load(f283/f'Synopsis-{split}.npz') as a:
            baseline[split] = probe.returns(a, labels, ids, old)
    prior = load(f283/'verified.json')['views']
    lexical = load(f278/'verified.json')['lexical']
    paired, joint = probe.comparisons(views, prior, lexical, gains, baseline)
    return dict(views=views, fidelity=detail, joint=gains, mean_joint=baseline, paired=paired,
                joint_paired=joint, **probe.decision(views, paired, detail, gains))


def animals(out, models, model, data, f290, save):
    rows = data['ids'].reshape(-1, 16)
    packet = encode(model, rows)[0]
    read = delivered(model, packet[:336], 1)
    save('animal-packets', dict(wire=packet, decoded=read))
    fp = expand(packet)
    text = data['ids'][0]
    pos = data['pos']
    good = (read == text)[np.arange(336), pos]
    views = {}
    for k in probe.MAPS:
        keys = fp if k == 'Raw' else key_wire(models[k], fp)
        x = bridge.vectors(keys)
        with np.load(out/f'{k}-val.npz') as val:
            center = bridge.vectors(val['qwire']).mean(0)
        sim, choices = animal.scores((x-center).reshape(11, 336, 512))
        rec, nearest = animal.measure(sim, choices, data, read)
        rec['spread'] = animal.spread(keys, x)
        rec['marker'] = probe.marker(choices['intact'], good)
        views[k] = rec
        save('animal-'+k, dict(wire=keys, center=center, sim=sim, nearest=nearest, **choices))
        print('animal', k, rec['full']['intact']['estimate'], rec['marker']['joint']['estimate'])
    return dict(detail=probe.accuracy(text, read, pos), **probe.transfer(views, load(f290/'verified.json')['views']))


def main(mode, out, f257, f278, f280, f281, f283, f290):
    assert mode in ('preflight', 'run', 'verify')
    torch.set_float32_matmul_precision('highest')
    meta, model, ids, data = inputs(f257, f278, f280, f281, f283, f290)
    if mode == 'preflight':
        out.mkdir(parents=True, exist_ok=True)
        preflight(meta, model, ids, data, f257, f278, f280, f283, f290)
        return write(out/'setup.json', meta)
    setup = load(out/'setup.json')
    assert setup.pop('observations')
    validation = setup.pop('validation')
    agreement = setup.pop('agreement')
    assert setup == meta
    verify = mode == 'verify'
    raw = {}
    def save(key, values):
        raw[key] = reader.store(out, key, values, verify)
    replay, report = replay_report(model, f257, f280, meta['device'])
    assert replay == agreement
    save('report', report)
    start = time.monotonic()
    held, cache, hashes = cache_bytes(model, ids, verify, save)
    seconds = time.monotonic()-start
    if verify:
        original = load(out/'scores.json')
        assert original['cache'] == hashes
        seconds = original['encode_seconds']
    print('encoding seconds', seconds)
    models, training = base.train(out, cache, held, meta, verify)
    del cache
    diagnostic = dict(Raw=base.diagnostic(held), **training['history']['8192'])
    results = stories(out, models, model, f257, f278, f283, save, raw, verify)
    assert validation == results['fidelity']['val']
    neighbors = animals(out, models, model, data, f290, save)
    assert meta['frozen'] == frozen_hash(model)
    result = dict(setup=digest(out/'setup.json'), raw=raw, training=training, cache=hashes,
                  held=diagnostic, encode_seconds=seconds, animal=neighbors, **results)
    if verify:
        assert result == original
        write(out/'verified.json', result)
    else:
        write(out/'scores.json', result)
    print(result['decision'], result['checks'], neighbors['decision'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 9
    main(sys.argv[1], *map(Path, sys.argv[2:]))
