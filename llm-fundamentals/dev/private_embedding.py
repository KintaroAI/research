"""F00028. Private tied byte vectors or a larger rank on every projection."""
import argparse
import json
from pathlib import Path
import torch
import private_path as pp
import tiny_experts as te

SPECS = {'Rank7':(7,False), 'Rank7 + E':(7,True), 'Rank11':(11,False)}


def reload_arm(parent, out, arm, tied, probe, original):
    name = arm['name']
    state = torch.load(out/f'{name}.pt', weights_only=True, map_location='cpu')
    assert state['step'] == arm['records'][-1]['step']
    assert state['rank'] == arm['rank']
    net = pp.restore(parent, arm['rank'], state['branch'], tied).cuda().eval()
    assert te.model_hash(net) == arm['endpoint']
    assert arm['private'] == sum(p.numel() for p in pp.additional(net).values())
    if arm['rank']:
        pp.check_parent(net, parent, tied)
    for snap in arm['records']:
        blocks = torch.load(out/f"{name}-B{snap['step']}.pt", weights_only=True, map_location='cpu')
        for k in probe:
            assert snap[k]['bpb'] == blocks[k].double().mean().item()
            if snap['step'] == 0:
                assert te.evaluate(parent, probe[k])[0] == snap[k]
    for k in probe:
        assert te.evaluate(net, probe[k])[0] == arm['records'][-1][k]
    if arm['status'] == 'complete':
        assert pp.mixed_scores(net, original) == arm['mixed']
    print(name, 'verified', flush=True)


def run(source, ref, out, verify):
    te.configure()
    data, probe, hashes = te.read_data('cuda')
    order = te.streams(data)['B']
    parent = pp.load_parent(source,'cuda')
    old = json.loads((ref/'summary.json').read_text())
    assert old['parent'] == te.model_hash(parent) and old['data'] == hashes
    assert old['stream'] == te.digest(order.cpu().numpy().tobytes())
    original = pp.original_scores(parent)
    control = old['arms'][0]
    assert control['name'] == 'Full'
    reload_arm(parent, ref, control, False, probe, original)
    out.mkdir(exist_ok=True, parents=True)
    source_hash = {path.name:te.digest(path.read_bytes()) for path in
                   map(Path, [__file__, pp.__file__, te.__file__, pp.paths.__file__])}
    report = {**old, 'script':source_hash, 'arms':[control]}
    if (out/'summary.json').exists():
        saved = json.loads((out/'summary.json').read_text())
        assert all(report[k] == saved[k] for k in report if k not in ('arms','selected'))
        assert saved['arms'][0] == control
        report = saved
    for index, (name, (rank, tied)) in enumerate(SPECS.items(),1):
        if index < len(report['arms']):
            arm = report['arms'][index]
            assert (arm['name'],arm['rank'],arm['tied']) == (name,rank,tied)
            if verify:
                reload_arm(parent, out, arm, tied, probe, original)
            continue
        assert not verify
        arm, net = pp.train_one(name, parent, order, data['B'], probe, out, rank, tied)
        assert old['parent'] == te.model_hash(parent)
        arm['tied'] = tied
        if arm['status'] == 'complete':
            arm['mixed'] = pp.mixed_scores(net, original)
        report['arms'].append(arm)
        te.save_json(out, report)
    report['selected'] = pp.decision(report)
    _, base, emb, more = report['arms']
    report['prefer_embedding'] = ('decision' in emb and emb['decision']['quality']
        and emb['decision']['within_budget'] and more['status'] == 'complete'
        and emb['records'][-1]['B']['bpb'] <= more['records'][-1]['B']['bpb'] + .01)
    if verify:
        assert report == json.loads((out/'summary.json').read_text())
    else:
        te.save_json(out, report)
    print('Selected', report['selected'], 'Prefer embedding', report['prefer_embedding'])


def render(out):
    from private_page import render as draw
    draw(out)
    path = out/'comparison.html'
    text = path.read_text().replace('F00027','F00028').replace('Room for a second skill','Where to spend 10% more weights')
    text = text.replace('How small can the addition be?', 'Should we spend part of the budget on how the model reads and writes bytes?')
    text = text.replace('Full updates an entire second copy.', 'Full updates an entire second copy. + E gives the new path its own 32,768 byte embedding weights for both input and output.')
    path.write_text(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run','verify','page'])
    for k in ('source','ref','out'):
        parser.add_argument('--'+k, type=Path, required=True)
    a = parser.parse_args()
    if a.action == 'page':
        render(a.out)
    else:
        run(a.source, a.ref, a.out, a.action == 'verify')
