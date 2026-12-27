"""F00030. Paired continuations. Decide only after both paths reach the same update."""
import argparse
import copy
import json
from pathlib import Path
import torch
import tiny_experts as te
import private_path as pp

STEPS = [2048,4096,8192,16384,32768]


def batches(n):
    # The same random permutation as at 2,048, now taking a longer prefix.
    assert STEPS[-1]*te.BATCH <= (n-1)//te.T
    order = te.starts(n, STEPS[-1], te.SEED+1)
    assert order.unique().numel() == order.numel()
    assert torch.equal(order[:STEPS[0]], te.starts(n, STEPS[0], te.SEED+1))
    return order


def stop_reason(step, old_gap, choice, gap):
    if choice:
        return 'quality and size passed'
    if step >= 8192 and gap > .15 and old_gap-gap < .02:
        return 'insufficient progress'
    if step >= STEPS[-1]:
        return 'limit'
    return None


def unpack(state, parent, tied, device):
    net = pp.restore(parent, state['rank'], state['branch'], tied).to(device)
    opt = torch.optim.AdamW(pp.additional(net).values(), lr=.001, betas=(.9,.99),
                            weight_decay=0, fused=device=='cuda')
    opt.load_state_dict(state['optimizer'])
    assert all(int(x['step']) == state['step'] for x in opt.state.values())
    return net, opt


def pack(net, opt, rank, step):
    return dict(step=step, rank=rank, branch={k:v.detach().cpu() for k,v in pp.additional(net).items()},
                optimizer=opt.state_dict())


def unpack_file(file, parent, tied, step, endpoint):
    saved = torch.load(file, map_location='cpu', weights_only=True)
    assert saved['step'] == step
    net, opt = unpack(saved, parent, tied, 'cuda')
    assert te.model_hash(net) == endpoint
    return net, opt


def reload_test(net, opt, parent, arm, step, batch, device):
    # Build a fresh copy and repeat the *next* update on both copies.
    state = copy.deepcopy(pack(net, opt, arm['rank'], step))
    duplicate, other = unpack(state, parent, arm.get('tied',False), device)
    for model, optimizer in [(net,opt),(duplicate,other)]:
        te.train_step(model, optimizer, batch, step+1)
    assert te.model_hash(net) == te.model_hash(duplicate)
    for a,b in zip(opt.state.values(), other.state.values(), strict=True):
        assert all(torch.equal(a[k], b[k]) for k in a)


def extend(net, opt, parent, previous, start, stop, order, data, probe, original, folder):
    name = previous['name']
    arm = {k:v for k,v in previous.items() if k in ('name','rank','private','group','status','tied')}
    arm['records'] = []
    rank = arm['rank']
    offsets = torch.arange(te.T+1, device='cuda')
    for step, idx in enumerate(order[start:stop].unbind(), start+1):
        batch = data[idx[:, None]+offsets].long()
        if step == start+2:
            reload_test(net, opt, parent, arm, step-1, batch, 'cuda')
        else:
            loss = te.train_step(net, opt, batch, step)
            if step % 256 == 0:
                assert torch.isfinite(loss)
            if step % 2048 == 0:
                print(name, step, 'train loss', float(loss), flush=True)
    if rank:
        pp.check_parent(net, parent, arm.get('tied',False))
    te.make_record(net, probe, 'B', stop, folder, arm)
    arm['endpoint'] = te.model_hash(net)
    torch.save(pack(net, opt, rank, stop), folder/f'{name}.pt')
    arm['mixed'] = pp.mixed_scores(net, original)
    return arm


def evaluate(folder, parent, arm, step, probe, original):
    name = arm['name']
    net, _ = unpack_file(folder/f'{name}.pt', parent, arm.get('tied',False), step, arm['endpoint'])
    snap = arm['records'][-1]
    assert snap['step'] == step
    for k in probe:
        result = te.evaluate(net, probe[k])
        assert snap[k] == result[0]
        expected = torch.load(folder/f'{name}-B{step}.pt', weights_only=True, map_location='cpu')
        assert torch.equal(expected[k], result[3].cpu())
    assert arm['mixed'] == pp.mixed_scores(net, original)
    print('Verified', name, step, flush=True)


def run(a):
    te.configure()
    verify = a.action == 'verify'
    data, probe, hashes = te.read_data('cuda')
    parent = pp.load_parent(a.source,'cuda')
    old = json.loads((a.small/'summary.json').read_text())
    assert old['selected'] is None
    assert old['parent'] == te.model_hash(parent) and old['data'] == hashes
    assert old['arms'][0] == json.loads((a.ref/'summary.json').read_text())['arms'][0]
    full = old['arms'][0]
    small = min((x for x in old['arms'][1:] if x['decision']['within_budget']),
                key=lambda x:x['records'][-1]['B']['bpb'])
    assert small['name'] == 'Rank11' and full['name'] == 'Full'
    order = batches(len(data['B']))
    assert te.digest(order[:2048].numpy().tobytes()) == old['stream']
    digest = te.digest(order.numpy().tobytes())
    order = order.cuda()
    original = pp.original_scores(parent)
    a.out.mkdir(exist_ok=True, parents=True)
    prefix = dict(parent=old['parent'], parent_n=old['parent_n'], data=hashes,
                  script={Path(path).name:te.digest(Path(path).read_bytes())
                          for path in (__file__, pp.__file__, pp.paths.__file__, te.__file__)},
                  order=digest, seed=old['seed'], torch=str(torch.__version__),
                  device=torch.cuda.get_device_name())
    old_arms = [full, small]
    if (a.out/'summary.json').exists():
        report = json.loads((a.out/'summary.json').read_text())
        assert all(prefix[k] == report[k] for k in prefix)
    else:
        assert not verify
        report = {**prefix, 'initial':old_arms, 'points':[]}
    assert report['initial'] == old_arms
    for index, (start, stop) in enumerate(zip(STEPS, STEPS[1:])):
        folder = a.out/str(stop)
        before = [a.ref,a.small] if start == 2048 else [a.out/str(start)]*2
        gap = old_arms[1]['decision']['probe_gap']
        if index < len(report['points']):
            point = report['points'][index]
            assert point['step'] == stop and point['parent_n'] == old['parent_n']
            if verify:
                assert [x['name'] for x in point['arms']] == ['Full',small['name']]
                for arm in point['arms']:
                    evaluate(folder, parent, arm, stop, probe, original)
        else:
            assert not verify
            folder.mkdir(exist_ok=True)
            point = dict(step=stop, parent_n=old['parent_n'], arms=[])
            for src, arm in zip(before, old_arms, strict=True):
                net, opt = unpack_file(src/(arm['name']+'.pt'), parent, arm.get('tied',False),
                                       start, arm['endpoint'])
                current = extend(net, opt, parent, arm, start, stop, order, data['B'],
                                 probe, original, folder)
                assert te.model_hash(parent) == old['parent']
                point['arms'].append(current)
            report['points'].append(point)
        point['choice'] = pp.decision(point)
        old_arms = point['arms']
        now = old_arms[1]['decision']['probe_gap']
        point['stop'] = stop_reason(stop, gap, point['choice'], now)
        print(stop, 'story gap', now, point['stop'], flush=True)
        if not verify:
            te.save_json(a.out, report)
        if point['stop']:
            assert index+1 == len(report['points'])
            break
    if verify:
        assert report == json.loads((a.out/'summary.json').read_text())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['run','verify','page'])
    for key in ('source','small','ref','out'):
        p.add_argument('--'+key, type=Path, required=True)
    args = p.parse_args()
    if args.action == 'page':
        from continue_page import render
        render(args.out)
    else:
        run(args)
