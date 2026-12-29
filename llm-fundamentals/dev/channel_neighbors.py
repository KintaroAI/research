"""F172. Reuse F171's qualified graphs on two starts and three narrower controls."""
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import channel_latency as prev
from crossed_graph import write, digest
from normalized_cost import device

SPEC = Path(__file__).resolve().parents[1]/'tasks/00160-channel-neighbors.json'
SEEDS = (1461,1462)
ARMS = ('Dense512','Dense768','Dense1024','Cycle256x2048')
ORDER = [f'{a}-{s}' for s in SEEDS for a in ARMS]
read = prev.read


def identity(paths):
    out,cache,full,compact,familiar,groups,last,earlier = paths
    ident,_ = prev.identity(paths[:-1])
    prior = read(earlier/'verified.json')
    assert prior['setup'] == digest(earlier/'setup.json')
    assert prior['timing'] == digest(earlier/'timing.json')
    prev.admitted(read(earlier/'setup.json'),ident)
    assert digest(SPEC.with_suffix('.md')) == read(SPEC)['plan_sha256']
    slots = dict(prev.transfer.names.records(full,compact,2048))
    slots.update(dict(prev.transfer.records((last,cache,full,compact,familiar,groups))))
    familiar_scores = read(familiar/'verified.json')['widths']['2048']['fits']
    previous_scores = read(last/'verified.json')['fits']
    hashes = {}
    for label in ORDER:
        arm,width,file,sha = slots[label]
        old = previous_scores if arm == 'Cycle256' else familiar_scores
        assert old[label]['sha'] == digest(file) == sha
        assert width == (2048 if arm == 'Cycle256' else int(label.split('-')[0][5:]))
        hashes[label] = sha
    return dict(earlier=digest(earlier/'verified.json'), driver=digest(Path(__file__)),
                spec_sha256=digest(SPEC), checkpoints=hashes, device=ident['device'],
                inputs=ident['inputs'], torch=torch.__version__),slots


def observe(trials):
    assert set(trials) == set(ORDER)
    with patch.object(prev,'ORDER',ORDER):
        records = prev.observations(trials)
    for obs in records:
        obs['count'] = {7:8,14:16,28:32}[obs['count']]
    return records


def admitted(info,ident):
    assert all(info[k] == v for k,v in ident.items())
    assert info['observations'] == observe(info['trials'])
    spec = read(SPEC)
    for obs,rule in zip(info['observations'],spec['input']+spec['control']+spec['measurement'],strict=True):
        assert all(obs[k] == rule[k] for k in ('metric','group'))
        assert obs['count'] >= rule['min_count']
        v,lim = obs['value'],rule['limit']
        assert {'==':v==lim,'<=':v<=lim,'>':v>lim}[rule['op']]


def comparison(rounds):
    pairs = []
    for seed in SEEDS:
        entry = dict(seed=seed)
        for op in prev.OPS:
            ratios = [median(r['times'][f'Dense768-{seed}'][op])/
                      median(r['times'][f'Cycle256x2048-{seed}'][op]) for r in rounds]
            entry[op] = median(ratios)
            if op == 'decode':
                entry.update(wins=sum(t>1 for t in ratios),losses=sum(t<1 for t in ratios))
        pairs.append(entry)
    decision = 'unresolved'
    if all(p['decode'] >= 1.1 and p['wins'] >= 7 for p in pairs):
        decision = 'faster'
    if all(p['decode'] <= 1/1.1 and p['losses'] >= 7 for p in pairs):
        decision = 'slower'
    return dict(decision=decision,pairs=pairs)


def reader(slot):
    arm,width,path,sha = slot
    if arm != 'Dense':
        return prev.load_model(slot)
    model = prev.transfer.channel_budget.Dense(width)
    assert digest(path) == sha
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return model.eval().cuda()


@torch.inference_mode()
def main(paths,mode):
    out,cache = paths[:2]
    out.mkdir(exist_ok=True,parents=True)
    ident,slots = identity(paths)
    assert ident['device'] == device(ident['device']['name'])
    setup = out/'setup.json'
    if mode == 'run':
        admitted(read(setup),ident)
        assert not (out/'timing.json').exists()
    else:
        assert mode == 'preflight' and not setup.exists()
    x = prev.rows(cache)
    trials,runners = {},{}
    for name in ORDER:
        slot = slots[name]
        model = reader(slot)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            original = prev.reference(model,x)
            runners[name] = prev.Runner(model,x)
            trials[name] = runners[name].qualify(slot[1],x,original)
        print(name,trials[name])
    info = dict(**ident,trials=trials,observations=observe(trials))
    print(info['observations'])
    if mode == 'preflight':
        write(setup,info)
    admitted(info,ident)
    if mode == 'run':
        with patch.object(prev,'ORDER',ORDER), patch.object(prev,'analyze',comparison):
            result = prev.benchmark(runners)
        result.update(setup=digest(setup),device=ident['device'],checks=trials)
        write(out/'timing.json',result)
        print(result['summary'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python with assertions')
    main(tuple(map(Path,sys.argv[2:])),sys.argv[1])
