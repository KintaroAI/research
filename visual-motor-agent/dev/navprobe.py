"""Task 487. A static board-code probe and shared open maze utilities."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import mazecursor as game
from paired import probes
from pairedbase import initial, VISION
from paired_eval import boards
from priming_audit import require
from stream_live import save


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def present(out, number, title, subtitle, metrics, notes, examples):
    labels, images, captions, text = [], [], [], []
    for label, description, rows in examples:
        labels.append(dict(label=label, description=description))
        pics, names, lines = zip(*rows)
        images.append(pics)
        captions.append(names)
        text.append(lines)
    write(out/'presentation.json', dict(number=number, title=title, subtitle=subtitle,
                                        metrics=metrics, notes=notes, examples=labels))
    save(out/'presentation.npz', dict(images=np.asarray(images, np.uint8),
                                      captions=np.asarray(captions), text=np.asarray(text)))


def table(starts):
    states, ids, distances, transitions = [], [], [], []
    for i, (_, g, w) in enumerate(starts):
        dist = game.distances(g, w)
        free = [p for p, d in enumerate(dist) if d >= 0]
        idx = {p: len(states)+j for j, p in enumerate(free)}
        for p in free:
            ids.append(i)
            states.append((p, g, w))
            distances.append(dist[p])
            transitions.append([idx[game.move(p, a, w)] for a in range(4)])
    return {k: np.array(v, np.int64) for k, v in
            dict(starts=starts, states=states, maze=ids, truth=distances, next=transitions).items()}


def chunks(x, width=256):
    for i in range(0, len(x), width):
        yield x[i:i+width]


@torch.no_grad()
def encode(codec, states):
    """Repeat one board with neutral lights. No history, solver information or actions."""
    values = []
    for batch in chunks(states):
        x = torch.from_numpy(np.stack([game.frame(s) for s in batch])).to(next(codec.parameters()).device)
        values.append(codec.codes(x[:, None].expand(-1, 4, -1, -1))[:, 0].cpu().numpy())
    return np.concatenate(values)


@torch.no_grad()
def decode(codec, codes, slot=0):
    images = []
    for z in chunks(codes):
        x = torch.as_tensor(z, device=next(codec.parameters()).device)
        y = codec.paint(x[:, None])[:, slot]
        images.append((y*255).round().clamp(0, 255).byte().cpu().numpy())
    return np.concatenate(images)


def moves(data):
    pos, goal = data['states'][:, :2].T
    city = abs(pos//6-goal//6)+abs(pos%6-goal%6)
    dest, d = data['next'], data['truth']
    legal = dest != np.arange(len(pos))[:, None]
    good = d[dest] < d[:, None]
    choice = good.any(1) & (legal & ~good).any(1)
    change = city[dest]-city[:, None]
    groups = dict(choice=choice, far=choice & (d > 4),
                  detour=choice & (change < 0).any(1) & (~good | (change > 0)).all(1))
    return legal, good, city, groups


def ranks(values):
    return (values[:, None] > values).sum(1)+.5*(values[:, None] == values).sum(1)


def spearman(data, values):
    d = data['truth']
    means = []
    for i in range(len(data['starts'])):
        use = (data['maze'] == i) & (d > 0)
        a, b = ranks(d[use]), ranks(values[use])
        means.append(np.corrcoef(a, b)[0, 1] if b.std() else 0.)
    return float(np.mean(means))


def credit(legal, good, costs):
    allowed = np.where(legal, costs, np.inf)
    best = legal & (allowed == allowed.min(1, keepdims=True))
    return (best & good).sum(1)/best.sum(1).clip(min=1)


def compare(data, scores):
    legal, good, _, groups = moves(data)
    rates = {k: credit(legal, good, v[data['next']]) for k, v in scores.items()}
    rates['uniform'] = good.sum(1)/legal.sum(1).clip(min=1)
    return {k: dict(n=int(sel.sum()), **{name: float(v[sel].mean()) for name, v in rates.items()})
            for k, sel in groups.items()}


def metrics(data):
    z = data['codes'].reshape(len(data['states']), -1).astype(np.float64)
    g = z[data['truth'] == 0][data['maze']]
    _, _, city, _ = moves(data)
    return dict(l2=np.linalg.norm(z-g, axis=1),
                cosine=1-(z*g).sum(1)/(np.linalg.norm(z, axis=1)*np.linalg.norm(g, axis=1)),
                manhattan=city, oracle=data['truth'])


def gallery(out, data, scores, result, key, title, number, notes):
    legal, good, _, groups = moves(data)
    pos, dest, d = data['states'], data['next'], data['truth']
    rank = scores[key][dest]
    picked = np.where(legal, rank, np.inf).argmin(1)
    hits = good[np.arange(len(pos)), picked]
    selected = []
    for mask in (groups['detour'] & ~hits, groups['detour'] & hits, groups['far'] & ~hits,
                 groups['far'] & hits, groups['choice'] & ~groups['far']):
        ids = np.flatnonzero(mask)
        if ids.size:
            selected.append(int(ids[len(ids)//2]))
    examples = []
    for i in dict.fromkeys(selected):
        c, g, w = pos[i]
        label = f"Maze {data['maze'][i]+1} · cell {c+1}"
        desc = f"Shortest route length is {d[i]}. The lowest score among legal directions wins."
        rows = []
        for a, name in enumerate(('Up', 'Down', 'Left', 'Right')):
            j = dest[i, a]
            status = 'Blocked, excluded' if not legal[i, a] else 'Optimal' if good[i, a] else 'Detour'
            flag = ' · selected' if picked[i] == a else ''
            rows.append(([game.frame(pos[i]), game.frame(pos[j]), game.frame((g, g, w))],
                         ['Current board', f'{name} · Remaining {d[j]}', 'Goal board'],
                         f'{name} · {status}{flag} · {key} {rank[i, a]:.4f}'))
        examples.append((label, desc, rows))
    rates = result['groups']
    display = [[label, f"{rates[k][key]:.1%}"] for label, k in
               [('All choices', 'choice'), ('Over four moves away', 'far'), ('Required detours', 'detour')]]
    display.append(['Uniform on detours', f"{rates['detour']['uniform']:.1%}"])
    present(out, number, title, 'Optimal moves among legal neighbors on 288 open mazes', display, notes, examples)


def run(out, vision):
    out.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    codec, _ = initial(vision, 'cuda')
    data = table(probes()['starts'])
    data['codes'] = encode(codec, data['states'])
    data['repaint'] = decode(codec, data['codes'])
    save(out/'states.npz', data)
    scores = metrics(data)
    groups = compare(data, scores)
    a, b = groups['choice'], groups['detour']
    useful = a['l2'] > max(a['uniform'], a['manhattan']) and b['l2'] > b['uniform']
    correct = (boards(data['repaint']) == data['states']).all(1)
    report = dict(positions=len(correct), reconstructed=int(correct.sum()), groups=groups, useful=useful,
                  spearman={k: spearman(data, v) for k, v in scores.items()})
    require(groups['choice']['oracle'] == 1., 'Check transition labels')
    write(out/'config.json', dict(vision=VISION, torch=str(torch.__version__), slot=0))
    write(out/'summary.json', report)
    # Post-check the other three decoder outputs on the same saved codes.
    flags = [correct]+[(boards(decode(codec, data['codes'], s)) == data['states']).all(1)
                       for s in range(1, 4)]
    write(out/'slots.json', {k: np.stack(flags)[:, sel].sum(1).tolist()
                             for k, sel in [('on', data['truth'] == 0), ('off', data['truth'] != 0)]})
    gallery(out, data, scores, report, 'l2', 'Can a visual code point around a wall?', 472,
            ['Scores measure Euclidean distance from each candidate code to the goal code.',
             'The simulator supplies the real neighbors. No model action is executed.'])
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
