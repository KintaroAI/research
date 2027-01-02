"""F674. Boundary diagnostics on reserved actor pairs, separate from confirmation."""
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from . import panel


TEMPLATES = (
    'Then {a} gave {b} a big {o}.',
    '{b} was handed the {o} by {a}.',
    'The {o} went from {a} to {b}.',
    'The {o} came to {b} from {a}.',
)


def vocabulary(tok):
    pieces = json.loads((Path(tok) / 'pieces.json').read_text())
    lookup = {bytes.fromhex(s): i for i, s in enumerate(pieces)}
    words = {w: lookup[(' ' + w).encode()] for w in ('The', 'went', 'came', 'big')}
    assert set(words.values()).isdisjoint(panel.vocab(tok).values())
    return words


def _render(tok):
    pieces = panel.vocab(tok) | vocabulary(tok)
    texts, labels, templates = [], [], []
    for i, j in panel.pairs('confirm'):
        for o, obj in enumerate(panel.OBJECTS):
            for t, pattern in enumerate(TEMPLATES):
                for a, b in ((i, j), (j, i)):
                    texts.append(' ' + pattern.format(a=panel.NAMES[a], b=panel.NAMES[b], o=obj))
                    templates.append(t)
                    labels.append((a, o, b))
    tokenizer = Tokenizer.from_file(str(Path(tok) / 'tokenizer.json'))
    raw = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
    x = np.array([row.ids for row in raw], dtype=np.int64)
    assert x.shape == (5120, 8)
    assert all([pieces[w] for w in text.replace('.', ' .').split()] == row.tolist()
               for text, row in zip(texts, x, strict=True))
    return dict(x=x, y=np.array(labels), template=np.array(templates))


def _two(x, y, template, tok):
    # Rotate both actors on the same ring, retaining pair distance. A one-place
    # rotation cannot reuse either actor for a pair at distance 14 or greater.
    y2 = (y + 1) % [len(panel.NAMES), len(panel.OBJECTS), len(panel.NAMES)]
    assert not (y[:, (0, 2), None] == y2[:, None, (0, 2)]).any()
    assert (y[:, 1] != y2[:, 1]).all()
    assert set(map(tuple, np.sort(y2[:, (0, 2)], axis=1))) == set(panel.pairs('confirm'))
    w = panel.vocab(tok)
    names = np.array([w[n] for n in panel.NAMES])
    items = np.array([w[o] for o in panel.OBJECTS])
    second = panel._render(panel.TEMPLATES, (template + 3) % 8, w,
                           a=names[y2[:, 0]], b=names[y2[:, 2]], o=items[y2[:, 1]])
    assert np.array_equal(panel.parse(second, tok), y2)
    dual = x.copy()
    dual[:, 40:48] = second
    swap = dual.copy()
    swap[:, 24:32], swap[:, 40:48] = second, x[:, 24:32]
    return dict(dual=dict(x=dual, y=y, y2=y2), dual_swap=dict(x=swap, y=y2, y2=y))


def _long(x, tok):
    # Nest the longer passages, keeping the same background for all 16
    # transfer variants of a given pair and object.
    w = panel.vocab(tok)
    rng = np.random.default_rng([674, 256])
    n = (len(x) // 16) * 24
    extension = panel._render(panel.FILLERS, rng.integers(len(panel.FILLERS), size=n), w,
                              a=rng.choice([w[name] for name in panel.NAMES], n),
                              o=rng.choice([w[obj] for obj in panel.OBJECTS], n))
    return np.concatenate((x, extension.reshape(-1, 192).repeat(16, axis=0)), axis=1)


def build(confirmation, tok):
    panel64 = confirmation[64]
    keep = panel64['pos'] == 3
    x, y = panel64['x'][keep], panel64['y'][keep]
    assert x.shape == (10240, 64) and np.array_equal(panel.parse(x[:, 24:32], tok), y)
    out = {f'cut{i}': dict(x=np.roll(x, -i, axis=1), y=y) for i in range(8)}
    out.update(_two(x, y, panel64['template'][keep], tok))
    long = _long(x, tok)
    assert np.array_equal(panel.parse(long, tok), y)
    for k in (128, 256):
        out[f'length{k}'] = dict(x=np.ascontiguousarray(long[:, :k]), y=y)
    out['render'] = _render(tok)
    return out
