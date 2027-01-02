"""F668. One transfer per passage, crossed mention order and role direction."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from subword_events import OBJECTS, PEOPLE, PILOT_PEOPLE
from subword_return import TRAIN
from subword_role_panel import TEMPLATES


NAMES = PEOPLE + PILOT_PEOPLE + TRAIN
FILLERS = (
    'Then {a} looked at the little {o}.',
    'Later {a} found a little red {o}.',
    'One day {a} found a little {o}.',
    'Soon {a} sat by the little {o}.',
)
DISTANCES = {'train': range(1, 11), 'study': range(11, 14), 'confirm': range(14, 17)}
HELD = {8: (), 16: (), 32: (1,), 64: (2, 5)}


def pairs(split):
    """Unordered pairs in cyclic distance order, counting antipodal pairs once."""
    n = len(NAMES)
    return [tuple(sorted((i, (i + d) % n)))
            for d in DISTANCES[split]
            for i in range(n if d*2 < n else n//2)]


def _slots(template):
    return template.replace('.', ' .').split()


@lru_cache(maxsize=4)
def _validated_vocab(directory):
    pieces = json.loads((directory / 'pieces.json').read_text())
    lookup = {bytes.fromhex(s): i for i, s in enumerate(pieces)}
    literals = {w for t in TEMPLATES + FILLERS for w in _slots(t) if not w.startswith('{')}
    ids = {w: lookup[b'.' if w == '.' else (' ' + w).encode()]
           for w in [*NAMES, *OBJECTS, *sorted(literals)]}
    # Exercise every literal and every substitution in actual sentence context.
    tok = Tokenizer.from_file(str(directory / 'tokenizer.json'))
    for template in TEMPLATES + FILLERS:
        for i, name in enumerate(NAMES):
            text = template.format(a=name, b=NAMES[i-1], o=OBJECTS[i % len(OBJECTS)])
            expected = [ids[w] for w in _slots(text)]
            if len(expected) != 8 or tok.encode(' ' + text, add_special_tokens=False).ids != expected:
                raise ValueError(f'Unexpected F257 tokenization of {text}')
    return ids


def vocab(tokenizer_dir):
    return _validated_vocab(Path(tokenizer_dir)).copy()


def _render(templates, index, words, **values):
    """Render a vector of eight-piece clauses from prevalidated whole-word IDs."""
    x = np.empty((len(index), 8), dtype=np.int64)
    for i, template in enumerate(templates):
        rows = np.flatnonzero(index == i)
        for j, word in enumerate(_slots(template)):
            x[rows, j] = values[word[1:-1]][rows] if word.startswith('{') else words[word]
    return x


def rows(split, k, tokenizer_dir, seed=668):
    """Order by pair, object, leaf, family, template, then direction."""
    if k not in HELD:
        raise ValueError('Expected 8, 16, 32 or 64 subwords')
    positions = [i for i in range(k//8) if split != 'train' or i not in HELD[k]]
    actors = np.array(pairs(split), dtype=np.int64)
    width = 8 if split == 'train' else 16
    words = vocab(tokenizer_dir)
    names = np.array([words[n] for n in NAMES])
    objects = np.array([words[o] for o in OBJECTS])
    pi, oi, location = np.indices((len(actors), len(objects), len(positions))).reshape(3, -1)
    leaves = np.array(positions)[location]
    # Independent draws from the full vocabularies allow incidental coincidences.
    # Excluding the correct names or object would leak information by elimination.
    rng = np.random.default_rng([seed, k, min(DISTANCES[split])])
    n = len(leaves) * (k//8)
    background = _render(FILLERS, rng.integers(len(FILLERS), size=n), words,
                         a=rng.choice(names, n), o=rng.choice(objects, n))
    x = background.reshape(-1, k).repeat(width, axis=0)
    pos = leaves.repeat(width)
    pair = actors[pi].repeat(width, axis=0)
    row = np.arange(len(x))
    template = (row % width) // 2
    flip = row % 2
    y = np.stack([pair[row, flip], oi.repeat(width), pair[row, 1-flip]], axis=1)
    x.reshape(len(x), -1, 8)[row, pos] = _render(
        TEMPLATES, template, words, a=names[y[:, 0]], o=objects[y[:, 1]], b=names[y[:, 2]])
    return dict(x=x, y=y, pair=pair, family=template//2, pos=pos, template=template, flip=flip)


def parse(ids, tokenizer_dir):
    """Find exactly one valid transfer by grammar alone. Ignore non-transfer leaves."""
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.shape[1] == 0 or ids.shape[1] % 8 or ids.dtype.kind not in 'iu':
        raise ValueError('Expected integer IDs in complete eight-piece leaves')
    w = vocab(tokenizer_dir)
    x = ids.reshape(-1, 8)
    # Encode lexical categories separately from the renderer and template list.
    names = np.full(max(w.values())+2, -1, dtype=np.int64)
    objects = np.full_like(names, -1)
    names[[w[name] for name in NAMES]] = np.arange(len(NAMES))
    objects[[w[obj] for obj in OBJECTS]] = np.arange(len(OBJECTS))
    t, a, verb, det, obj, prep, b, dot = x.T
    then = t == w['Then']
    forward = np.isin(verb, [w['gave'], w['handed'], w['sent']]) & (prep == w['to'])
    inverse = np.isin(verb, [w['got'], w['received'], w['took']]) & (prep == w['from'])
    regular = then & (forward | inverse) & (det == w['the'])
    double = then & (verb == w['gave']) & (obj == w['the']) & (b == w['again'])
    passive = (a == w['was']) & (verb == w['given']) & (det == w['the']) & (prep == w['by'])

    # Invalid or out-of-vocabulary IDs map to the final sentinel.
    def category(table, token):
        return table[np.where((token >= 0) & (token < len(table)), token, -1).astype(np.int64)]

    giver = category(names, np.where(passive | inverse, b, a))
    item = category(objects, np.where(double, prep, obj))
    recipient = category(names, np.select([passive, double, inverse], [t, det, a], default=b))
    valid = ((regular | double | passive) & (dot == w['.']) & (giver != recipient)
             & (giver >= 0) & (recipient >= 0) & (item >= 0))
    leaves = ids.shape[1] // 8
    selected = np.flatnonzero(valid)
    unique = valid.reshape(len(ids), leaves).sum(axis=1) == 1
    selected = selected[unique[selected // leaves]]
    y = np.full((len(ids), 3), -1, dtype=np.int64)
    y[selected // leaves] = np.stack((giver[selected], item[selected], recipient[selected]), axis=1)
    return y
