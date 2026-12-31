"""F500. Retokenize the single-newline wording and prove no other text changed."""
import numpy as np
from tokenizers import Tokenizer

from storytime_panel import N, select

eq = np.testing.assert_array_equal


def separators(row, q):
    """Ignore blank lines inside the book. Preserve each book byte for byte."""
    starts = np.flatnonzero((row[:q] == 198) & (row[1:q+1] == 198))
    assert len(starts) >= 2
    assert starts[0] == 139 and starts[-1] > starts[0]+2
    return starts[[0, -1]]


def change(row, q, ids, tok):
    left, right = separators(row, q)
    visible = tok.decode(row[:q+1].tolist())
    assert tok.decode([198]) == '\n'
    start, _, text = visible.partition('\n\n')
    book, _, end = text.rpartition('\n\n')
    revised = '\n'.join([start, book, end])
    assert book and book == tok.decode(row[left+2:right].tolist())
    result = np.pad(np.delete(row, [left, right]), (0, 2))
    eq(result[:q-1], tok.encode(revised).ids)
    eq(row[:118], result[:118])
    for token in ids:
        answer = revised+tok.decode([int(token)])+'!"'
        full = tok.encode(answer).ids
        assert tok.decode(full) == answer
        eq(full[:q-1], result[:q-1])
        assert full[q-1] == token
    return result


def select_again(args, archive):
    old_stats, old = select(*args[:5])
    tok = Tokenizer.from_file(str(args[0]/'tokenizer.json'))
    new = {}
    for name, panel in old.items():
        for field, value in panel.items():
            eq(value, archive[name+field])
        x = panel['text']
        rows = np.empty_like(x)
        for i in range(N):
            for v in range(2):
                rows[i, v] = change(x[i, v], panel['q'][i], panel['labels'][i], tok)
        q = panel['q']-2
        cue = panel['cue']-(2 if name == 'Near' else 0)
        for i in range(N):
            edited = np.flatnonzero(rows[i, 0] != rows[i, 1])
            eq(edited, [cue[i]] if name != 'Blind' else [])
            if name != 'Blind':
                eq(rows[i, :, cue[i]], panel['labels'][i])
                assert (q[i]//128-cue[i]//128 > 4) == (name == 'Long')
            hits = np.isin(rows[i, :, :q[i]+1], panel['labels'][i])
            assert (hits.sum(1) == int(name != 'Blind')).all()
        new[name] = dict(panel, text=rows, q=q, cue=cue)
    assert new['Long']['q'].min() == 640 and new['Long']['q'].max() == 918
    return old_stats, old, new
