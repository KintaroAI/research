"""Standalone causal attention replay. Requires Python and NumPy, no model.

Use --help for the matrix exporter. A selector returns remote cells
(start, width) for exact positions (width=1) or dyadic summary groups.
All positions are zero-based. Query t sees self, i.e. a prefix of t+1.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np


METHODS = ('Full', 'Local', 'Recent', 'Mean', 'Tree', 'Time8', 'Lag')
FIELDS = ('tv', 'remote_mass', 'peak', 'error2', 'norm2', 'rrmse', 'local_reads',
          'exact_reads', 'summaries', 'probes', 'probe_tokens', 'elapsed_us')


def load_head(pack, case, layer, head):
    """Memory-map just one head, with human-facing one-based indices."""
    pack = Path(pack)
    info = json.loads((pack/'manifest.json').read_text())
    if info['version'] != 1 or case not in info['cases']:
        raise ValueError('unknown case or capture format')
    z = np.load(pack/f'{case}-qkv.npy', mmap_mode='r', allow_pickle=False)
    text = np.load(pack/f'{case}-text.npy', mmap_mode='r', allow_pickle=False)
    if not 1 <= layer <= len(z) or not 1 <= head <= z.shape[1]:
        raise ValueError('layer and head are one-based')
    if z.shape[2:4] != (len(text), 3):
        raise ValueError('expected QKV per input position')
    return z[layer-1, head-1], text


def _indices(a):
    a = np.asarray(a)
    if a.size and a.dtype.kind not in 'iu':
        raise ValueError('expected integer positions')
    return a.astype(np.int64, copy=False)


class Prefix:
    """Streaming mean KV tree. Fixed leaf granularity one, no future data loaded.

    A node of width w at offset i*w lives at index capacity//w+i.
    Completed levels are updated incrementally. The benchmark reuses
    this immutable prefix across selectors, with per-selector accounting.
    """
    def __init__(self, capacity, width):
        if capacity <= 0 or width <= 0:
            raise ValueError('invalid size')
        self.capacity = 1 << (int(capacity)-1).bit_length()
        self.tree = np.zeros((2*self.capacity, 2, width), dtype=np.float64)
        self.length = 0

    def extend(self, kv):
        kv = np.asarray(kv)
        if kv.ndim != 3 or kv.shape[1:] != self.tree.shape[1:]:
            raise ValueError('supply [time, 2, width]')
        start, stop = self.length, self.length+len(kv)
        if stop > self.capacity:
            raise ValueError('prefix capacity exhausted')
        n = self.capacity
        self.tree[n+start:n+stop] = kv
        while n > 1 and stop//2 > start//2:
            n, start, stop = n//2, start//2, stop//2
            a, b = n+start, n+stop
            self.tree[a:b] = (self.tree[2*a:2*b:2]+self.tree[2*a+1:2*b:2])*.5
        self.length += len(kv)

    def positions(self, starts, widths):
        x, w = np.broadcast_arrays(_indices(starts), _indices(widths))
        if np.any((w <= 0) | (w > self.length) | ((w & (w-1)) != 0)):
            raise ValueError('require positive power-of-two widths inside the prefix')
        if np.any((x < 0) | (x > self.length-w) | (x % w != 0)):
            raise ValueError('unaligned or incomplete node')
        return self.capacity//w+x//w


class Memory:
    """The selector receives only this view, the new query and its leaf budget.

    Call keys() for indexing, return cells for the final payload. Methods
    are trusted Python functions. Accounting covers calls through this API.
    """
    def __init__(self, prefix, block=128, leaf=32):
        if block < 1 or leaf < 1 or leaf & (leaf-1) or block % leaf:
            raise ValueError('leaf must divide block and be a power of two')
        self._prefix = prefix
        self.length = prefix.length
        self.leaf = leaf
        self.block = block
        self.cut = max(0, (self.length-1)//block-1)*block
        self.probes = self.probe_tokens = 0

    def keys(self, starts, widths=1):
        """Read exact keys or aligned group means. Counts every key requested."""
        indices = self._prefix.positions(starts, widths)
        self.probes += indices.size
        self.probe_tokens += int(np.count_nonzero(np.broadcast_to(widths, indices.shape) == 1))
        return self._prefix.tree[indices, 0].copy()


def leaves(ids, width):
    """Expand selected leaf numbers into individual positions."""
    return [(int(i)*width+j, 1) for i in ids for j in range(width)]


def descent(q, mem, beam, *, recent=False, parts=1):
    """Rank complete children only. Keep each rejected sibling exactly once."""
    leaf = mem.leaf
    if parts < 0 or parts > leaf or (parts & (parts-1)):
        raise ValueError('invalid grouping')
    kept, dropped = [], []
    for level in reversed(range((mem.cut//leaf).bit_length())):
        width = leaf << level
        count = mem.cut//width
        ids = [j for i in kept for j in (i*2, i*2+1)]
        if count % 2:
            ids.append(count-1)
        ids.sort()
        if recent:
            ids.reverse()
        elif len(ids) > beam:
            scores = mem.keys(np.asarray(ids)*width, width) @ q
            ids = [ids[i] for i in np.argsort(-scores, kind='stable')]
        kept = ids[:beam]
        if parts:
            sub = width//parts
            dropped.extend((i*width+j*sub, sub) for i in ids[beam:] for j in range(parts))
    return leaves(kept, leaf)+dropped


def policy(name, query, mem, beam):
    if callable(name):
        return name(query, mem, beam)
    if name == 'Full':
        return np.column_stack([np.arange(mem.cut), np.ones(mem.cut, dtype=np.int64)])
    if name == 'Local':
        return []
    if name in ('Recent', 'Tree', 'Mean', 'Lag', 'Time8'):
        return descent(query, mem, beam, recent=(name == 'Recent'),
                       parts={'Time8': 8, 'Mean': 0}.get(name, 1))
    raise ValueError(f'unknown selector {name}')


def attend(query, mem, cells, beam, *, unbounded=False):
    """Compute the candidate output from individual symbols and summary votes.

    The selection may omit parts of history. No overlap or future reads.
    Only the evaluator later expands summary votes into a dense row.
    """
    custom = None
    if isinstance(cells, dict):
        # A selector may also estimate remote log masses directly.
        # Include any group-size correction in those logits.
        custom = np.asarray(cells['logits'], dtype=np.float64)
        cells = cells['cells']
    cells = _indices(cells if isinstance(cells, np.ndarray) else list(cells))
    if cells.size == 0:
        cells = np.empty((0, 2), dtype=np.int64)
    if cells.ndim != 2 or cells.shape[1] != 2:
        raise ValueError('expected a list of (start, width) pairs')
    x, w = cells.T
    index = mem._prefix
    ids = index.positions(x, w)
    if (x > mem.cut-w).any():
        raise ValueError('selection must be remote, local keys are automatic')
    order = np.argsort(x)
    if (x[order[:-1]]+w[order[:-1]] > x[order[1:]]).any():
        raise ValueError('overlapping reads')
    n = int(np.count_nonzero(w == 1))
    if not unbounded and n > beam*mem.leaf:
        raise ValueError('exceeded exact remote budget')
    local = np.arange(mem.cut, mem.length)
    positions = np.concatenate([x, local])
    sizes = np.concatenate([w, np.ones_like(local)])
    kv = index.tree[np.concatenate([ids, local+index.capacity])]
    logits = (kv[:, 0] @ query)/np.sqrt(query.size) + np.log(sizes)
    if custom is not None:
        if custom.shape != (len(cells),) or not np.isfinite(custom).all():
            raise ValueError('provide one finite log mass per remote cell')
        logits[:len(cells)] = custom
    prob = np.exp(logits-logits.max())
    prob /= prob.sum()
    y = prob @ kv[:, 1]
    return y, positions, sizes, prob, n, len(x)-n


def expand(length, positions, sizes, prob):
    """For evaluation only. Distribute a summary's weight uniformly over its span."""
    p = np.zeros(length, dtype=np.float64)
    exact = sizes == 1
    p[positions[exact]] = prob[exact]
    for i, n, mass in zip(positions[~exact], sizes[~exact], prob[~exact]):
        p[i:i+n] = mass/n
    return p


def dense(q, kv):
    """Exhaustive FP64 reference for one position."""
    logits = (kv[:, 0] @ q) / np.sqrt(q.size)
    p = np.exp(logits-logits.max())
    p /= p.sum()
    return p, p @ kv[:, 1]


def rows(qkv, positions, methods=METHODS, *, beam=4, block=128, leaf=32):
    """Yield one evaluated query at a time, keeping reference work out of selection.

    methods is a sequence of built-in names or a dict of name -> selector.
    Only completed K,V entries are appended. No saved model answers are used.
    """
    qkv, pos = np.asarray(qkv), _indices(positions)
    if qkv.ndim != 3 or qkv.shape[1] != 3 or beam <= 0:
        raise ValueError('expected [time, 3, width] and a positive beam')
    if pos.ndim != 1 or not len(pos) or min(pos) < 0 or max(pos) >= len(qkv) or (np.diff(pos) <= 0).any():
        raise ValueError('supply increasing unique query positions in range')
    methods = methods if isinstance(methods, dict) else {m: m for m in methods}
    if not methods:
        raise ValueError('no methods')
    prefix = Prefix(len(qkv), qkv.shape[-1])
    for t in pos.tolist():
        start = time.perf_counter_ns()
        prefix.extend(qkv[prefix.length:t+1, 1:])
        build_us = (time.perf_counter_ns()-start)/1e3
        query = np.array(qkv[t, 0], dtype=np.float64, copy=True)
        candidate = {}
        for name, selector in methods.items():
            mem = Memory(prefix, block, leaf)
            q = np.array(qkv[max(0, t-1), 0], dtype=np.float64) if selector == 'Lag' else query.copy()
            q.flags.writeable = False
            begin = time.perf_counter_ns()
            cells = policy(selector, q, mem, beam)
            compact = attend(q, mem, cells, beam, unbounded=(selector == 'Full'))
            elapsed = (time.perf_counter_ns()-begin)/1e3
            candidate[name] = (mem, compact, elapsed)
        target, answer = dense(query, prefix.tree[prefix.capacity:prefix.capacity+t+1])
        result = {}
        for name, (view, (y, ix, width, votes, exact, summaries), elapsed) in candidate.items():
            p = expand(t+1, ix, width, votes)
            if not np.isfinite(y).all() or abs(p.sum()-1) > 1e-10 or p.min() < 0:
                raise ValueError('invalid probability row or nonfinite output')
            exact_ix = ix[(width == 1) & (ix < view.cut)]
            if view.cut:
                mass = target[:view.cut].reshape(-1, leaf).sum(-1)
                coverage = float(target[exact_ix].sum()/mass.sum())
                peak = float(np.any(exact_ix//leaf == mass.argmax()))
            else:
                coverage = peak = np.nan
            err = float(np.square(y-answer).sum())
            norm = float(answer @ answer)
            result[name] = dict(tv=float(np.abs(target-p).sum()*.5), remote_mass=coverage,
                peak=peak, error2=err, norm2=norm, rrmse=float(np.sqrt(err/max(norm, 1e-30))),
                local_reads=view.length-view.cut, exact_reads=exact, summaries=summaries,
                probes=view.probes, probe_tokens=view.probe_tokens, elapsed_us=elapsed,
                weights=p, output=y, exact=exact_ix)
        yield t, result, build_us


def evaluate(qkv, positions, methods=METHODS, **kwargs):
    """Materialize requested rows only. Use rows() to stream large matrices."""
    result = {}
    for i, (t, row, _) in enumerate(rows(qkv, positions, methods, **kwargs)):
        for name, rec in row.items():
            if i == 0:
                n = len(positions)
                result[name] = dict(weights=np.zeros((n, len(qkv))), output=np.empty((n, qkv.shape[-1])),
                                    **{k: np.empty(n) for k in FIELDS})
            target = result[name]
            target['weights'][i, :t+1] = rec['weights']
            target['output'][i] = rec['output']
            for key in FIELDS:
                target[key][i] = rec[key]
    return result


def parse_positions(value, length):
    if value == 'all':
        return list(range(length))
    if ':' in value:
        return list(range(*slice(*(int(v) if v else None for v in value.split(':'))).indices(length)))
    return [int(v) for v in value.split(',')]


def plugin(path):
    spec = importlib.util.spec_from_file_location('replay_plugin', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pack', type=Path, help='capture directory or a standalone [time, 3, width] .npy file')
    parser.add_argument('--case', default='report-1461')
    parser.add_argument('--layer', type=int, default=2)
    parser.add_argument('--head', type=int, default=1)
    parser.add_argument('--positions', default='-1:', help='zero-based list, start:stop:step or all')
    parser.add_argument('--methods', default='Full,Recent,Tree,Time8')
    parser.add_argument('--beam', type=int, default=4)
    parser.add_argument('--plugin', type=Path, help='trusted local Python file defining select(q, memory, beam)')
    parser.add_argument('--out', type=Path, help='optional destination for .npy matrices, outputs and metadata')
    args = parser.parse_args()
    if args.pack.is_file():
        qkv = np.load(args.pack, mmap_mode='r', allow_pickle=False)
    else:
        qkv, _ = load_head(args.pack, args.case, args.layer, args.head)
    pos = parse_positions(args.positions, len(qkv))
    methods = {name: name for name in args.methods.split(',')}
    if set(methods)-set(METHODS):
        parser.error(f'choose from {METHODS}')
    if args.plugin:
        methods['Plugin'] = plugin(args.plugin)
    out, files = args.out, {}
    if out:
        out.mkdir(parents=True, exist_ok=True)
        for name in methods:
            files[name] = np.lib.format.open_memmap(out/(name+'.npy'), mode='w+', dtype='f4',
                                                    shape=(len(pos), len(qkv)))
    records = {m: [] for m in methods}
    answers = {m: [] for m in methods}
    for i, (t, row, _) in enumerate(rows(qkv, pos, methods, beam=args.beam)):
        for name, cell in row.items():
            if out:
                files[name][i, :t+1] = cell['weights']
                files[name][i, t+1:] = 0
            records[name].append([cell[k] for k in FIELDS])
            answers[name].append(cell['output'])
    print('Method        TV       rel RMS   remote mass  exact old  summaries  index reads')
    for name, values in records.items():
        a = np.array(values)
        tv, _, _, err, norm, _, _, exact, summaries, probes = a.mean(0)[:10]
        eligible = a[:, 1][np.isfinite(a[:, 1])]
        cov = f'{eligible.mean():.4f}' if eligible.size else 'n/a'
        print(f'{name:12}  {tv:.5f}  {np.sqrt(err/max(norm,1e-30)):.5f}   {cov:>9}  '
              f'{exact:9.2f}  {summaries:9.2f}  {probes:11.2f}')
    if out:
        np.savez(out/'metrics.npz', **{m: np.asarray(r) for m, r in records.items()})
        np.savez(out/'outputs.npz', **{m: np.asarray(r) for m, r in answers.items()})
        meta = dict(case=args.case, layer=args.layer, head=args.head, beam=args.beam,
                    positions=pos, fields=FIELDS, methods=list(methods))
        (out/'index.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
