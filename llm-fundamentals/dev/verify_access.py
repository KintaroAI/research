"""Independent F100 CPU replay of saved target losses. No model execution."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch

from verify_early_branch import close, forecast, losses, require


F98_MANIFEST = '00e71e04eb71ef6a4245a6ffa1b0455d6b51466ee2af1125470025bd5706dcac'
F99_SUMMARY = 'e15261c0d961dc489e970f59d033188d8ae791a030623d844f0b411ec80f2aa3'
CUTS = (8, 32, 64, 128)
PHASES = (0, 8, 16, 24)
MODES = ('fixed', 'adapt', 'full')
LIMIT = .03
START = (.25, .5, .25)
TRANSITION = np.array([[510, 1, 1], [1, 510, 1], [1, 1, 510]]) / 512
# Diffusion replaces 1/32 of every row of the ordinary Markov kernel.
DIFFUSE = (31 * TRANSITION + START) / 32


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(bits, prior, votes=None, matrix=TRANSITION):
    """Explicit state transitions. In A the sibling is first and the backup last."""
    (aa, ab, ac), (ba, bb, bc), (ca, cb, cc) = matrix.tolist()
    p, q = map(float, prior[:2])
    r = float(prior[2]) if len(prior) == 3 else 0.
    if votes is None:
        votes = np.ones(len(bits), bool)
    costs = np.empty(len(bits))
    for i, ((u, v, w), active) in enumerate(zip(np.exp2(-bits).tolist(), votes.tolist(), strict=True)):
        if active:
            if not r:
                p = r = p / 2
            x, y, z = u*p, v*q, w*r
            total = x+y+z
            p = (x*aa + y*ba + z*ca) / total
            q = (x*ab + y*bb + z*cb) / total
            r = (x*ac + y*bc + z*cc) / total
        else:
            x, y = u*(p+r), v*q
            total = x+y
            p, q, r = (255*x+y)/(256*total), (x+255*y)/(256*total), 0.
        costs[i] = -math.log2(total)
    require(np.isfinite(costs).all() and abs(p+q+r-1) < 1e-12, 'Invalid forecast')
    return costs, (p, q, r)


def visits(record, key, costs):
    require(costs.shape == (32, 128), 'Wrong number or length of alternative visits')
    close(record[key], [costs[:, :t].mean() for t in CUTS], key + ' cumulative losses')
    each = costs.mean(1)
    close(record[key + '_each'], each, key + ' individual visits')
    return each


def schedule(policy, offset, backup, never):
    """A probe can first affect the vote at its exclusive right endpoint."""
    n = len(backup)
    require(n % 32 == 0, 'Incomplete block')
    t = np.arange(n) - offset
    probe = np.zeros(n, bool)
    starts = np.empty(0, int)
    if policy == 'check':
        probe = (t >= 0) & (t % 32 < 8)
        gains = (never[probe] - backup[probe]).reshape(-1, 8).mean(1)
        enabled = gains > LIMIT
        starts = np.arange(offset + 8, n + 1, 32)[enabled]
        vote = np.r_[np.zeros(offset + 8, bool), np.repeat(enabled, 32)][:n]
    elif policy == 'clock':
        vote = (t >= 0) & (t % 32 < 16)
    else:
        require(policy in ('always', 'never'), 'Unexpected arm')
        vote = np.full(n, policy == 'always')
    return vote, probe, starts


def check_arm(policy, offset, record, trace, start, raw, never, returns, prior, parent):
    mask, probe, starts = schedule(policy, offset, raw[:, 2], never)
    paid = mask | probe
    routed, end = replay(raw, prior, mask)
    np.testing.assert_array_equal(mask, np.repeat(trace['active'], 8))
    np.testing.assert_array_equal(probe, np.repeat(trace['check'], 8))
    close(routed, trace['cost'], 'Stream costs')
    close(end, np.array(record['prior'])[[parent, 1-parent, 2]], 'Return weights')
    pending = bool(len(starts) and starts[-1] > len(raw)-32)
    require(pending == record['pending'], 'Pending Check decision')
    close(record['online'], routed[start:].mean(), 'H online')
    windows = starts[(starts >= start) & (starts+32 <= len(raw))]
    excess = (routed - never)[windows[:, None] + np.arange(32)].mean(1)
    counts = dict(paid=paid[start:].sum(), votes=mask[start:].sum(),
                  enabled=len(windows), harmful=(excess > LIMIT).sum())
    for key, value in counts.items():
        require(record[key] == value, f'{policy}{offset} stream {key}')
    for key, (alternatives, baseline) in returns.items():
        costs, first, active, count, total = [], [], [], 0, 0
        for row, other in zip(alternatives, baseline, strict=True):
            # Reuse the final cycle to recover pending decisions, including
            # a probe that ended at the very last stream target.
            votes, checks, _ = schedule(policy, offset, np.r_[raw[-32:, 2], row[:, 2]],
                                       np.r_[never[-32:], other])
            costs.append(replay(row, end, votes[32:])[0])
            active.append(votes[32:])
            count += (checks | votes)[32:].sum()
            total += votes[32:].sum()
            first.append(int(votes[32:].argmax()) if votes[32:].any() else None)
        visits(record, key, np.array(costs))
        close(costs, trace[key + '_cost'], key + ' costs')
        np.testing.assert_array_equal(active, np.repeat(trace[key + '_active'], 8, axis=1))
        require(count == record[key + '_paid'], f'{policy}{offset} {key} cost')
        require(total == record[key + '_votes'], f'{policy}{offset} {key} votes')
        require(first == record[key + '_first'], f'{policy}{offset} first {key} votes')
    return routed, end


def prior_case(raw, archived, saved, measured):
    require(set(measured) == set(MODES), 'Prior modes')
    for mode in MODES:
        ref = archived['arms'][mode]
        rows = {}
        for split in ('online', 'G', 'H'):
            shape = (65536, 3) if split == 'online' else (32, 128, 3)
            bits = losses(raw, mode+'_'+split, shape)
            np.testing.assert_array_equal(bits[..., :2], raw['fixed_'+split][..., :2])
            if split == 'online':
                np.testing.assert_array_equal(bits[:, 2], saved[mode]['online'].numpy())
            if mode == 'fixed':
                np.testing.assert_allclose(bits[..., 2], bits[..., 0], atol=1e-6, rtol=0)
            rows[split] = bits
        np.testing.assert_allclose(rows['G'][..., 2].mean(1), ref['assigned_return'], atol=1e-6, rtol=0)
        carry, prior = replay(rows['online'], START)
        np.testing.assert_allclose(prior, ref['return_prior'], atol=1e-6, rtol=0)
        for point, record in ref['points'].items():
            np.testing.assert_allclose(carry[:int(point)*128].mean(), record['routed'], atol=1e-6, rtol=0)
        for rule in ('carry', 'reset', 'diffuse'):
            result = measured[mode][rule]
            matrix = TRANSITION
            history, initial = carry, prior
            if rule == 'reset':
                initial = START
            elif rule == 'diffuse':
                matrix = DIFFUSE
                history, initial = replay(rows['online'], START, matrix=matrix)
            close(result['online'], history.mean(), rule + ' online')
            close(result['prior'], initial, rule + ' prior')
            for key in 'GH':
                costs = np.stack([replay(row, initial, matrix=matrix)[0] for row in rows[key]])
                each = visits(result, key, costs)
                if key == 'G' and rule == 'carry':
                    np.testing.assert_allclose(each, ref['first_return'], atol=1e-6, rtol=0)


def prior(source, out):
    require(digest(source/'summary.json') == F99_SUMMARY, 'F99 summary')
    archived = json.loads((source/'summary.json').read_text())
    report = json.loads((out/'summary.json').read_text())
    require(report['script'] == digest(Path(__file__).with_name('access_prior.py')) and
            report['source'] == F99_SUMMARY and report['base'] == archived['sources']['files']
            and tuple(report['cuts']) == CUTS and report['seed'] == 2701, 'Prior metadata')
    cases = report['cases']
    require(len(cases) == 6, 'Prior coverage')
    for order in ('SG', 'GS'):
        for change in ('H', 'io', 'rs'):
            name = order + '-' + change
            record = archived['orders'][order]['conditions'][change]
            path = source/(name+'.pt')
            require(digest(path) == report['archives'][name] == record['sha256'], name + ' F99 archive')
            path_raw = out/(name+'.npz')
            require(digest(path_raw) == report['forecasts'][name], name + ' forecast archive')
            saved = torch.load(path, map_location='cpu', weights_only=True)
            with np.load(path_raw) as archive:
                raw = dict(archive)
            if change == 'H':
                originals = raw['fixed_G']
            np.testing.assert_array_equal(raw['fixed_G'], originals)
            case = cases[name]
            prior_case(raw, record, saved, case)
            verdict = {}
            for mode in ('adapt', 'full'):
                carry = case[mode]['carry']
                frozen = case['fixed']['carry']['G'][-1]
                if change != 'H':
                    require(carry['G'][-1] - frozen > LIMIT, name + ' missing F99 access cost')
                for rule in ('reset', 'diffuse'):
                    arm = case[mode][rule]
                    g = arm['G'][-1] - carry['G'][-1]
                    h = arm['H'][-1] - carry['H'][-1]
                    online = arm['online'] - carry['online']
                    access = g <= LIMIT if change == 'H' else g < 0 and arm['G'][-1]-frozen <= LIMIT
                    verdict[mode+' '+rule] = access and max(h, online) <= LIMIT
            print('Verified', name, verdict, flush=True)


def backup_case(data, original, result, saved):
    rows = original['prefix'] + 512
    raw = losses(data, 'reference_bits', (rows, 128, 3))
    parent = int(raw[12:16, :, :2].mean((0, 1)).argmin())
    require(parent == original['arms']['reference']['parent'] == result['parent'], 'Wrong saved sibling')
    columns = [2, 1-parent, parent]
    pair = losses(data, 'share_bits', (rows, 128, 3))[..., :2]
    np.testing.assert_array_equal(raw[:16, :, :2], pair[:16])
    raw = raw[16:, :, columns].reshape(-1, 3)
    np.testing.assert_array_equal(raw[:, :2], pair[16:, :, [parent, 1-parent]].reshape(-1, 2))
    shared, path = forecast(pair, data['prior'])
    close(shared, data['share_online'].ravel(), 'F98 Share')
    close(path[-1], data['share_next'], 'F98 Share prior')
    never = shared[16*128:]
    initial = path[16*128, [parent, 1-parent]]
    returns = {}
    for key in 'GSH':
        suffix = '_test_H' if key == 'H' else '_ret_' + key
        shape = (65536,) if key == 'H' else (32, 128)
        triple = losses(data, 'reference'+suffix, (*shape, 3)).reshape(-1, 128, 3)[:32]
        double = losses(data, 'share'+suffix, (*shape, 2)).reshape(-1, 128, 2)[:32]
        np.testing.assert_array_equal(triple[..., columns[:2]], double[..., [parent, 1-parent]])
        baseline = np.stack([forecast(row, path[-1])[0] for row in double])
        returns[key] = triple[..., columns], baseline
    arms = result['arms']
    start = (original['prefix'] - 16) * 128

    def verify(policy, offset=0):
        label = policy + str(offset) if policy in ('check', 'clock') else policy
        trace = {k[len(label)+1:]: saved[k] for k in saved if k.startswith(label+'_')}
        return check_arm(policy, offset, arms[label], trace, start, raw, never, returns, initial, parent)

    for policy, old in [('always', 'reference'), ('never', 'share')]:
        routed, end = verify(policy)
        close(routed, data[old+'_online'][16:].ravel(), old + ' online')
        order = columns if old == 'reference' else [parent, 1-parent]
        close(end[:len(order)], data[old+'_next'][order], old + ' prior')
        for skill in 'GS':
            close(arms[policy][skill][-1], original['arms'][old]['returns'][skill], old + skill)
    for policy in ('check', 'clock'):
        for offset in PHASES:
            verify(policy, offset)
        phases = [arms[policy+str(i)] for i in PHASES]
        stats = result['stats'][policy]
        gaps = {}
        for key in ('G', 'S', 'H', 'online', 'paid'):
            if key == 'paid':
                values = np.array([r[key]/65536 for r in phases])
                close(stats['paid_fraction'], values.mean(), policy + ' paid')
            else:
                def value(r):
                    return r[key] if key == 'online' else r[key][-1]
                values = np.array([value(r)-value(arms['always']) for r in phases])
                close(stats['gaps'][key], values.mean(), policy + ' gap ' + key)
                gaps[key] = values.mean()
            close(stats['worst'][key], values.max(), policy + ' worst phase ' + key)
        passed = max(gaps.values()) <= LIMIT and stats['paid_fraction'] <= .5
        require(result['passed'][policy] == stats['passed'] == passed, policy + ' verdict')
    if original['change'] == 'io':
        require(arms['never']['G'][-1] - arms['always']['G'][-1] > LIMIT, 'Weak conflict')


def backup(source, out):
    manifest = source/'SHA256SUMS'
    require(digest(manifest) == F98_MANIFEST, 'F98 manifest')
    pinned = {name: checksum for checksum, name in (line.split() for line in manifest.read_text().splitlines())}
    require(digest(source/'summary.json') == pinned['summary.json'], 'F98 summary')
    archived = json.loads((source/'summary.json').read_text())['cases']
    report = json.loads((out/'summary.json').read_text())
    require(report['script'] == digest(Path(__file__).with_name('access_backup.py')) and
            report['source'] == F98_MANIFEST and tuple(report['cuts']) == CUTS, 'Backup metadata')
    cases = report['cases']
    require(cases.keys() == archived.keys(), 'Backup coverage')
    for name, case in archived.items():
        path = source/(name+'.npz')
        require(digest(path) == pinned[path.name], name + ' F98 archive')
        require(all(cases[name][k] == case[k] for k in ('prefix', 'change')), name + ' metadata')
        with np.load(path) as data, np.load(out/path.name) as saved:
            backup_case(data, case, cases[name], saved)
        print('Verified', name, cases[name]['passed'], flush=True)
    require(report['eligible'], 'Conflict control')
    for policy in ('check', 'clock'):
        total = report['totals'][policy]
        observations = [(k, v['arms'][policy+str(p)]) for k, v in cases.items() for p in PHASES]
        paid = sum(r['paid'] for _, r in observations)
        swap = np.mean([r['G'][-1] for k, r in observations if '-io-' in k])
        passed = sum(case['passed'][policy] for case in cases.values())
        close(total['swap_G'], swap, 'Conflict mean G')
        require(total['paid'] == paid and total['passed'] == passed, 'Aggregate totals')
    check, clock = report['totals']['check'], report['totals']['clock']
    prefer = check['passed'] == 12 and check['swap_G'] < clock['swap_G'] and check['paid'] <= clock['paid']
    require(report['prefer_check'] == prefer, 'Joint policy verdict')
    print('Verified totals', report['totals'], 'prefer check', prefer)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'lock', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    backup(args.source, args.out/'backup')
    prior(args.lock, args.out/'prior')
