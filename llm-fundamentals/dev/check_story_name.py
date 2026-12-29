"""F152. Rebuild far-name cases and audit the full paired comparison.

Replay uses the same frozen Reader and FP32 batch layout. An independent
CPU reduction reads the logits just before each candidate byte. The
recorded cache, perturbation, direct-attention and timing diagnostics
are checked for coverage and bounds, without repeating those benchmarks.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch

from crossed import Reader


HERE = Path(__file__).resolve().parent
DATA = HERE/'data/tinystories/TinyStories_all_data'
SPEC = HERE.parent/'tasks/00140-story-name.json'
SEEDS = ('1461','1462')
PRIMARY = {f'{arm}-{s}' for arm in ('Dense','Cross') for s in SEEDS}
ARMS = ('Dense','Cross','Exact','Local','Small','Tree')
PAIRS = [p.split('/') for p in 'Lily/Lucy Tom/Sam Ben/Max Mia/Amy Tim/Bob Anna/Emma Sara/Rose Jack/John'.split()]
WORDS = {name for pair in PAIRS for name in pair}
GROUPS = ['0–127','128–255','256–511','640+']
N, PILOT, WIDTH = 128, 32, 2048
REPS = 5000
COUNTS = ('both','positive','reversed')


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def normalized(text):
    return sha256(' '.join(text.split()).casefold().encode()).digest()


def candidate(text):
    """Pick the longest eligible gap. Index words before counting UTF-8 bytes."""
    starts = {}
    for match in re.finditer(r'\w+', text):
        word = match.group()
        if word in WORDS:
            starts.setdefault(word, []).append(match.start())
    best = None
    for pair in PAIRS:
        for side, word in enumerate(pair):
            at = starts.get(word, [])
            if len(at) < 2:
                continue
            i, j = at[:2]
            prefix = text[:j].casefold()
            if pair[1-side].lower() in prefix or prefix.count(word.lower()) != 1:
                continue
            first, target = len(text[:i].encode()), len(text[:j].encode())
            gap = target - first - len(word)
            if target + len(word) > WIDTH or 512 <= gap < 640:
                continue
            if best is None or gap > best['gap']:
                template = text[:i] + '\0' + text[i+len(word):j]
                best = dict(first=first, target=target, original=side, pair=pair, gap=gap,
                            group=sum(gap >= edge for edge in (128,256,640)),
                            template=normalized(template).hex())
    return best


def select(data, used):
    buckets = [[] for _ in GROUPS]
    templates = set()
    for index, item in enumerate(data):
        text = item['story'].strip()
        key = normalized(text)
        if key in used:
            continue
        used.add(key)
        row = candidate(text)
        if row is not None and row['template'] not in templates:
            templates.add(row['template'])
            buckets[row['group']].append(dict(row, index=index, doc=key.hex()))
    return ([row for bucket in buckets for row in bucket[:N]], buckets[0][N:N+PILOT],
            list(map(len,buckets)))


def contexts(rows, data):
    """Copy the complete original prefix once then edit just the two spans."""
    ids = np.zeros((len(rows), 2, 2, WIDTH), dtype=np.uint8)
    for i, row in enumerate(rows):
        text = data[row['index']]['story'].strip()
        first, target = row['first'], row['target']
        names = [name.encode() for name in row['pair']]
        old = names[row['original']]
        size = len(old)
        raw = text.encode()
        end = target + size
        require(row['doc'] == normalized(text).hex() and len(names[0]) == len(names[1])
                and raw[target:end] == raw[first:first+size] == old and end <= WIDTH
                and target-first-size == row['gap'] >= 0, 'incorrect byte spans')
        ids[i,:,:,:end] = np.frombuffer(raw[:end], dtype='u1')
        for j, name in enumerate(names):
            ids[i,j,:,first:first+size] = np.frombuffer(name, dtype='u1')
            ids[i,:,j,target:end] = np.frombuffer(name, dtype='u1')
    return ids


def rebuild(info, shards):
    """Reserve all source documents in all prior shards, even unused tails."""
    used = set()
    require({'data00.json','data02.json','data49.json'} <= set(shards), 'missing prior splits')
    for name, check in shards.items():
        require(re.fullmatch(r'data[0-4]\d\.json', name) and name != 'data01.json',
                'unexpected prior shard')
        blob = (DATA/name).read_bytes()
        require(sha256(blob).hexdigest() == check, f'changed prior shard {name}')
        used.update(normalized(item['story']) for item in json.loads(blob))
    blob = (DATA/'data01.json').read_bytes()
    data = json.loads(blob)
    rows, pilot, counts = select(data, used)
    require(len(rows) == 4*N and len(pilot) == PILOT, f'insufficient cases {counts}')
    require(dict(eligible=counts, data01=sha256(blob).hexdigest()) == info['selection'],
            'selection counts or story file')
    require(rows == info['rows'] and pilot == info['pilot'], 'story choice or offsets')
    ids = contexts(rows + pilot, data)
    require(sha256(ids).hexdigest() == info['inputs'], 'intervention or padding changed')
    return ids


def log_scores(model, rows, ids, erase, device):
    """Read only pre-byte logits, including all bytes of a teacher-forced name."""
    n = len(rows)
    require(ids.shape == (n,2,2,WIDTH) and n % 2 == 0, 'inference layout')
    starts = np.array([r['target'] for r in rows])
    lengths = np.array([len(r['pair'][0].encode()) for r in rows])
    offsets = np.arange(4)
    valid = offsets < lengths[:,None]
    where = np.where(valid, starts[:,None] + offsets, 1).repeat(4, axis=0)
    flat = ids.reshape(-1,WIDTH)
    tokens = torch.as_tensor(flat, dtype=torch.long, device=device)
    pos = torch.as_tensor(where-1, device=device)
    batch = torch.arange(8,device=device)[:,None]
    outputs = []
    for i in range(0,len(flat),8):
        logits = model(tokens[i:i+8], erase=erase)
        outputs.append(logits[batch, pos[i:i+8]])
    z = torch.cat(outputs).cpu().numpy().astype(np.float64)
    require(np.isfinite(z).all(), 'nonfinite candidate logits')
    byte = np.take_along_axis(flat, where, axis=1)
    correct = np.take_along_axis(z, byte[:,:,None], axis=-1)[:,:,0]
    logp = correct - np.logaddexp.reduce(z, axis=-1)
    bits = np.where(valid[:,None,None,:], logp.reshape(n,2,2,4), 0).sum(-1)
    return bits / math.log(2)


def outcomes(raw, rows):
    """Signed margins refer to the name supplied in each of the two contexts."""
    scores = np.asarray(raw,dtype=np.float64)
    require(scores.shape == (len(rows),2,2) and np.isfinite(scores).all(), 'invalid score layout')
    signed = scores.diagonal(axis1=1,axis2=2) - scores[:,:,::-1].diagonal(axis1=1,axis2=2)
    wins, ties = signed > 0, signed == 0
    credit = wins + 0.5*ties
    influence = signed.mean(1)
    orig = [row['original'] for row in rows]
    return dict(accuracy=credit.mean(1), both=wins.all(1), reversed=(signed<0).all(1),
                positive=influence>0, mean=influence, original=credit[np.arange(len(rows)),orig],
                ties=ties.mean(1))


def summary(values):
    stats = {key:int(v.sum()) if key in COUNTS else float(v.mean()) for key,v in values.items()}
    stats['n'] = len(values['mean'])
    stats['ties'] = int(2*values['ties'].sum())
    stats['median'] = float(np.median(values['mean']))
    return stats


def compare_stats(saved, stats):
    require(set(saved) == set(stats)-{'ties'}, 'missing or extra measurement')
    for key, value in saved.items():
        require(math.isclose(value,stats[key],abs_tol=1e-8,rel_tol=0),
                f'{key} changed from {value} to {stats[key]}')


def resample(values, draws):
    result = {k:v[draws].mean(1) for k,v in values.items()}
    result['median'] = np.median(values['mean'][draws], axis=1)
    return result


def intervals(samples):
    return {key:np.quantile(values,[.025,.975]).tolist() for key,values in samples.items()}


def fraction(stats, key):
    scale = stats['n'] if key in COUNTS else 2*stats['n'] if key == 'ties' else 1
    return stats[key] / scale


def pairs(fits, boot):
    """Difference of estimates on the same story draws, including medians."""
    comparisons = {}
    for seed in SEEDS:
        groups = comparisons[seed] = {}
        for a,b in [('Cross','CrossErased'), ('Tree','TreeErased'),
                    ('Exact','Cross'), ('Dense','Cross')]:
            left, right = a+'-'+seed, b+'-'+seed
            if left not in fits or right not in fits:
                continue
            key = a+'-'+('Erased' if b.endswith('Erased') else b)
            results = groups[key] = []
            for i in range(len(GROUPS)):
                x, y = fits[left]['stats'][i], fits[right]['stats'][i]
                ldraw, rdraw = boot[left][i], boot[right][i]
                means = {k:fraction(x,k)-fraction(y,k) for k in ldraw}
                bounds = intervals({k:ldraw[k]-rdraw[k] for k in ldraw})
                results.append(dict(means,ci95=bounds))
    return comparisons


def verdict(fits, comparisons):
    def pool(results):
        hits = sum(value is True for value in results.values())
        if hits == 1:
            status = 'inconclusive'
        elif None in results.values():
            status = 'untested'
        else:
            status = 'pass' if hits == len(SEEDS) else 'fail'
        return dict(by_seed=results,status=status)

    copy, deficit = {}, {}
    for seed in SEEDS:
        cross = fits['Cross-'+seed]['stats'][-1]
        paired = comparisons[seed]
        gain = paired['Cross-Erased'][-1]
        copy[seed] = (cross['both'] >= N//2 and cross['median'] > 0
                      and gain['ci95']['both'][0] > 0)
        deficit[seed] = None
        if 'Exact-Cross' in paired:
            exact = fits['Exact-'+seed]['stats'][-1]
            dense = fits['Dense-'+seed]['stats'][-1]
            gap = paired['Exact-Cross'][-1]
            deficit[seed] = (min(dense['both'],exact['both']) >= N//2 and gap['both'] >= .10
                             and gap['ci95']['both'][0] > 0)
    return dict(copy=pool(copy), deficit=pool(deficit))


def load_reader(paths, label, checkpoint):
    path = paths/(label+'-final.pt')
    require(digest(path) == checkpoint, 'changed weights '+label)
    weights = torch.load(path, weights_only=True, map_location='cpu')
    require(all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in weights.values()),
            'invalid weights '+label)
    arm = label.split('-')[0]
    model = Reader('Cross' if arm == 'Exact' else arm)
    if arm == 'Exact':
        model.kind = 'dense'
    model.load_state_dict(weights,strict=True)
    return model.eval().cuda()


def identities(info, paths):
    prior = json.loads((paths/'verified.json').read_text())
    require(info['prior'] == digest(paths/'verified.json') and prior['qualified'] is True,
            'unverified or changed training study')
    labels = set(prior['fits'])
    require(PRIMARY <= labels <= {f'{a}-{s}' for a in ARMS for s in SEEDS}
            and all(prior['stable'][key] is True for key in PRIMARY), 'missing or unstable primary')
    invalid={key for key in labels if not prior['stable'][key] or any(
        key.split('-')[0]+'-'+s not in labels for s in SEEDS)}
    omitted={k for k in labels if any(k.split('-')[0]==bad.split('-')[0] for bad in invalid)}
    require(set(info['skipped'])==omitted, 'unexplained missing control or partial pair')
    for key in omitted:
        del prior['fits'][key]
    require(set(info['fits']) == PRIMARY, 'missing or extra pilot')
    require(info['spec_sha256'] == digest(SPEC), 'admission rules changed')
    spec = json.loads(SPEC.read_text())
    require(spec['plan_sha256'] == digest(SPEC.with_suffix('.md')), 'registered plan changed')
    sources = {'story_name','crossed','story_corpus','check_story_depth','story_sample'}
    require(sources <= set(info['code']), 'missing measurement source')
    for name, value in info['code'].items():
        require(re.fullmatch(r'\w+',name) and digest(HERE/(name+'.py')) == value,
                'changed measurement source '+name)
    require(info['torch'] == torch.__version__ and info['gpu'] == torch.cuda.get_device_name()
            and '4090' in info['gpu'], 'different device or PyTorch')
    return prior, spec


def gates(info, spec, pilot):
    rows = info['rows'] + info['pilot']
    n = len(rows)
    oracle = np.broadcast_to(np.eye(2), (n,2,2))
    bias = np.broadcast_to([0.,-1.], (n,2,2))
    copy, wrong, prior = [summary(outcomes(x,rows)) for x in (oracle,oracle[:,:,::-1],bias)]
    require(copy['both'] == wrong['reversed'] == n, 'incorrect scoring controls')
    records = list(info['fits'].values())
    erased = [r['erased'] for label,r in info['fits'].items() if label.startswith('Cross-')]
    require(all(0 <= value < math.inf for value in erased +
                [r[k] for r in records for k in ('cache','future')]), 'invalid diagnostics')
    expected = {
        ('errors','paired inputs'):(0,n), ('overlap','prior documents'):(0,n),
        ('smallest','gap stratum'):(N,len(GROUPS)), ('mismatch','primary weights'):(0,len(pilot)),
        ('accuracy','oracle'):(copy['accuracy'],2*n),
        ('accuracy','wrong name'):(wrong['accuracy'],2*n),
        ('accuracy','prior'):(prior['accuracy'],2*n), ('both correct','prior'):(prior['both'],n),
        ('min accuracy','near pilot'):(min(s['accuracy'] for s in pilot.values()),len(pilot)),
        ('erased difference','far'):(max(erased),N*len(erased)),
        ('cache error','FP64'):(max(r['cache'] for r in records),len(records)),
        ('future effect','logits'):(max(r['future'] for r in records),len(records)),
    }
    obs = {(r['metric'],r['group']):(r['value'],r['count']) for r in info['observations']}
    require(len(info['observations']) == len(obs) and obs == expected,'admission evidence changed')
    rules = spec['input'] + spec['control'] + spec['measurement']
    require(set(obs) == {(r['metric'],r['group']) for r in rules}, 'incomplete admission rules')
    failed = []
    for rule in rules:
        key = rule['metric'],rule['group']
        value, count = obs[key]
        bound = rule['limit']
        passed = {'==':value == bound, '>=':value >= bound, '<=':value <= bound}[rule['op']]
        if not passed or count < rule['min_count']:
            failed.append(dict(metric=key[0],group=key[1],value=value,count=count))
    return failed


def pilot_check(paths, prior, info, ids):
    replay = {}
    for label, rec in info['fits'].items():
        checkpoint = prior['fits'][label]['final']['checkpoint_sha']
        require(checkpoint == rec['checkpoint'], 'pilot checkpoint '+label)
        model = load_reader(paths, label, checkpoint)
        scores = log_scores(model, info['pilot'], ids[-PILOT:], False, 'cuda')
        stats = summary(outcomes(scores, info['pilot']))
        compare_stats(rec['pilot'], stats)
        if label.startswith('Cross-'):
            far = slice(3*N,4*N)
            off = log_scores(model,info['rows'][far],ids[far],True,'cuda')
            leak = float(np.abs(off[:,0] - off[:,1]).max())
            require(abs(leak-rec['erased']) < 1e-8, 'pilot erasure changed')
        replay[label] = stats
        print(label,'near pilot',stats['accuracy'])
    return replay


def verify_fit(model, record, rows, ids, local, draws):
    stored = np.asarray(record['scores'],dtype=np.float64)
    require(stored.shape == (len(rows),2,2) and len(record['stats']) == len(GROUPS)
            and np.isfinite(stored).all() and stored.max() <= 0, 'invalid log probabilities')
    actual = log_scores(model, rows, ids, record['erase'], 'cuda')
    error = float(np.abs(stored-actual).max())
    require(error <= 1e-8, f'candidate score error {error}')
    if local:
        require(np.abs(stored[3*N:,0]-stored[3*N:,1]).max() <= 1e-6, 'far local leak')
    stats, samples = [], []
    for g, indices in enumerate(draws):
        section = slice(g*N,(g+1)*N)
        vals = outcomes(stored[section],rows[section])
        checked = outcomes(actual[section],rows[section])
        for metric in vals:
            tol = 1e-8 if metric == 'mean' else 0
            np.testing.assert_allclose(vals[metric], checked[metric], rtol=0, atol=tol,
                                       err_msg='reader prediction changed '+metric)
        point = summary(vals)
        compare_stats(record['stats'][g], point)
        bootstrap = resample(vals,indices)
        stats.append(dict(point,ci95=intervals(bootstrap)))
        samples.append(bootstrap)
    return dict(record, stats=stats, score_error=error), samples


def verify_main(out, paths, prior, ids, result):
    report = json.loads((out/'scores.json').read_text())
    require(report['setup'] == result['setup'], 'wrong setup for scores')
    draws = np.random.default_rng(152).integers(N,size=(len(GROUPS),REPS,N))
    fits, boot = {}, {}
    for label, record in prior['fits'].items():
        arm, seed = label.split('-')
        checkpoint = record['final']['checkpoint_sha']
        model = load_reader(paths, label, checkpoint)
        conditions = [False,True] if arm in ('Tree','Cross') else [False]
        for erase in conditions:
            key = (arm+'Erased-'+seed) if erase else label
            saved = report['fits'][key]
            require(saved['label'] == label and saved['erase'] is erase
                    and saved['checkpoint'] == checkpoint, 'wrong model '+key)
            require(0 <= saved['error'] <= 1e-6 and 0 < report['times'][key] < math.inf,
                    'invalid FP64 diagnostic or duration '+key)
            fit, samples = verify_fit(model, saved, result['rows'], ids[:4*N],
                                      erase or arm=='Local', draws)
            fits[key], boot[key] = fit, samples
            print(key, 'max score error', fit['score_error'],
                  'both correct', [s['both'] for s in fit['stats']])
    require(set(fits) == set(report['fits']) == set(report['times']), 'extra or missing condition')
    differences = pairs(fits, boot)
    result.update(fits=fits,pairs=differences,verdict=verdict(fits,differences),
                  times=report['times'],scores_sha=digest(out/'scores.json'),
                  bootstrap=dict(seed=152, samples=REPS, unit='story', percentile=[2.5,97.5],
                                 draws=sha256(draws).hexdigest(),
                                 units='Both, positive and reversed count stories. Ties count contexts. '
                                       'Their intervals and all paired contrasts use fractions. '
                                       'Means and medians use bits.'))
    print('Far decisions',result['verdict'])


@torch.inference_mode()
def audit(out, paths, pilot_only):
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(torch.get_float32_matmul_precision() == 'highest', 'TF32 enabled')
    info = json.loads((out/'setup.json').read_text())
    prior, spec = identities(info,paths)
    ids = rebuild(info,prior['corpus']['shards'])
    print('Rebuilt',len(ids),'stories in',round(time.perf_counter()-start,2),'seconds')
    pilots = pilot_check(paths,prior,info,ids)
    failed = gates(info,spec,pilots)
    result = dict(setup=digest(out/'setup.json'),prior=info['prior'],selection=info['selection'],
                  groups=GROUPS,rows=info['rows'],pilot=pilots,skipped=info['skipped'],
                  verifier=digest(Path(__file__)),
                  failed=failed)
    if not pilot_only:
        require(not failed, f'failed prerequisite {failed}')
        verify_main(out,paths,prior,ids,result)
    result['audit_seconds'] = time.perf_counter()-start
    file = out/('pilot-audit.json' if pilot_only else 'verified.json')
    temp = file.with_suffix('.partial')
    temp.write_text(json.dumps(result,allow_nan=False)+'\n')
    temp.replace(file)
    print('Verified',file,'in',round(result['audit_seconds'],2),'seconds')
    require(not failed, f'failed prerequisite {failed}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('prior',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    audit(args.out,args.prior,args.pilot)
