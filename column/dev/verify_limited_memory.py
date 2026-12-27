"""C38 audit. Reconstruct every block from original C37 paths and exact integer counts."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import copysign, isclose, sqrt
from pathlib import Path
from random import Random

from verify_discover_groups import effect, move, read

RULES = ('Merit','Clock','Fixed','Full')
CUTS = (64,256,640,1280)
QUESTIONS = ('gC','gAC','BgC')


def key(word):
    return len(word), effect(word)


def exact(n, y, x, xx, xy):
    d = (n*xx-x*x)*y*(n-y)
    c = n*xy-x*y
    return Fraction(c*abs(c),d) if d else Fraction()


def windows(word, trial, seed):
    parts = [word[i:i+k] for k in range(1,7) for i in range(7-k)]
    if trial%32==1:
        Random(380000+seed*2000+trial).shuffle(parts)
    return parts


def history(seed, words, hits, rule, target, record, report, frozen):
    # The checker can look back from each block, unlike the learner.
    # Derive statistics from scratch for each retained incarnation.
    costs = Counter()
    entered, exited = [], []
    available, start, leaders = [], {}, []
    occupants, literal = [], []
    expected = key(target)
    checkpoints = {}
    names = defaultdict(list)
    occurrences = defaultdict(list)
    for t, path in enumerate(words,1):
        parts = windows(path,t,seed)
        literal.append(parts)
        by_map = defaultdict(list)
        for p in parts:
            by_map[key(p)].append(p)
        for k,v in by_map.items():
            names[k].append((t,min(v)))
            occurrences[k].append((t,len(v)))
    for t, parts in enumerate(literal,1):
        begin = t%32==1
        unseen = next((key(p) for p in parts if key(p) not in occupants), None)
        opening = None
        if begin and t>1 and rule in ('Clock','Merit'):
            idx = ((t-1)//32-1)%4 if rule=='Clock' else order[-1][1]
            opening = occupants[idx], unseen
            assert unseen is not None
        for p in parts:
            costs['windows'] += 1
            costs['compositions'] += len(p)
            k = key(p)
            if k in occupants:
                costs['checks'] += occupants.index(k)+1
                continue
            costs['checks'] += len(occupants)
            if rule=='Full' or len(occupants)<4:
                occupants.append(k)
            elif opening and k==opening[1]:
                old,_ = opening
                del start[old]
                if old==expected:
                    exited.append(t)
                occupants[idx] = k
                costs['evictions'] += 1
                opening = None
            else:
                continue
            costs['admissions'] += 1
            start[k] = 1 if rule=='Full' else t
            if k==expected:
                entered.append(t)
        assert opening is None
        assert len(occupants)<=22 and (len(occupants)==4 or rule=='Full')
        if t%32:
            continue
        block = record['blocks'][t//32-1]
        assert len(block['slots'])==len(occupants)
        order = []
        for i,(k, row) in enumerate(zip(occupants,block['slots'],strict=True)):
            since = start[k]
            word = min(s for a,s in names[k] if since<=a<=t)
            events = [(a,b) for a,b in occurrences[k] if since<=a<=t]
            stats = [t-since+1,sum(hits[since-1:t]),sum(b for a,b in events),
                     sum(b*b for a,b in events),sum(b*hits[a-1] for a,b in events)]
            assert row[:-1]==[word,*stats],(rule,t,i,row,stats)
            frac = exact(*stats)
            assert isclose(row[-1],copysign(sqrt(abs(frac)),frac),abs_tol=1e-12)
            order.append(((-frac,len(word),word),i))
        order.sort()
        win, i = order[0]
        leader = win[-1]
        ties = sum(x[0][0]==win[0] for x in order)
        assert (leader,i,ties)==(block['winner'],block['best'],block['ties'])
        leaders.append(key(leader))
        available.append(expected in occupants)
        if t in CUTS:
            r = report['snapshots'][str(t)]
            assert r['word']==leader and r['ties']==ties
            assert r['present']==available[-1] and r['literal']==(target==leader)
            assert r['effect']==(effect(target)==effect(leader)) and r['recovered']==(expected==key(leader))
            if rule=='Full':
                assert frozen['snapshots'][str(t)]['Pooled']['winner']==leader
            checkpoints[t] = leader
    assert len(record['blocks'])==40 and report['admitted']==entered and report['evicted']==exited
    assert record['costs']==costs==report['costs']
    assert record['payload']==report['payload']==(22 if rule=='Full' else 4)*47
    assert report['changes']==sum(a!=b for a,b in zip(leaders,leaders[1:]))
    return checkpoints


def answers(tiles, buttons, target, winners, record, report):
    final = record['tests']
    assert final['winner']==winners[1280] and tuple(final['grid'])==effect(winners[1280])
    for n, word in winners.items():
        score = Counter()
        for q in QUESTIONS:
            left, right = q[:-1].split('g')
            for i, tile in enumerate(tiles):
                donor = tiles[(i+1)%len(tiles)]
                board = move(tile,left+word)
                guess = read(move(board,right),buttons)
                changed = read(move(donor,left+word+right),buttons)
                if n==1280:
                    assert final[q][i]==[board,guess,changed]
                score['board'] += board==move(tile,left+target)
                score[q] += guess==read(move(tile,left+target+right),buttons)
                score['donor'] += changed==read(move(donor,left+target+right),buttons)
        score['transfer'] = score['gAC']+score['BgC']
        assert score==report['snapshots'][str(n)]['scores']


def audit(row, evidence, summary):
    seed = row['seed']
    assert summary['seed']==seed
    paths = [p for p, _ in row['trials']]
    assert len(paths)==1280 and len(row['tiles'])==192
    assert sorted(row['cues'])==sorted('uvwq')
    ends = {}
    for rule in RULES:
        tally = summary['totals'][rule]
        counters = {str(n): Counter() for n in CUTS}
        costs, changes, payload = Counter(), 0, 0
        for cue, frozen in row['cues'].items():
            target = frozen['target']
            assert summary['cues'][cue]['target']==target
            rec = evidence[cue][rule]
            stats = summary['cues'][cue]['rules'][rule]
            winners = history(seed,paths,frozen['hits'],rule,target,rec,stats,frozen)
            answers(row['tiles'],row['buttons'],target,winners,rec,stats)
            for at,item in stats['snapshots'].items():
                counters[at].update(item['scores'])
                for k in ('literal','effect','recovered','present'):
                    counters[at][k] += item[k]
                counters[at]['unique'] += item['ties']==1
            costs.update(stats['costs'])
            changes += stats['changes']
            payload += stats['payload']
        assert all(dict(counters[k])==tally[k] for k in counters)
        assert costs==tally['costs'] and changes==tally['changes'] and payload==tally['payload']
        ends[rule]=tally['1280']
        print(seed,rule,[v['recovered'] for v in counters.values()],
              ends[rule]['transfer'],payload,'bytes',changes,'changes')
    perfect = all(ends[r]['recovered']==ends[r]['unique']==4 and
                  ends[r]['transfer']==1536 and ends[r]['gC']==768 and
                  ends[r]['board']==ends[r]['donor']==2304 for r in ('Full','Merit'))
    assert summary['match']==perfect
    assert summary['replacement_lead']==(ends['Merit']['transfer'] >
                                          max(ends[r]['transfer'] for r in ('Fixed','Clock')))


def verify(source, out):
    if not __debug__:
        raise RuntimeError('Verification needs assertions')
    for directory in (source,out):
        for line in (directory/'SHA256SUMS').read_text().splitlines():
            expected, filename = line.split()
            assert sha256((directory/filename).read_bytes()).hexdigest()==expected
    inputs = (source/'evidence.json').read_bytes()
    assert sha256(inputs).hexdigest()=='fb12633620cef397e5cfcfe8e76e7c040940997f5b6e31c58185d86013441688'
    streams = json.loads(inputs)
    assert [r['seed'] for r in streams]==[0,1]
    rows = json.loads((out/'evidence.json').read_text())
    results = json.loads((out/'summary.json').read_text())
    for row, traces, scores in zip(streams,rows,results,strict=True):
        audit(row,traces,scores)
    print('All 1,280 block records and 128 frozen checks verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for k in ('source','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    verify(**vars(parser.parse_args()))
