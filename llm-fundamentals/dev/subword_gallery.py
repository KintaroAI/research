"""F267. CPU-only generation, independent labels and four-way retrieval metrics."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations, product
import re

import numpy as np

from audit257 import load


NAMES = ("Joe Jim Billy Mark Ted Peter Alex Frank Jill Molly Liz Kim Emily Ella Kate Grace".split(),
         "Leo Jake Danny Mike James Paul Andy Carl Daisy Sara Rose Zoe Alice Nina Ann Bella".split())
ANIMAL = ("cat dog rabbit horse".split(), "kitten puppy bunny pony".split())
ACTION = ("saw hugged saved scared".split(), "spotted cuddled rescued frightened".split())
TOPICS = ("food", "sleep", "art", "gardening")
FRAMES = ("{n} {v} the {x} in the garden", "In the park {n} {v} the {x}",
          "{n} {v} a {x} near home today", "Before lunch {n} {v} a {x} outside",
          "A {x} was {v} by {n} outside", "Yesterday a {x} was {v} by {n}")
# Zero-based noun and verb locations. These positions are only for the evaluator.
POS = np.array([[3,1], [6,4], [3,1], [5,3], [1,3], [2,4]])
THEMES = (
    ("ate the soup in the kitchen", "hugged the pillow on the bed",
     "brushed the paint on the wall", "watered the flowers in the yard"),
    ("cut the apple on the plate", "fixed the blanket on the mattress",
     "made the picture on the paper", "pulled the weeds from the soil"),
    ("packed snacks for a long picnic", "wore pajamas before a short nap",
     "drew shapes with a blue pencil", "planted seeds near a tall fence"),
    ("ordered noodles at a busy restaurant", "needed rest after a long day",
     "used crayons for a colorful card", "dug holes with a green shovel"))
# Explicit lemmas for this finite vocabulary, including irregular verbs.
ROOTS = dict(zip(
    "saw hugged saved scared spotted cuddled rescued frightened was ate brushed watered flowers "
    "fixed made pulled weeds packed snacks wore pajamas drew shapes planted seeds ordered noodles "
    "needed used crayons dug holes".split(),
    "see hug save scare spot cuddle rescue frighten be eat brush water flower "
    "fix make pull weed pack snack wear pajama draw shape plant seed order noodle "
    "need use crayon dig hole".split(), strict=True))
MAIN = np.arange(1536).reshape(16,6,4,4)
EXTRA = np.arange(1536,1792).reshape(16,4,4)
LABELS = np.indices((16,6,4,4)).reshape(4,-1).T
DRAWS = np.random.default_rng(2671).integers(16, size=(5000,16))
TOL = 1e-9


def render():
    """Layout is name pair, frame, animal, action, followed by name pair, clause, topic."""
    texts = []
    for i, f, a, v in LABELS:
        side = int(f >= 2)
        line = FRAMES[f].format(n=NAMES[side][i], x=ANIMAL[side][a], v=ACTION[side][v])
        texts.append(' '+line+'.')
    for i, f, k in product(range(16), range(4), range(4)):
        texts.append(' '+NAMES[f//2][i]+' '+THEMES[f][k]+'.')
    assert len(texts) == len(set(texts)) == 1792
    for bank in (MAIN, EXTRA):
        left, right = ({word for j in part.ravel() for word in texts[j].lower()[:-1].split()}
                       for part in (bank[:,:2],bank[:,2:]))
        assert left.isdisjoint(right)
        assert {ROOTS.get(w,w) for w in left}.isdisjoint(ROOTS.get(w,w) for w in right)
    return tuple(texts)


def training_scan(path, texts, expected, chunk=16*1024**2):
    """Search lowercase literal seven-word clauses, including across read boundaries."""
    clauses = {t.strip().lower().encode() for t in texts}
    assert all(len(x.split()) == 7 and x.endswith(b'.') for x in clauses)
    longest = max(map(len, clauses))
    # Filter candidate periods in bulk. Suffix matches are always rechecked
    # against the complete clause, including the first word.
    width = min(16,min(map(len,clauses)))
    endings = {}
    for s in clauses:
        endings.setdefault(s[-width:],[]).append(s)
    suffixes = np.array(sorted(endings),dtype=f'V{width}')
    digest = sha256()
    tail = b''
    seen = set()
    with path.open('rb') as src:
        while data := src.read(chunk):
            digest.update(data)
            block = tail+data.lower()
            if len(block) >= width:
                raw = np.frombuffer(block,dtype='u1')
                offsets = np.flatnonzero(raw[width-1:] == ord('.'))
                windows = np.lib.stride_tricks.sliding_window_view(raw,width)
                last = windows[offsets].view(suffixes.dtype).ravel()
                indices = np.minimum(np.searchsorted(suffixes,last),len(suffixes)-1)
                for k in offsets[suffixes[indices] == last]:
                    end = int(k)+width
                    for sentence in endings[block[end-width:end]]:
                        if block.endswith(sentence,0,end):
                            seen.add(sentence)
            tail = block[-longest:]
    assert digest.hexdigest() == expected, 'training bytes changed'
    assert not seen, sorted(seen)[:3]
    return digest.hexdigest()


def markers(text):
    """One whole-word marker on each axis. Substrings and repeated mentions fail."""
    words = re.findall(r"\b[a-z]+\b", text.casefold())
    result = []
    for vocabulary in (ANIMAL, ACTION):
        found = [i for side in vocabulary for i, w in enumerate(side)
                 for token in words if token == w]
        result.append(found[0] if len(found) == 1 else -1)
    return tuple(result)


@dataclass
class Panel:
    ids: np.ndarray
    pieces: list
    texts: tuple
    audit: dict

    def text(self, ids):
        if len(ids) != 8 or not np.issubdtype(ids.dtype, np.integer):
            return ''
        if min(ids) < 0 or max(ids) >= len(self.pieces):
            return ''
        try:
            return b''.join(self.pieces[k] for k in ids).decode()
        except UnicodeDecodeError:
            return ''

    def parse(self, ids):
        return np.asarray([markers(self.text(row)) for row in ids], dtype=np.int64)


def build(f257, cache):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(s) for s in load(f257/'pieces.json')]
    lookup = {s:i for i,s in enumerate(pieces)}
    assert len(lookup) == tok.get_vocab_size() == 10000
    texts = render()
    ids = np.empty((len(texts),8), dtype=np.int64)
    for i, s in enumerate(texts):
        want = [lookup[(' '+w).encode()] for w in s[:-1].split()]+[lookup[b'.']]
        assert tok.encode(s, add_special_tokens=False).ids == want and len(want) == 8
        assert b''.join(pieces[k] for k in want) == s.encode()
        ids[i] = want
    assert len(np.unique(ids, axis=0)) == len(ids)
    for i, (_,frame,a,v) in enumerate(LABELS):
        x, y = [pieces[k].decode().strip() for k in ids[i,POS[frame]]]
        side = int(frame >= 2)
        assert (x,y) == (ANIMAL[side][a],ACTION[side][v])
    expected = load(f257/'setup.json')['inputs']['train']['sha']
    train = training_scan(cache/'train.bin', texts, expected)
    audit = dict(strings=len(ids), main=MAIN.size, themes=EXTRA.size, train=train,
                 text=sha256('\n'.join(texts).encode()).hexdigest(), ids=sha256(ids).hexdigest())
    return Panel(ids, pieces, texts, audit)


@dataclass
class Search:
    q: np.ndarray
    candidates: np.ndarray
    truth: np.ndarray
    actors: np.ndarray
    forward: np.ndarray
    primary: np.ndarray
    strata: dict


def searches():
    actor, a, b, reverse, noun, verb = np.indices((16,2,4,2,4,4)).reshape(6,-1)
    b = b+2
    src, dst = np.where(reverse,b,a), np.where(reverse,a,b)
    q = MAIN[actor,src,noun,verb]
    gallery = MAIN[actor,dst]
    out = {}
    for axis, kind in enumerate(('animal','action')):
        target, fixed = (noun,verb) if axis == 0 else (verb,noun)
        k = np.repeat(np.arange(len(q)),3)
        other = ((fixed[:,None]+np.arange(1,4))%4).ravel()
        choices = gallery[k,:,other] if axis == 0 else gallery[k,other,:]
        across = (POS[a,axis]//4 != POS[b,axis]//4)[k]
        passive = (b[k] >= 4)
        primary = passive & across
        if axis == 1:
            primary &= (a[k] == 1) & (b[k] == 4)
        out[kind] = Search(q[k], choices, target[k], actor[k], reverse[k] == 0, primary,
                           dict(active=~passive, passive=passive, same_half=~across,
                                opposite_half=across, passive_across=passive & across,
                                active_across=~passive & across, passive_same=passive & ~across,
                                active_same=~passive & ~across))
    out['joint'] = Search(q, gallery.reshape(-1,16), 4*noun+verb, actor, reverse == 0,
                          (a == 1) & (b == 4), dict(active=b < 4, passive=b >= 4))
    i, a, b, rev, theme = np.indices((16,2,2,2,4)).reshape(5,-1)
    b = b+2
    out['theme'] = Search(EXTRA[i,np.where(rev,b,a),theme], EXTRA[i,np.where(rev,a,b)],
                          theme, i, rev == 0, np.ones(len(i),dtype=bool), {})
    return out


def cosine(x, y=None):
    """FP64 cosine after external centering. A zero query ties the whole gallery."""
    def rows(z):
        v = np.asarray(z, dtype=np.float64).reshape(len(z),-1)
        assert np.isfinite(v).all()
        length = np.linalg.norm(v, axis=1, keepdims=True)
        return v/np.where(length > 0, length, 1.)
    a = rows(x)
    return a @ (a if y is None else rows(y)).T


def vote(scores):
    assert scores.ndim == 2 and np.isfinite(scores).all()
    tied = scores >= scores.max(axis=1,keepdims=True)-TOL
    return tied/tied.sum(axis=1,keepdims=True)


def interval(means):
    assert means.shape == (16,) and np.isfinite(means).all()
    lo, hi = np.quantile(means[DRAWS].mean(axis=1), [.025,.975])
    return dict(estimate=float(means.mean()), ci95=[float(lo),float(hi)])


def clustered(values, actors):
    counts = np.bincount(actors, minlength=16)
    assert counts.min() > 0 and counts.min() == counts.max()
    return np.bincount(actors,weights=values,minlength=16)/counts


def mapping(s, weights):
    """Orient all votes A -> B before ranking the 24 cross-word assignments."""
    keep = s.primary
    t, w = s.truth[keep], weights[keep]
    left = s.forward[keep]
    matrix = np.zeros((4,4))
    np.add.at(matrix,t[left],w[left])
    np.add.at(matrix.T,t[~left],w[~left])
    matrix /= len(t)
    totals = np.array([matrix[np.arange(4),perm].sum() for perm in permutations(range(4))])
    assert abs(totals[0]-w[np.arange(len(w)),t].mean()) < 1e-10
    return dict(rank=1+int((totals>totals[0]+TOL).sum()),
                tied=int((np.abs(totals-totals[0])<=TOL).sum()), matrix=matrix.tolist(),
                scores=totals.tolist())


def score(s, similarities, tags=None):
    """Fractional top-one credit, with joint recovery measured on the correct candidate."""
    w = vote(similarities)
    n, width = w.shape
    hits = w[np.arange(n),s.truth]
    linked = None
    if tags is not None:
        linked = tags[s.candidates] == s.truth[:,None]
        right = linked[np.arange(n),s.truth]

    def group(m):
        actors = s.actors[m]
        values = hits[m]
        def ci(x):
            return interval(clustered(x, actors))
        item = dict(n=len(values), **ci(values), strict=int((values==1).sum()),
                    ties=int((w[m].max(axis=1)<1).sum()))
        if linked is not None:
            recovered = values*right[m]
            base = right[m]/width
            item.update(joint=float(recovered.mean()), uniform=float(base.mean()),
                        decoded=float((w[m]*linked[m]).sum(axis=1).mean()),
                        gain=ci(recovered-base))
        if width == 16:
            a = (np.arange(16)//4 == s.truth[m,None]//4)
            b = (np.arange(16)%4 == s.truth[m,None]%4)
            for key, mask in [('animal_only', a & ~b), ('action_only', b & ~a),
                              ('neither', ~a & ~b)]:
                item[key] = float((mask*w[m]).sum(axis=1).mean())
        return item

    out = dict(primary=group(s.primary), all=group(np.ones(n,dtype=bool)),
               forward=group(s.forward), backward=group(~s.forward),
               primary_forward=group(s.primary & s.forward),
               primary_backward=group(s.primary & ~s.forward))
    out['pairs'] = clustered(hits[s.primary],s.actors[s.primary]).tolist()
    out.update({name:group(mask) for name,mask in s.strata.items()})
    if width == 4:
        out['mapping'] = mapping(s,w)
        out['classes'] = [group(s.primary & (s.truth == k)) for k in range(4)]
        # Remove the held-out class from both sides. Chance becomes one third.
        out['leave_out'] = []
        for k in range(4):
            keep = s.primary & (s.truth != k)
            remaining = vote(np.delete(similarities[keep],k,axis=1))
            labels = s.truth[keep]-(s.truth[keep]>k)
            out['leave_out'].append(float(remaining[np.arange(len(labels)),labels].mean()))
    return out


def lexical(p, frequencies, tasks):
    """ID and spelling controls plus distances in smoothed log training frequency."""
    docs = [s.lower() for s in p.texts]
    words = [set(s[:-1].split()) for s in docs]
    grams = [{s[j:j+3] for j in range(len(s)-2)} for s in docs]
    counts = np.log1p(np.asarray(frequencies, dtype=np.float64)[p.ids])
    ordered = np.sort(counts,axis=1)
    controls = {k:{} for k in ('surface','aligned','trigrams','frequency','target_frequency')}
    for kind, s in tasks.items():
        q, c = s.q[:,None], s.candidates
        for label, sets in [('surface',words),('trigrams',grams)]:
            sim = np.fromiter((len(sets[i]&sets[j])/len(sets[i]|sets[j])
                               for i,row in zip(s.q,c,strict=True) for j in row), dtype=np.float64)
            controls[label][kind] = score(s,sim.reshape(c.shape))
        controls['aligned'][kind] = score(s,(p.ids[q] == p.ids[c]).mean(axis=2))
        controls['frequency'][kind] = score(s,-np.abs(ordered[q]-ordered[c]).mean(axis=2))
        if kind in ('animal','action'):
            axis = int(kind == 'action')
            z = counts[np.arange(len(LABELS)),POS[LABELS[:,1],axis]]
            controls['target_frequency'][kind] = score(s,-np.abs(z[q]-z[c]))
    return controls


def direct(p, raw, labels):
    hits = (labels[:len(LABELS)] == LABELS[:,2:])
    match = raw['decoded'] == p.ids
    result = dict(animal=float(hits[:,0].mean()), action=float(hits[:,1].mean()),
                  both=float(hits.all(axis=1).mean()), token=float(match[:1536].mean()),
                  exact=float(match[:1536].all(axis=1).mean()),
                  theme_exact=float(match[1536:].all(axis=1).mean()))
    for axis,kind in enumerate(('animal','action')):
        result[kind+'_classes'] = [float(hits[LABELS[:,2+axis]==k,axis].mean()) for k in range(4)]
        result[kind+'_invalid'] = int((labels[:1536,axis]<0).sum())
    # Distinguish any two different strings from collisions between *different labels*.
    for key,rows in [('main',slice(0,1536)),('themes',slice(1536,None))]:
        x = np.ascontiguousarray(raw['wire'][rows])
        _, mapping, counts = np.unique(x.view(f'V{x.shape[1]}').ravel(),
                                       return_counts=True, return_inverse=True)
        d = result[key+'_wire'] = dict(n=len(x), unique=len(counts),
                                        repeated=int((counts>1).sum()), top=int(counts.max()))
        bank = LABELS[:,2:] if key=='main' else np.arange(256).reshape(-1,1)%4
        for kind,axis in zip((('animal','action') if key=='main' else ('theme',)),bank.T,strict=True):
            per_code = np.bincount(np.unique(mapping*4+axis)//4)
            d[kind+'_collisions'] = int((per_code>1).sum())
    return result


def examples(p, s, values, decoded):
    """Four preselected examples per task, both directions, at fixed name indices."""
    result = []
    for i in range(4):
        mask = s.primary & (s.actors == i) & (s.forward == (i%2 == 0))
        row = int(np.flatnonzero(mask & (s.truth == i))[0])
        q, c = s.q[row], s.candidates[row]
        winners = np.flatnonzero(values[row] >= values[row].max()-TOL)
        result.append(dict(row=row, query_id=int(q), candidate_ids=c.tolist(), nearest=winners.tolist(),
                           query=p.texts[q], correct=int(s.truth[row]),
                           candidates=[p.texts[k] for k in c],
                           cosine=values[row].tolist(),
                           query_decode=p.text(decoded[q]),
                           decodes=[p.text(decoded[k]) for k in c]))
    return result


def report(p, raw, tasks):
    """Extract controls separately. The main similarity gets only the wire readout."""
    output = {}
    def evaluate(key, sim, tags=None):
        result = {}
        for kind, s in tasks.items():
            scores = sim[s.q[:,None],s.candidates]
            result[kind] = score(s,scores, None if tags is None else tags.get(kind))
            if key == 'message':
                result[kind]['examples'] = examples(p,s,scores,raw['decoded'])
        output[key] = result

    if 'wire' in raw:
        marks = p.parse(raw['decoded'])
        both = np.where((marks >= 0).all(axis=1),marks[:,0]*4+marks[:,1],-1)
        tags = dict(animal=marks[:,0], action=marks[:,1], joint=both)
        z = raw['vectors']-raw['center']
        output['direct'] = direct(p,raw,marks)
        evaluate('message',cosine(z),tags)
        evaluate('swapped',cosine(z,z[:,::-1]),tags)
    inputs = raw['inputs']
    evaluate('input',cosine(inputs.mean(axis=1,dtype=np.float64)-raw['input_center']))
    evaluate('context',cosine(raw['context']-raw['context_center']))
    output['word'] = {}
    for axis,kind in enumerate(('animal','action')):
        s = tasks[kind]
        z = inputs[np.arange(len(LABELS)),POS[LABELS[:,1],axis]]-raw['input_center']
        sim = cosine(z)
        output['word'][kind] = score(s,sim[s.q[:,None],s.candidates])
    if 'message' in output:
        output['gains'] = {key:paired(output['message'],output[key])
                           for key in ('input','context','word','swapped')}
        output['animal_checks'] = qualification(output)
        output['animal_checks']['added_over_controls'] = all(
            output['gains'][key]['animal']['ci95'][0] > 0 for key in ('word','context'))
    return output


def paired(a, b):
    """Pair whole name groups, preserving all their frames and directions."""
    return {kind:interval(np.asarray(a[kind]['pairs'])-other['pairs'])
            for kind,other in b.items() if kind in a}


def qualification(arm):
    a = arm['message']['animal']
    p = a['primary']
    ok = (p['estimate'] >= .40 and p['ci95'][0] > .25 and
          min(a[k]['estimate'] for k in ('primary_forward','primary_backward')) > .25)
    return dict(geometry=ok, positive_decoded_gain=p['gain']['ci95'][0] > 0)


def decision(arms):
    return 'success' if all(qualification(arms['Vector']).values()) else 'negative'


def qualify(p, tasks):
    known = p.parse(p.ids[:len(LABELS)])
    np.testing.assert_array_equal(known, LABELS[:,2:])
    assert markers('the cat and the dog') == (-1,-1)
    assert markers('saw and rescued') == (-1,-1)
    assert markers('cat cat saw saw') == (-1,-1)
    assert markers('category sawdust') == (-1,-1)
    assert markers('the kitten was frightened') == (0,3)
    broken = p.ids[:2].copy()
    broken[0,-1], broken[1,0] = -1, 10000
    assert (p.parse(broken)==-1).all()
    for axis, kind in enumerate(('animal','action')):
        s = tasks[kind]
        labels = known[:,axis]
        assert np.array_equal(labels[s.q],s.truth)
        assert np.all(labels[s.candidates] == np.arange(4))
        assert np.all(known[s.q,None,1-axis] != known[s.candidates,1-axis])
        answers = labels[s.candidates] == labels[s.q,None]
        oracle = score(s,answers.astype(float),labels)
        assert oracle['all']['estimate'] == 1 and oracle['primary']['gain']['estimate'] == .75
        assert score(s,np.roll(answers,1,axis=1).astype(float))['all']['estimate'] == 0
        tied = score(s,np.zeros(answers.shape))
        assert tied['all']['estimate'] == .25 and tied['all']['ties'] == len(s.q)
    assert [tasks[k].primary.sum() for k in ('animal','action')] == [3072,1536]
    return dict(oracle=1., tied=.25, deranged=0., markers=len(known))
