"""F309. Independent CPU recount of the 768 selected windows, balance and all exclusion tests."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer
import tokenizers

from audit257 import digest, load
from story_corpus import BASE
from subword_holdout import FORMS, STOP

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00297-subword-categories.json'
PINS = {257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
        268:'784863def2605595acfcc7643540f2cead8935b3f37f6eeb5cbc21ca520493d1',
        278:'01501d0615df982250854f3f46538e6b8c62e32e100b3071e8fc98bbc163421d',
        281:'e0409a96922a7f3901469ff22606c53c86776405744d5d602703b42876cd9316'}
WORDS = '''car truck train boat hat coat dress shirt piano guitar violin drum chair table bed couch
bread cake sandwich pizza rain snow wind storm brother sister mommy grandma spoon bowl fork knife'''.split()
PLURAL = '''cars trucks trains boats hats coats dresses shirts pianos guitars violins drums chairs tables beds couches
breads cakes sandwiches pizzas rains snows winds storms brothers sisters mommies grandmas spoons bowls forks knives'''.split()
GROUPS = ['Vehicles','Clothing','Instruments','Furniture','Prepared food','Weather','Family','Tableware']
PREFIX = set('''a an the his her my our their your its this that some any one blue red green pink yellow new old
favorite big small tiny little wooden pretty beautiful funny lovely nice warm soft shiny yummy delicious heavy
strong loud quiet bright special brown white black fast long hot cold'''.split())
SHAPE = (48,2,8)


def bind(out,paths):
    manifest = load(out/'setup.json')
    scores = load(out/'scores.json')
    assert scores == load(out/'verified.json') and scores['setup'] == digest(out/'setup.json')
    assert scores['raw'] == digest(out/'panel.npz') and scores['review'] == digest(out/'review.txt')
    assert manifest['spec_sha256'] == digest(SPEC)
    spec = load(SPEC)
    assert digest(SPEC.with_suffix('.md')) == spec['plan_sha256']
    assert manifest['seed'] == 3091 and manifest['numpy'] == np.__version__
    assert manifest['tokenizers'] == tokenizers.__version__
    assert digest(Path(tokenizers.tokenizers.__file__)) == manifest['library']
    expected = spec['input']+spec['control']+spec['measurement']
    for ref,r in zip(expected,manifest['observations'],strict=True):
        assert r['group'] == ref['group'] and r['metric'] == ref['metric'] == 'errors'
        assert r['value'] == ref['limit'] == 0 and r['count'] >= ref['min_count']
    modules = {'audit309','subword_categories','test_subword_categories','subword_holdout',
               'story_corpus','audit257'}
    assert set(manifest['code']) == modules
    assert all(digest(HERE/(m+'.py')) == manifest['code'][m] for m in modules)
    studies,meta = {},{}
    for n,path in paths.items():
        assert digest(path/'verified.json') == manifest[f'f{n}'] == PINS[n]
        d = studies[n] = load(path/'scores.json')
        assert d == load(path/'verified.json') and d['decision'] == 'success'
        assert d['setup'] == digest(path/'setup.json')
        meta[n] = load(path/'setup.json')
    for name in ('pieces.json','tokenizer.json'):
        assert digest(paths[257]/name) == meta[257]['artifacts'][name]
    assert digest(paths[257]/'train.bin') == studies[257]['splits']['train']['sha']
    assert digest(paths[281]/'pairs.npz') == studies[281]['raw']
    assert set(manifest['shards']) == {f'data{j}.json' for j in range(30,33)}
    assert manifest['shards'] == meta[268]['shards']
    assert manifest['excluded'] == meta[268]['excluded']
    assert set(manifest['excluded']) == {f'data{i:02d}.json' for i in [*range(25),49]}
    old = {r['doc'] for g in studies[268]['report']+studies[268]['pilot'] for r in g}
    other = {r['doc'] for batch in studies[278]['records'].values() for e in batch for r in e['rows']}
    assert len(old) == 528 and other.isdisjoint(old)
    bans = set(meta[268]['prior']) | old | other
    assert manifest['prior'] == sorted(bans)
    return manifest,scores


def roots(word):
    """Reimplement F268's screening with the same stop and irregular-word lists."""
    if word in STOP:
        return set()
    forms = {word,FORMS.get(word,word)}
    for suffix in ('ied','ies','ly','est','er','ing','ed','es','s'):
        if word.endswith(suffix) and len(word) >= 2+len(suffix):
            stem = word.removesuffix(suffix)
            forms |= {stem,stem+'e'}
            if stem[-2] == stem[-1]:
                forms.add(stem[:-1])
            if suffix[0] == 'i':
                forms.add(stem+'y')
    return forms-STOP


def valid_cut(text,k):
    if k == 0 or k == len(text):
        return True
    return not re.fullmatch(r"(?:\w[\w'’-]|['’-]\w)",text[k-1:k+1])


def profile(text,word):
    assert text.isascii()
    all_words = list(re.finditer('[A-Za-z]+',text))
    marks = [m for m in all_words if m[0].lower() in WORDS+PLURAL]
    assert len(marks) == 1 and marks[0][0] == word
    a = marks[0].start()
    assert text[a-1:a] == ' ' and valid_cut(text,marks[0].end())
    previous = re.search(r'\b[a-zA-Z]+ \Z',text[:a])
    assert previous and previous[0].strip().lower() in PREFIX
    stems = set()
    for match in all_words:
        if match.start() != a:
            stems.update(roots(match[0].lower()))
    assert stems
    return stems


def verify_layout(panel,pieces,manifest,scores):
    required = {'ids','pos','markers','neutral','word','shard','row','start','offset','doc','text'}
    assert set(panel) == required
    for k in required-{'markers','neutral','ids'}:
        assert panel[k].shape == SHAPE
        if k not in ('text','doc'):
            assert panel[k].dtype == np.dtype('<i8')
    ids,markers,neutral = panel['ids'],panel['markers'],panel['neutral']
    assert ids.shape == (48,2,8,16) and ids.dtype == np.dtype('<u2') and ids.max()<10000
    assert markers.shape == (8,4) and markers.dtype == np.dtype('<i8')
    assert neutral.shape == () and neutral.dtype == np.dtype('<i8')
    assert markers.tolist() == manifest['markers'] and int(neutral) == manifest['neutral']
    assert 0 <= int(neutral) < 10000 and markers.min() >= 0 and markers.max() < 10000
    assert len(set(pieces)) == len(pieces) == 10000
    assert [(pieces[int(v)]).decode() for v in [*markers.flat,neutral]] == [' '+w for w in WORDS+['thing']]
    docs = set(panel['doc'].flat)
    assert len(docs) == scores['documents'] == 768 and docs.isdisjoint(manifest['prior'])
    assert len(set(zip(panel['shard'].flat,panel['row'].flat))) == 768
    assert set(panel['shard'].flat) <= {30,31,32}
    assert all(panel[k].min() >= 0 for k in ('row','start','offset','word'))
    assert panel['word'].max()<4 and scores['galleries'] == 48
    assert len(set(panel['text'].flat)) == 768
    rng = np.random.default_rng(3091)
    base = [(a,b) for a in range(4) for b in range(4) if a != b]
    for c in range(8):
        for parity in (0,1):
            order = rng.permutation(24)
            expected = [base[k%12] for k in order]
            actual = [tuple(panel['word'][g,:,c].tolist()) for g in range(parity,48,2)]
            assert actual == expected and Counter(actual) == Counter(base*2)
    seen,masked,surfaces = set(),set(),set()
    lines = ['F309 · Open TinyStories windows · token positions start at zero']
    counts = Counter()
    for g in range(48):
        lines.append(f'\nGallery {g+1:02d}')
        context = [set(),set()]
        for side in range(2):
            for c,label in enumerate(GROUPS):
                k = (g,side,c)
                p = int(panel['pos'][k])
                assert p == (11 if side ^ (g%2) else 4)
                w = int(panel['word'][k])
                marker = WORDS[4*c+w]
                counts[marker,p] += 1
                row = ids[k]
                assert row[p] == markers[c,w]
                text = b''.join(pieces[t] for t in row).decode('ascii')
                assert text == panel['text'][k]
                before = b''.join(pieces[t] for t in row[:p]).decode()
                assert text[len(before):].startswith(' '+marker)
                context[side] |= profile(text,marker)
                seen.add(bytes(row))
                z = row.copy()
                z[p] = neutral
                masked.add(bytes(z))
                surfaces.add(b''.join(pieces[j] for j in z))
                lines.append(f'{"AB"[side]}  {label:<14}  {marker:<9}  @{p:2d}  {json.dumps(text)}')
        assert context[0].isdisjoint(context[1])
    assert len(seen) == len(masked) == len(surfaces) == scores['masked'] == 768
    assert counts == Counter({(w,p):12 for w in WORDS for p in (4,11)})
    support = scores['support']
    assert support['backtracks'] >= 0 and set(support['documents']) == set(WORDS)
    assert all(support['documents'][w][str(p)] >= count for (w,p),count in counts.items())
    assert support['candidates'] >= sum(sum(d.values()) for d in support['documents'].values())
    return '\n'.join(lines)+'\n'


def identity(story):
    return sha256(' '.join(story.casefold().split()).encode('utf8')).hexdigest()


def verify_source(panel,manifest,tok,pieces):
    selected = set(panel['doc'].flat)
    for name,h in manifest['excluded'].items():
        assert digest(BASE/name) == h
        assert selected.isdisjoint(identity(x['story']) for x in load(BASE/name))
    checked = set()
    for shard in (30,31,32):
        name = f'data{shard}.json'
        assert digest(BASE/name) == manifest['shards'][name]
        stories = load(BASE/name)
        for k in zip(*np.nonzero(panel['shard'] == shard)):
            story = stories[panel['row'][k]]['story'].strip()
            name_hash = identity(story)
            assert name_hash == panel['doc'][k] and name_hash not in checked
            checked.add(name_hash)
            source = tok.encode(story).ids
            i,p = int(panel['start'][k]),int(panel['pos'][k])
            seq = source[i:i+16]
            assert seq == panel['ids'][k].tolist()
            before = b''.join(pieces[t] for t in source[:i]).decode()
            line = b''.join(pieces[t] for t in seq).decode()
            after = b''.join(pieces[t] for t in source[i+16:]).decode()
            assert before+line+after == story and len(before) == panel['offset'][k]
            assert valid_cut(story,len(before)) and valid_cut(story,len(before)+len(line))
            assert line == panel['text'][k] and tok.encode(line).ids == seq
            assert tok.decode(seq) == line and tok.encode(pieces[seq[p]].decode()).ids == [seq[p]]
            seq[p] = int(panel['neutral'])
            assert pieces[seq[p]] == b' thing'
            assert tok.encode(tok.decode(seq)).ids == seq
        del stories
    assert checked == selected


def find_hits(f257,f281,rows,chunk=1<<21):
    """Filter on first and last IDs, then compare each surviving candidate exactly."""
    wanted = {tuple(seq):j for j,seq in enumerate(rows)}
    assert len(wanted) == len(rows)
    names = ('F257','Passage','Boundary','Next','Synopsis')
    # The filters can have collisions. Exact 16-ID tuple equality decides each surviving hit.
    def code(x,i,j):
        return (x[...,i].astype('u4')*10000+x[...,j]) % (1<<20)
    flags = np.zeros(1<<20,dtype=bool)
    middle = np.zeros_like(flags)
    flags[code(rows,0,-1)] = True
    middle[code(rows,6,10)] = True
    totals = Counter()
    hits = {field:set() for field in names}

    def check(name,batch):
        totals[name] += batch.size//16
        ends = batch[flags[code(batch,0,-1)]]
        seqs = ends[middle[code(ends,6,10)]]
        hits[name].update(wanted[seq] for row in seqs if (seq:=tuple(row)) in wanted)

    sliding = np.lib.stride_tricks.sliding_window_view
    stream = np.memmap(f257/'train.bin',dtype='<u2',mode='r')
    for i in range(0,len(stream)-15,chunk):
        check('F257',sliding(stream[i:i+chunk+15],16))
    assert totals['F257'] == len(stream)-15
    with np.load(f281/'pairs.npz',allow_pickle=False) as f:
        p,n,q = (f[key].reshape(-1,width) for key,width in [('Passage',64),('Next',16),('Synopsis',16)])
        assert len(p) == len(n) == len(q)
        for i in range(0,len(p),4096):
            j = i+4096
            seq = np.column_stack([p[i:j],n[i:j]])
            run = sliding(seq,16,axis=1)
            check('Passage',run[:,:49])
            check('Boundary',run[:,49:64])
            check('Next',run[:,64:])
            check('Synopsis',q[i:j])
    assert sum(totals[n] for n in names[1:]) == 66*len(p)
    return {n:dict(starts=totals[n],hits=sorted(hits[n])) for n in names}


def audit(out,f257,f268,f278,f281):
    manifest,scores = bind(out,{257:f257,268:f268,278:f278,281:f281})
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(t) for t in load(f257/'pieces.json')]
    with np.load(out/'panel.npz',allow_pickle=False) as f:
        panel = {k:f[k] for k in f.files}
    preview = verify_layout(panel,pieces,manifest,scores)
    assert (out/'review.txt').read_bytes() == preview.encode('utf-8')
    verify_source(panel,manifest,tok,pieces)
    train = find_hits(f257,f281,panel['ids'].reshape(-1,16))
    assert train == scores['training']
    ok = not any(q['hits'] for q in train.values())
    assert scores['decision'] == ('success' if ok else 'negative')
    if not ok:
        raise ValueError(f'F309 blocked by exact training matches {train}')
    print('F309 independently checked 48 galleries, 768 unique documents and masked windows,',
          sum(item['starts'] for item in train.values()),'training starts. No exact hits.')


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 6
    audit(*map(Path,sys.argv[1:]))
