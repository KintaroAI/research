"""F268. Recheck the selected stories and positions without using the selector."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest,load
from story_corpus import BASE
from subword_holdout import STOP,context


def audit(out,corpus,deep,transfer,cache):
    setup = load(out/'setup.json')
    s = load(out/'scores.json')
    assert s==load(out/'verified.json') and s['setup']==digest(out/'setup.json')
    here = Path(__file__).resolve().parent
    spec = here.parent/'tasks/00256-subword-holdout.json'
    assert setup['spec_sha256']==digest(spec)
    assert all(digest(here/(name+'.py'))==value for name,value in setup['code'].items())
    assert [o['value'] for o in setup['observations']]==[0]*6
    assert setup['f257']==digest(corpus/'verified.json')
    assert setup['f235']==digest(deep/'setup.json') and setup['f242']==digest(transfer/'setup.json')
    assert digest(cache/'manifest.json')==load(corpus/'setup.json')['manifest']
    assert load(cache/'manifest.json')['shards'].items() <= setup['excluded'].items()
    assert sorted(setup['excluded'])==[f'data{i:02d}.json' for i in [*range(25),49]]
    blocked = {r['doc'] for f in (deep,transfer) for field in ('rows','pilot')
               for r in load(f/'setup.json')[field]}
    assert sorted(blocked)==setup['prior']
    groups = s['pilot']+s['report']
    assert len(groups)<=66 and len(s['pilot'])==min(2,len(groups))
    assert s['decision']==('success' if len(groups)==66 else 'negative')
    assert (out/'review.txt').read_text()==''.join(
        ' / '.join(r['text'].strip() for r in g)+'\n' for g in groups)
    words = 'cat dog rabbit horse kitten puppy bunny pony'.split()
    pieces = [bytes.fromhex(v) for v in load(corpus/'pieces.json')]
    tok = Tokenizer.from_file(str(corpus/'tokenizer.json'))
    docs, phrases, keys = set(),set(),set()
    overlaps = Counter()
    for j,g in enumerate(groups):
        assert [r['marker'] for r in g]==words
        for i,r in enumerate(g):
            tokens = r['text'].lower().split()
            k = 6 if (j+i//4)%2 else 3
            assert r['pos']==k and tokens[k]==words[i]
            assert len(tokens)==8 and len(r['ids'])==8
            assert re.fullmatch(r'( [a-zA-Z]+){8}',r['text'])
            assert sum(v in words for v in tokens)==1
            assert r['doc'] not in docs|blocked
            docs.add(r['doc'])
            assert b''.join(pieces[v] for v in r['ids'])==r['text'].encode()
            keys.add(np.array(r['ids'],dtype='<u2').tobytes())
            tokens[k] = '<X>'
            for p in range(3):
                a = ' '.join(tokens[p:p+6])
                assert a not in phrases
                phrases.add(a)
        for a in g[:4]:
            for b in g[4:]:
                assert not (context(a)&context(b))
                shared = set(a['text'].lower().split()) & set(b['text'].lower().split())
                assert shared<=STOP
                if j>=2:
                    overlaps.update(shared)
    assert dict(overlaps)==s['overlap'] and len(keys)==len(docs)==8*len(groups)
    found = set()
    assert sorted(setup['shards'])==[f'data{i}.json' for i in [30,31,32]]
    for name,want in setup['shards'].items():
        assert digest(BASE/name)==want
        stories = load(BASE/name)
        for r in (r for g in groups for r in g if r['shard']==name):
            text = stories[r['index']]['story'].strip()
            doc = sha256(' '.join(text.casefold().split()).encode()).hexdigest()
            assert r['doc']==doc
            found.add(doc)
            seq = tok.encode(text)
            i = r['start']
            assert seq.ids[i:i+8]==r['ids']
            l,h = seq.offsets[i][0], seq.offsets[i+7][1]
            assert r['offset']==l and text[l:h]==r['text']
            assert h==len(text) or not (text[h].isalpha() or text[h] in "'’-")
        del stories
    assert found==docs
    # Test every possible start including those crossing a chunk boundary.
    packed = np.memmap(corpus/'train.bin',dtype='<u2',mode='r')
    keep = np.zeros(10000,dtype=bool)
    keep[[pieces.index((' '+word).encode()) for word in words]] = True
    for i in range(0,len(packed)-7,2**21):
        part = packed[i:i+2**21+7]
        hits = np.nonzero(keep[part[3:-4]]|keep[part[6:-1]])[0]
        rows = np.lib.stride_tricks.sliding_window_view(part,8)[hits]
        assert keys.isdisjoint(x.tobytes() for x in rows)
    print('Verified',len(groups),'groups,',len(docs),'independent documents,',sum(overlaps.values()),
          'common-word coincidences, no exact training windows')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
