"""F103. Secondary diagnostic. Show only one writing per prompt to each new reader."""
from pathlib import Path
import json
import random
import sys


def paired(writing):
    arms = ('tree.1','solo136','real')
    prompts = [s[-80:] for s in writing['prompts']]
    text = [writing['arms'][arm]['text'] for arm in arms[:2]]+[writing['real']]
    rng = random.Random(2942)
    pairs = []
    for sep in (' ', '\n'):
        indices = [i for i,p in enumerate(prompts) if p[-1]==sep]
        assert len(indices)==50
        rng.shuffle(indices)
        pairs.extend(zip(indices[::2],indices[1::2]))
    rng.shuffle(pairs)
    result = {}
    for reader in range(3):
        rows = []
        for step,(a,b) in enumerate(pairs):
            k = (step+reader)%3
            side = rng.choice('AB')
            x,y = (a,b) if side=='A' else (b,a)
            row = '|'.join((prompts[a],prompts[b],text[k][x],text[k][y])).replace('\n',r'\n')
            rows.append((row,[arms[k],a,b,side]))
        rng.shuffle(rows)
        result[reader] = rows
    return result


def run(out,grade):
    rows = paired(json.loads((out/'writing.json').read_text()))
    dest = out/'match'
    dest.mkdir(exist_ok=True)
    accuracy,keys = {},{}
    for r,pack in rows.items():
        assert sorted(j for _,(_,a,b,_) in pack for j in (a,b))==list(range(100))
        path = dest/f'reader{r}.txt'
        packet = ''.join(f'{i+1:02}|{s}\n' for i,(s,_) in enumerate(pack))
        keys[r] = [k for _,k in pack]
        if grade:
            assert path.read_text()==packet
            answers = ''.join(path.with_suffix('.ratings').read_text().split())
            assert len(answers)==len(pack)==50 and set(answers)<=set('AB')
            for answer,(arm,a,b,side) in zip(answers,keys[r]):
                accuracy.setdefault(arm,[]).append(int(answer==side))
        else:
            path.write_text(packet)
    if grade:
        assert all(len(q)==50 for q in accuracy.values())
        result = {k:sum(q) for k,q in accuracy.items()}
        print('Correct matches of 50 pairs',result)
        (out/'match.json').write_text(json.dumps(dict(correct=result,key=keys),indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]),'--grade' in sys.argv)
