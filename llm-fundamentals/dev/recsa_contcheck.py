"""F543. Re-read each open story and check every paired suffix and earlier source."""
import numpy as np
from tokenizers import Tokenizer
import recsa_contstory as src
from audit257 import digest,load

EQ = np.testing.assert_array_equal


def separate(rows,root):
    previous = src.path(root,520)
    cfg = load(previous/'setup.json')
    assert digest(previous/'setup.json')==load(previous/'verified.json')['setup']
    assert cfg['offsets']['positive'][1]<130_000_000
    assert 300_000_000<=cfg['offsets']['negative'][0]<cfg['offsets']['negative'][1]<310_000_000
    with np.load(root/src.F534/'train.npz') as v:
        assert v['pairs'].max()+24<276_000_000
        assert v['offset'].min()-24>300_000_000 and v['offset'].max()+24<351_000_000
    rerank = root/'exp_00522/001_rerank'
    assert digest(rerank/'lists.npz')==load(rerank/'verified.json')['lists']
    with np.load(rerank/'lists.npz') as v:
        for k in ('source','pairs'):
            local = v[k]
            assert ((local+24<276_000_000)|((local-24>=295_000_000)&(local+24<351_000_000))).all()
    starts = np.array([r['start'] for r in rows])
    assert min(np.diff(starts))>=16385
    assert starts[0]==276_000_000 and starts[1088]==351_000_000
    assert starts[1087]+16385<294_000_000 and starts[-1]+16385<369_000_000
    return digest(rerank/'lists.npz')


def check(out,root,panel,lex):
    rows = load(out/'rows.json')
    n = src.PILOT+src.REPORT
    assert len(rows)==n
    rerank = separate(rows,root)
    current = {r['doc'] for r in rows}
    assert len(current)==n and current.isdisjoint(r['doc'] for r in load(root/src.F534/'rows.json'))
    assert [r['shard'] for r in rows]==[src.SHARDS[i%3] for i in range(n)]
    for chunk in (rows[:src.PILOT],rows[src.PILOT:]):
        for width in src.DURATIONS:
            assert sum(r['width']==width for r in chunk)==len(chunk)//4
    f257 = src.path(root,257)
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    ends = src.endings(f257)
    text = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    info = load(out/'source.json')
    assert digest(out/'panel.npz')==info['panel'] and digest(out/'rows.json')==info['rows']
    for name,h in src.shard_info(root).items():
        assert info['shards'][name]==digest(src.BASE/name)==h
    for shard in src.SHARDS:
        docs = load(src.BASE/f'data{shard}.json')
        for i,r in enumerate(rows):
            if r['shard']!=shard:
                continue
            story = docs[r['index']]['story'].strip()
            assert src.canonical(story).hex()==r['doc']
            doc = np.asarray(tok.encode(story,add_special_tokens=False).ids)
            assert 225<=len(doc)==r['length']<=512
            cut = max(j for j in range(64,len(doc)-159) if ends[doc[j-1]])
            assert cut==r['cut']
            split,removed,original = [panel[g][i] for g in src.GROUPS]
            f = text[r['start']:r['start']+16385]
            p = len(original)-len(doc)
            a,b = panel['source'][i]
            assert a==r['first']==p-r['width'] and b==a+cut
            assert a>24 and b<src.BANK
            EQ(original[p:],doc)
            assert split[a-1]==original[p-1]==2311
            EQ(original[:p-1],f[:p-1])
            EQ(removed[:p+cut],f[:p+cut])
            EQ(removed[p+cut:],doc[cut:])
            EQ(split[:a-1],f[:a-1])
            EQ(split[a:b],doc[:cut])
            EQ(split[b:],removed[b:])
            EQ(panel['target'][i],doc[-128:])
            # The event label uses the last matching complete center in the
            # retained prefix. It cannot be used to select a story or search.
            event = {}
            for j in range(cut-24):
                if lex['target'][doc[j]] and lex['complete'][doc[j+1]]:
                    event[doc[j]] = a+j
            labels = [event.get(doc[j],-1) if j+1==len(doc) or lex['complete'][doc[j+1]] else -1
                      for j in range(len(doc)-128,len(doc))]
            EQ(panel['cue'][i],labels)
        del docs
    EQ(panel['Interrupted'][:,-160:],panel['Intact'][:,-160:])
    EQ(panel['Interrupted'][:,-160:],panel['Removed'][:,-160:])
    EQ(panel['Removed'][:,:src.BANK],panel['Intact'][:,:src.BANK])
    assert len(set(map(bytes,panel['target'])))==n
    freq = np.array(load(f257/'verified.json')['splits']['train']['frequencies'])
    assert not src.corpus_matches(text,{'suffix':panel['target']},freq)['suffix'].any()
    rep = panel['cue']>=0
    EQ(panel['held'],lex['held'][panel['target']]&rep)
    events = rep[src.PILOT:]
    assert events.sum()>=2000 and events.any(1).sum()>=800 and rep[:src.PILOT].any(1).sum()>=64
    print('F543 checked all source stories, placements, target windows and repeat labels',flush=True)
    return dict(events=int(events.sum()),stories=int(events.any(1).sum()),f522=rerank)
