"""Independent F610 split reconstruction using F608's direct CPU audit utilities."""
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
import random
import re
from reading_audit import cuts, checked, lines


def verify(data, corpus, root, modes):
    old=checked(data/'exp_00413/001_freshnames/rows.json', 'a6fa79c28dac8700f85594c2fed409c0514c65d5bc830ccc4d107fa00e472001')
    panel=checked(data/'exp_00325/001_suffix/rows.json', 'b197672e510ca594ab4fc95113a073a0b1270877e4bd75a57cea373592aa6662')
    src=json.loads((data/'exp_00325/001_suffix/source.json').read_text())
    def key(s):
        return sha256(" ".join(s.casefold().split()).encode()).hexdigest()
    excluded=set(re.findall(r'"doc": "([0-9a-f]{64})"', json.dumps([old,panel])))
    assert len(excluded)==28385
    targets = {}
    background = {}
    plain = {}
    for n in range(36,42):
        shard = 'data%d.json'%n
        recs = checked(corpus/shard,src['shards'][shard])
        for i,row in enumerate(panel['names']):
            if row['shard']==shard:
                text=recs[row['index']]['story'].strip()
                assert key(text)==row['doc']
                targets[i]=text
        if n==36:
            for index, rec in enumerate(recs):
                text=rec['story'].strip()
                doc=key(text)
                if doc in excluded:continue
                excluded.add(doc)
                options=cuts(text)
                if options:
                    background[doc]=text
                    plain[doc]=options[0][0]
                if len(background)==4096:assert index==4573
                if len(background)==4096+65536:
                    assert index==70179
                    break
        del recs
    print('read',len(background),len(targets))
    for mode in modes:
        pilot=mode=='pilot'
        books=8 if pilot else 256
        pool=list(background)[:4096] if pilot else list(background)[4096:]
        qs=lines(root/mode/'queries.jsonl')
        docs=lines(root/mode/'docs.jsonl')
        wanted=[i for i in range(408) if (i%136<8)==pilot]
        assert wanted==[q['i'] for q in qs] and len(docs)==books*256
        # Reconstruct F608's selection by ranking eligible cuts in every story.
        need=Counter(tuple(panel['names'][i]['pair']) for i in wanted)
        foils=defaultdict(deque)
        assigned=set()
        for pair,count in sorted(need.items(),key=lambda info:info[1]):
            pat=re.compile(r'\b(?:'+'|'.join(pair)+r')\b',re.I)
            for doc in pool:
                if doc in assigned or not pat.search(background[doc]):continue
                for body,rest in cuts(background[doc]):
                    hits=pat.findall(body)
                    if len(hits)==1 and hits[0] in pair and len(foils[hits[0]])<count:
                        assigned.add(doc)
                        foils[hits[0]].append((doc,body))
                        break
                if all(len(foils[n])==count for n in pair):break
            assert all(len(foils[n])==count for n in pair)
        print(mode,'foils',len(assigned))
        rng=random.Random(6100+int(pilot))
        expected=[]
        for j,q in enumerate(qs):
            i=q['i']
            row=panel['names'][i]
            label='book-%03d'%(j%books)
            pair=row['pair']
            pat=re.compile(r'\b(?:'+'|'.join(pair)+r')\b',re.I)
            first, second=list(pat.finditer(targets[i]))[:2]
            assert first.start()==row['first'] and second.start()==row['target']
            assert first.group()==second.group()==pair[row['original']]
            assert key(targets[i][:first.start()]+'\0'+targets[i][first.end():second.start()])==row['template']
            body,cue=next((left,right) for left,right in cuts(targets[i][:second.start()]) if not pat.search(right))
            assert pat.findall(body)==[first.group()]
            base=rng.choice([0,1])
            alias=pat.sub(pair[base],body)
            alt=pat.sub(pair[1-base],body)
            assert q==dict(i=i,band=(row['gap']-96)//64,pair=pair,base=base,cue=cue,label=label,gap=row['gap'],stamp=q['stamp'],foils=q['foils'])
            expected.append(dict(body=alias,alt=alt,doc=row['doc'],label=label))
            assert docs[q['stamp']-1]==dict(expected[-1],stamp=q['stamp'])
            for stamp,name in zip(q['foils'],pair,strict=True):
                doc,body=foils[name].popleft()
                expected.append(dict(body=body,alt=None,doc=doc,label=label))
                assert docs[stamp-1]==dict(expected[-1],stamp=stamp)
        background_ids=[d for d in pool if d not in assigned]
        rng.shuffle(background_ids)
        bins=Counter(d['label'] for d in expected)
        first_labels=['book-%03d'%k for k in range(books) for _ in range(64-bins['book-%03d'%k])]
        last_labels=['book-%03d'%(k//192) for k in range(192*books)]
        for d,label in zip(background_ids[:len(first_labels)],first_labels,strict=True):
            expected.append(dict(body=plain[d],alt=None,doc=d,label=label))
        rng.shuffle(expected)
        later=[dict(body=plain[background_ids[i]],alt=None,doc=background_ids[i],label=label) for i,label in enumerate(last_labels,len(first_labels))]
        rng.shuffle(later)
        assert len(expected)==books*64 and len(later)==books*192
        expected.extend(later)
        for stamp,doc in enumerate(expected,1):
            assert docs[stamp-1]==dict(doc,stamp=stamp), (mode,stamp)
        print(mode,'independent CPU audit passed',len(qs),len(docs))
