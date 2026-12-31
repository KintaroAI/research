"""F599. Fixed schedule readout, using the five stored IDs and a question."""
from collections import defaultdict

import torch

from memory_reader import START,END
from memory_days import DAYS,WIDE,prompt,sentence
from memory_cities import CITIES

TAIL = "? Reply with just the city name."+END


def requests(rows,cases,wide,pilot):
    # Reuse only identical deterministic calls across controls. A broad input
    # also depends on the first pair of records, an exact row identity.
    work = defaultdict(list)
    for c in cases:
        i = c["i"]
        for arm,j in c["refs"].items():
            if (arm in WIDE)!=wide or (pilot and arm!="oracle"):
                continue
            if j is None:
                c["answers"][arm] = None
                continue
            key = (rows[i]["query"],c["day"],j,i if wide else None,tuple(c["cities"]))
            work[key].append((c,arm))
    return work


@torch.no_grad()
def read(reader,rows,events,cases,a,b,style,pilot):
    calls = {}
    ids = {w:reader.single(w) for w in [" has"," the",".\n"," on"," is"," in","Where"]}
    ids.update({" "+w:reader.single(" "+w) for w in set(DAYS)|{r["query"] for r in rows}})
    cities = {x:reader.single(x) for x in CITIES}
    prefix,tail = [reader.tokens([s])[0].tolist() for s in (START,TAIL)]
    for wide in (False,True):
        work = requests(rows,cases,wide,pilot)
        calls["broad" if wide else "short"] = len(work)
        keys = list(work)
        for start in range(0,len(keys),64):
            part = keys[start:start+64]
            bank,text,choices = [],[],[]
            for query,day,j,i,pair in part:
                e = events[j]
                head,calendar,asking = prompt(query,day,e["ids"],style,ids)
                # Literal rendering is an audit. Only the ID path reaches logits.
                literal = sentence(e,style)+f"Where is the {query} on {DAYS[day]}"+TAIL
                if wide:
                    written = calendar+asking+tail
                else:
                    literal = START+e["name"]+" has the "+query+".\n"+literal
                    written = prefix+head+calendar+asking+tail
                bank.append(written)
                text.append(literal)
                choices.append([cities[v] for v in pair])
            tokens = torch.tensor(bank,device="cuda")
            assert torch.equal(tokens,reader.tokens(text))
            x = reader.embed(tokens)
            if wide:
                idx = [k[3] for k in part]
                pre = reader.embed(torch.tensor(prefix,device="cuda")).expand(len(idx),-1,-1)
                x = torch.cat((pre,a[idx],b[idx],x),1)
            y = reader.logits(x)
            pairs = y.gather(1,torch.tensor(choices,device="cuda")).tolist()
            tops = reader.tokenizer.batch_decode(y.argmax(1)[:,None].tolist())
            for key,v,token in zip(part,pairs,tops,strict=True):
                result = dict(logits=v,top=token,positions=x.shape[1])
                for c,arm in work[key]:
                    c["answers"][arm] = result
    return calls
