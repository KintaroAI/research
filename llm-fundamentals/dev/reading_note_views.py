"""F609. Keep the writer, ranker and answer views separate."""
from reading_cases import Requests,prompt,majority,mentions
from reading_notes import mask,views,encode,stamp
from reading_likelihood import score
from reading_panel import NAMES
from reading_note_cases import winners,policies


def neural_rank(reader,docs,index,notes,queries,rows,pilot):
    examples=[]
    records=[]
    for q,row in zip(queries,rows,strict=True):
        assert q["i"]==row["i"]
        suffix=encode(reader,mask(q["cue"],NAMES))
        row["suffix"]=suffix
        observations=[]
        for c in row["modes"]["pairs"]["hits"]:
            j=c["stamp"]-1
            doc=docs[j]
            body=mask(doc["body"],NAMES)
            if doc["alt"] is not None:
                assert mask(doc["alt"],NAMES)==body
            note=notes[index[j]["masked"]]
            assert note["source"]==stamp(body)
            record=dict(stamp=j+1,examples={},loss={})
            for arm,ids in views(reader,body,note).items():
                record["examples"][arm]=len(examples)
                examples.append((ids,suffix))
            observations.append(record)
        records.append(observations)
    losses,cost=score(reader,examples,pilot)
    for row,observations in zip(rows,records,strict=True):
        for obs in observations:
            for arm,i in obs["examples"].items():
                obs["loss"][arm]=sum(losses[i])/len(losses[i])
        row["scores"]=observations
        row["rank"]=winners(row,observations)
    return [dict(context=x,suffix=y,nll=z) for (x,y),z in zip(examples,losses,strict=True)],cost


def get_view(reader,doc,index,notes,alternate,view):
    field="alt" if alternate else "body"
    body=doc[field]
    note=notes[index[field]]
    assert note["source"]==stamp(body)
    if view=="source":
        return body
    if view=="note":
        return note["text"]
    assert view=="extract"
    return reader.tokenizer.decode(views(reader,body,note)["extract"])


def prepare(reader,docs,index,notes,queries,rows):
    requests=Requests()
    answers=[]
    for q,row in zip(queries,rows,strict=True):
        for name,(ids,view) in policies(q,row).items():
            assert len(ids)<=1
            hit=q["stamp"] in ids
            records=[]
            for version in (0,1):
                texts=[get_view(reader,docs[i-1],index[i-1],notes,hit and q["base"]!=version,view)
                       for i in ids]
                probes=[requests.add(prompt(texts,q["cue"],q["pair"][::step])) for step in (1,-1)]
                text=texts[0] if texts else ""
                records.append(dict(probes=probes,text=text,
                        support=mentions(text,q["pair"][version])>0,
                        rival=mentions(text,q["pair"][1-version])>0,
                        copy=majority(texts,q["pair"])==version,
                        width=len(encode(reader,text))))
            if not hit:
                assert records[0]["probes"]==records[1]["probes"]
            answers.append(dict(i=q["i"],arm=name,ids=ids,view=view,hit=hit,records=records))
    return requests.prompts,answers
