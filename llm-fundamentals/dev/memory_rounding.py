"""Explain why the original F594 lexical logits require matching the writer batch layout."""
import sys
from pathlib import Path
import torch

from memory_reader import Reader,save
from memory_objective_eval import restore
from memory_address import records, Vocabulary, emit


@torch.no_grad()
def compare(model,data,folder):
    reader=Reader(model)
    m=restore(Path(data)/"exp_00594/001_objective/lexical")
    records_all=records("test","verb_ab")
    combined=Vocabulary(reader,[r[k] for r in records_all for k in ("left","right")])
    result={}
    for role in ("left","right"):
        texts=sorted({r[role] for r in records_all})
        v=Vocabulary(reader,texts)
        def features(table):
            return emit(table,m,texts,table.encode(texts))
        old,words=features(v)
        new,tokens=features(combined)
        initial_width=v.width
        v.width=combined.width
        width,extra=features(v)
        assert words==tokens==extra
        def distance(x,y):
            return dict(changed=int((x!=y).sum()),elements=x.numel(),
                        records=int((x!=y).any(-1).any(-1).sum()),max=(x-y).abs().max().item())
        result[role]=dict(n=len(texts),widths=[initial_width,v.width],
                          original=distance(old,new),after_width=distance(width,new))
    print(result)
    save(Path(folder)/"rounding.json",result)


if __name__=="__main__":
    compare(*sys.argv[1:])
