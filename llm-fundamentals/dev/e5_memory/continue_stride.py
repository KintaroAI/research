"""F643. Isolate the head layout from the correctness of the stored BF16 states."""
from pathlib import Path
import sys

import torch

from memory_reader import Reader,START,END
from .audit import require,save
from .continue_model import TRAIN_SUFFIXES,BATCH,read_arrays,head
from .prefix_model import configure
from .read_cases import events


@torch.no_grad()
def compare(qwen,prior,out):
    configure()
    reader = Reader(qwen)
    _,cache,_ = read_arrays(reader,prior,out)
    lines = events("train")[:BATCH]
    results = []
    for r,suffix in enumerate(TRAIN_SUFFIXES):
        ids = reader.tokens([START+s+"\n"+suffix+END for s in lines])
        direct = reader.net(input_ids=ids,logits_to_keep=1,use_cache=False).logits[:,-1].float()
        x = reader.net.model(input_ids=ids,use_cache=False).last_hidden_state
        saved = cache[:BATCH,r].contiguous()
        require(torch.equal(x[:,-1],saved),"teacher inputs differ")
        row = dict(shape=list(x.shape),stride=list(x.stride()),values=direct.numel())
        for name,output in (("raw",reader.net.lm_head(x[:,-1:])[:,-1].float()),
                            ("packed",reader.net.lm_head(saved[:,None])[:,0].float()),
                            ("restored",head(reader,saved,x.shape[1]))):
            delta = (output-direct).abs()
            row[name] = dict(changed=int((delta>0).sum()),maximum=delta.max().item(),
                             rank_changes=int((output.topk(2).indices!=direct.topk(2).indices).sum()))
            require(name=="packed" or not row[name]["changed"],"head mismatch")
        results.append(row)
        print(r,row,flush=True)
    save(out/"stride.json",results)


if __name__=="__main__":
    compare(*map(Path,sys.argv[1:]))
