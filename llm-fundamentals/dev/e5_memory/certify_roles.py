"""F647 exploratory breakdown. Synonyms, changed actors and successful ownership."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from .audit import load, require, save
from .model import digest


def run(prior,incoming,qwen,out):
    cert = load(out/"audit.json")
    require(all(digest(out/k)==v for k,v in cert["files"].items()),"verified archive")
    tok = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    def unpack(token):
        return tok.decode([int(token)]).strip()
    sign = {"gave":1,"handed":1,"received":-1,"took":-1}
    findings = {}
    with np.load(out/"words.npz",allow_pickle=False) as choices:
        for cell,detail in load(out/"test.json")["cells"].items():
            target = np.load(prior/"test_ids.npy" if cell=="old" else incoming/(cell+"_test_ids.npy"))
            for kind in ("Raw","Byte"):
                name = cell+"_"+kind
                if name+"Open" not in choices:
                    continue
                x,pooled = choices[name+"Open"],choices[name+"Pool"]
                same = (x[:,[0,6]]==target[:,[0,6]]).all(1)
                direction = np.array([sign.get(unpack(j),0)==sign[unpack(i)]
                                      for i,j in zip(target[:,1],x[:,1],strict=True)])
                changes = Counter((unpack(a),unpack(b)) for a,b in zip(target[:,1],x[:,1],strict=True)
                                  if a!=b)
                coverage = {t:Counter(questions=0,correct=0) for t in ("same","changed")}
                for r in detail["rows"]:
                    address = r["address"]["Soft"]
                    group = "same" if same[address] else "changed"
                    coverage[group].update(questions=1,correct=int(r["pred"][kind+"Open"]==r["gold"]))
                require(sum(t["correct"] for t in coverage.values())==
                        detail["scores"][kind+"Open"]["rows"],name)
                findings[name] = dict(pool_changes=int((x!=pooled).sum()),actors=int(same.sum()),
                        direction=int(direction.sum()),coverage=coverage,
                        verbs=[[a,b,k] for (a,b),k in sorted(changes.items())])
    save(out/"roles.json",findings)
    for k,v in findings.items():
        print(k,v["actors"],v["direction"],v["pool_changes"],v["verbs"])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
