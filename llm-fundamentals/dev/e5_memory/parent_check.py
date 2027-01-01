"""F617 admission check. Read actual frozen cases before the paired comparison."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import parents, quads
from .audit import load, log, require, save
from .pairs import Pairs
from .verify_flat import DIGESTS, cases
from .verify_parents import plugin
from .test_quads import Bank


def run(sources, ref, direct, out):
    short, top = (Path(os.environ[k]) for k in ("E5_CACHE","ABCD_CACHE"))
    require(load(short/"meta.json")==load(ref/"meta.json") and
            load(top/"meta.json")==load(direct/"meta.json"), "wrong caches")
    checkpoint = parents.get_parent()
    require(torch.get_num_threads()==1 and not checkpoint.training and
            not any(p.requires_grad for p in checkpoint.parameters()), "reader setup")
    # The loaded checkpoint must pass a planted source through all three levels.
    for model in (checkpoint, None):
        test = parents.Recursive(Bank(80),"Time",model)
        for i in range(80):
            test.observe(str(i))
        test.flush()
        require(test.ask("76",4)["ranking"][0]==77,"planted hit")
        # A cyclic shift can leave the target in the best sixteen groups.
        # Move its score below the cutoff and check the surviving lower path.
        last = int(np.argmin(test.messages[:,76]))
        test.messages[[19,last]] = test.messages[[last,19]]
        require(77 not in test.ask("76",4)["ranking"],"damaged top still sees target")
        test.limit = 20
        require(test.ask("76",4)["ranking"][0]==77,"failed full opening")
    counts = {}
    for panel,digest in DIGESTS.items():
        saved = {(r["dataset"],r["scale"],r["case"],r["system"],r["index"]):r
                 for r in log(direct/panel/"queries.jsonl")}
        manifest, seen = [], set()
        checked = 0
        for ds,size,case in cases(panel,sources):
            manifest.append([ds,size,case.digest()])
            if (ds,size) in seen:
                continue
            seen.add((ds,size))
            for arm in ("Time","Group"):
                base = quads.system(arm)
                readers = [base,parents.system(arm,"mean"),parents.system(arm,"learned")]
                pair = Pairs(base.bank,arm)
                at = 0
                for j, cue in enumerate(case.queries,1):
                    for reader in readers+[pair]:
                        for record in case.records[at:cue.at]:
                            reader.observe(record)
                        if at != cue.at:
                            reader.flush()
                    at = cue.at
                    before = saved[ds,size,case.id,plugin("quad",arm),j]
                    require(before["at"]==at and all(before[k]==v for k,v in
                            base.ask(cue.text,4).items()), "direct reference")
                    expected = pair.ask(cue.text,4)
                    groups = (len(pair.keys)+3)//4
                    expected["reads"] += groups
                    for reader in readers:
                        require(np.array_equal(reader.summaries,pair.summaries) and
                                np.array_equal(reader.order,pair.order) and
                                np.array_equal(reader.owners,pair.owners) and
                                np.array_equal(reader.minimum,base.minimum),"changed lower levels")
                        got = reader.ask(cue.text,4)
                        require(got["reads"]<=groups+48 and (groups>16 or expected==got),"limit")
                        reader.limit = 1<<24
                        require(reader.ask(cue.text,4)==expected,"full opening")
                        reader.limit = 16
                        checked += 1
        require(sha256(json.dumps(manifest,separators=(",",":")).encode()).hexdigest()==digest,panel)
        counts[panel] = checked
        print(panel,"matched",len(manifest),"histories and",checked,"full openings",flush=True)
    save(out/"qualification.json",dict(full_openings=counts,digests=DIGESTS,
         short=load(short/"meta.json")["files"], top=load(top/"meta.json")["files"],
         checkpoint=load(out/"training.json")["sha256"]))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
