"""Task 00375. Evaluate live checkpoints and the terminal permanent weights."""
import argparse
from pathlib import Path

import numpy as np

from cede_eval import forecasts,inventory,original,score,veto
from recover_inputs import END,TICKS


def evaluate(out,vision,discs,letter,workers):
    state,_ = original(discs,960000)
    frozen = state["weights"].numpy()
    ids,unique,records = inventory(out,letter,["Cede"],TICKS,frozen)
    with np.load(out/"Cede"/f"slow_{END}.npz") as f:
        np.testing.assert_array_equal(f["indices"],ids,strict=True)
        values = np.vstack((f["values"],frozen[ids]))
    names = tuple(veto.fingerprint(row) for row in values)
    unique.update(zip(names,values,strict=True))
    records["Cede","terminal"] = names,records["Cede",END][1]
    forecasts(out,vision,frozen,ids,unique)
    score(out,unique,records,workers)
    (out/"Cede/score_terminal.json").rename(out/"Cede"/f"permanent_score_{END}.json")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","letter"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    evaluate(**vars(p.parse_args()))
