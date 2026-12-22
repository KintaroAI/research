"""Task 00309. Compare two faster rates for the same small private vectors."""
import argparse
from pathlib import Path

import torch

import vectors_check
import vectors_eval
import vectors_train


RATES = {"Triple":.00009,"Ten":.0003}


def run(action,arm,out,vision,discs):
    torch.use_deterministic_algorithms(True)
    lr = RATES[arm]
    if action=="score":
        vectors_eval.E.score(out/arm,vectors_train.SAVES,2,6)
    elif action=="eval":
        vectors_eval.evaluate(out/arm,vision,discs,vectors_train.SAVES)
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            if action=="parity":
                print("Varying only the vector learning rate",arm,lr,flush=True)
                vectors_check.parity(vision,discs,arms=("Vectors",),lr=lr)
            elif action=="train":
                vectors_train.train(out,arm,vision,discs,mask="Vectors",lr=lr)
            else:
                raise ValueError("Invalid action")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--action",choices=("parity","train","eval","score"),required=True)
    p.add_argument("--arm",choices=RATES,required=True)
    run(**vars(p.parse_args()))
