"""Task 00338. Fit the E stream under one of the admission policies."""
import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR,restore
import competition_inputs as I
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts
from synapse_train import FRAMES,metadata,parser
from trace_train import original
from vacant_train import expand
import vectors_train as vectors
from veto_train import fit,writers


def train(out,vision,discs,start,letter,arm,end):
    folder = out/arm
    with np.load(folder/"selection.npz") as f:
        chosen = f["chosen"]
        np.testing.assert_array_equal(f["ticks"],[t for t in I.SAVES if t<=end])
    with np.load(verify(start/"Steady/selection.npz",I.SELECTION)) as f:
        prefix = f["chosen"]
    last = int(prefix[-1])
    frames = np.load(verify(letter/"frames.npy",FRAMES),mmap_mode="r")[:end+31].copy()
    state,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    learner = vectors.Trainer(codec,net,state,"Vectors",lr=LR)
    if arm=="Spare":
        bank = expand(learner,start,last)
    else:
        bank = Contexts(learner)
        restore(bank,start/"Steady/240000.npz",last,I.CHECKPOINT)
    archive(folder/"info.json",metadata(arm,source,end),False)
    updates = writers(chosen,prefix,len(bank.steps))
    fit(folder,learner,bank,state,frames,updates,last,[t for t in I.CHECKPOINTS if t<=end])


if __name__=="__main__":
    p = parser()
    p.add_argument("--arm",choices=("Fixed","Radius","Spare"),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
