"""GPU replay check for tasks 00268–271 and 00274, including the updates following every save.

Restore each nonterminal snapshot independently. Check an entire new episode,
or the entire Discs visit. Compare the full logged update slice
and, when the next checkpoint falls there, compare all weights and moments.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import revisit_train as R


def segments(arm):
    plan,saves = R.schedule(arm)
    for start,following in zip(saves,saves[1:]):
        end = start+500
        if plan[start//500][0] == "Discs":
            while end < following and plan[end//500][0] == "Discs":
                end += 500
        yield start,end,following==end


def equal(got,reference):
    torch.testing.assert_close(got.cpu(),reference,rtol=0,atol=0)


def verify(out,arm,vision,tape,discs,dual_replay):
    folder = out/arm
    plan,saves = R.schedule(arm)
    if arm=="VisitSlow":
        for t in saves:
            w = R.T.checkpoint(folder,t,"Pixels")["weights"]
            slow = torch.load(out/"Visits"/f"slow_{t}.pt",weights_only=True,map_location="cpu")
            equal(w,slow.float())
        print(arm,"matched all derived slow weights",flush=True)
        return
    if arm in R.ADAPTIVE:
        codec,net = R.T.initial(vision,"cuda")
        trainer = R.AdaptiveTrainer(codec,net,R.initial_baseline(discs))
    else:
        codec,_,trainer = R.T.setup("Pixels",vision,None,memory=arm in R.MEMORY)
    R.restore(arm,trainer,discs,dual_replay)
    bank = trainer.bank
    base = int(bank.steps.item())
    tape = R.data.discs(tape) if any(kind == "Discs" for kind, _ in plan) else None
    with np.load(folder/"training.npz",allow_pickle=False) as trace:
        losses = torch.from_numpy(trace["losses"])
        gates = torch.from_numpy(trace["gate"]) if arm in R.ADAPTIVE else None
    checks,steps = 0,0
    for start,end,compare in segments(arm):
        state = R.T.checkpoint(folder,start,"Pixels")
        i,j = R.updates(arm,start),R.updates(arm,end)
        if state["updates"]!=base+i:
            raise ValueError("Wrong optimizer step at interval start")
        if not start:
            equal(bank.rows[0,0],state["weights"])
            equal(bank.rows[0,1:],state["moments"])
        bank.rows[0,0].copy_(state["weights"])
        bank.rows[0,1:].copy_(state["moments"])
        bank.steps.fill_(state["updates"])
        if arm in R.MEMORY:
            w = torch.load(folder/f"slow_{start}.pt",weights_only=True,map_location="cpu")
            if not start:
                equal(trainer.slow,w)
            trainer.slow.copy_(w)
        if gates is not None and i:
            trainer.gate_state.copy_(gates[i-1])
        actual = bank.rows.new_empty((j-i,2))
        if gates is not None:
            stats = trainer.gate_state.new_empty((j-i,3))
        k = 0
        for ep in range(start//500,end//500):
            batch = torch.from_numpy(R.data.frames(*plan[ep],tape)).cuda()
            old = None
            if arm in R.PRACTICE:
                old = torch.from_numpy(R.data.frames("A",R.OLD_A[ep//16],None)).cuda()
            for block in R.windows(batch,ep,old):
                actual[k].copy_(trainer.step(block)[2:4])
                if gates is not None:
                    stats[k].copy_(trainer.gate_state)
                k += 1
        if k!=j-i or bank.steps.item()!=base+j:
            raise ValueError("Wrong optimizer step after replay")
        equal(actual,losses[i:j])
        if gates is not None:
            equal(stats,gates[i:j])
        if compare:
            saved = R.T.checkpoint(folder,end,"Pixels")
            equal(bank.rows[0,0],saved["weights"])
            equal(bank.rows[0,1:],saved["moments"])
            if arm in R.MEMORY:
                equal(trainer.slow,torch.load(folder/f"slow_{end}.pt",weights_only=True,map_location="cpu"))
            checks += 1
        steps += k
    print(arm,"matched",steps,"updates after",len(saves)-1,"saves and",checks,
          "full successor checkpoints",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","tape","discs","dual-replay"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--arm",choices=R.ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        verify(**vars(parser.parse_args()))
