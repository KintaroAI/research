"""Task 00265 follow-up. Locate the first rule switch within the initial D episode.

Use a separate replay of the first episode. Compare the entire loss trace,
optimizer and predictor with the main run before reading any intermediate state.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import balance_train as B
import cross_scores as C
from shift_eval import forecasts

UPDATES = (0,1,4,8,16,32,48,64,96,128,192,256,384,469)


def snapshots(folder, vision, discs):
    arm = folder.name
    codec, predictor, trainer = B.T.setup("Pixels",vision,None,memory=arm=="Dual")
    B.restore(arm,trainer,discs,None)
    bank = trainer.bank
    torch.testing.assert_close(B.T.checkpoint(folder,0,"Pixels")["weights"],bank.rows[0,0].cpu(),atol=0,rtol=0)
    batch = torch.from_numpy(B.data.frames("D",0,None)).cuda()
    states = {0:bank.rows[0,0].clone()}
    losses = batch.new_empty((469,2),dtype=torch.float32)
    for i in range(469):
        losses[i].copy_(trainer.step(batch[None,i:i+32])[2:4])
        if i+1 in UPDATES:
            states[i+1] = bank.rows[0,0].clone()
    with np.load(folder/"training.npz",allow_pickle=False) as tape:
        np.testing.assert_array_equal(tape["losses"][:469],losses.cpu().numpy(),strict=True)
    end = B.T.checkpoint(folder,500,"Pixels")
    if end["updates"] != bank.steps.item() or end["updates"] != 900949:
        raise ValueError("Wrong step")
    for key,val in (("weights",bank.rows[0,0]),("moments",bank.rows[0,1:])):
        torch.testing.assert_close(val.cpu(),end[key],atol=0,rtol=0)
    if arm=="Dual":
        slow=torch.load(folder/"slow_500.pt",map_location="cpu",weights_only=True)
        torch.testing.assert_close(trainer.slow.cpu(),slow,atol=0,rtol=0)
    return codec,predictor,states


def read(pages, targets):
    """Read one +7 prediction for every glyph in both histories."""
    hits = {}
    for key in ("A","D"):
        x = pages[key]
        if x.shape != (7,128,64,64) or x.dtype != np.uint8:
            raise ValueError("Wrong open images")
        ids,_ = C.S.F.decode(x,np.broadcast_to(np.arange(16),(7,128,16)))
        hits[key] = ids==targets[key]
    mask = targets["A"]!=targets["D"]
    return dict(A=int(hits["A"].sum()),D=int(hits["D"].sum()),total=mask.size,
                both=int((mask & hits["A"] & hits["D"]).sum()),different=int(mask.sum()))


def record(out, vision, discs, verify):
    folder = out/"onset"
    if not verify:
        folder.mkdir(exist_ok=False)
    targets = {key:v[1]["correct"] for key,v in C.targets().items()}
    history = {key:B.data.exam(key)["history"] for key in targets}
    report = {}
    for arm in B.NEW:
        codec,predictor,states = snapshots(out/arm,vision,discs)
        rows = {}
        for step,w in states.items():
            B.T.M.bind(w,predictor.parameters())
            pages = {}
            for key,boards in history.items():
                pixels = forecasts(codec,predictor,"Pixels",boards)["pixels"]
                if step in (0,469):
                    t = 0 if step==0 else 500
                    with np.load(out/arm/f"{key}_forecast_{t}.npz",allow_pickle=False) as f:
                        np.testing.assert_array_equal(pixels,f["pixels"],strict=True)
                pages[key] = pixels[:,:,6].copy()
            path = folder/f"{arm}_{step}.npz"
            if verify:
                with np.load(path,allow_pickle=False) as f:
                    for key in pages:
                        np.testing.assert_array_equal(pages[key],f[key],strict=True)
            else:
                with path.open("xb") as stream:
                    np.savez_compressed(stream,**pages)
            rows[str(step)]=read(pages,targets)
            print(arm,step,rows[str(step)],flush=True)
        report[arm]=rows
    path = folder/"counts.json"
    if verify:
        if json.loads(path.read_text())!=report:
            raise ValueError("Different onset counts")
    else:
        with path.open("x") as stream:
            stream.write(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","discs"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--verify",action="store_true")
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        record(**vars(p.parse_args()))
