"""Task 00294. Independently recompute the suffix errors and routed forecasts."""
import argparse
from pathlib import Path

import numpy as np
import torch

import cross_data
import cross_discs
from priming_audit import require
import recovery_eval
import shift_train
from suffix_model import WORLDS


@torch.inference_mode()
def check(out,source,vision):
    torch.use_deterministic_algorithms(True)
    codec,net = shift_train.initial(vision,"cuda")
    with np.load(out/"choices.npz") as f:
        choices = dict(f)
    root = source/"Reduced"
    for key in WORLDS:
        if key=="Discs":
            history = cross_discs.cases()[0]
            raw = history
        else:
            history = cross_data.exam(key)["history"].reshape(-1,24,16)
            raw = cross_data.render(history)
        with np.load(out/"evidence.npz") as recorded:
            expected,images = recorded[key+"_loss"],recorded[key+"_seen"]
        # Independently encode the entire observed history and take only the
        # first four clips for prediction. Use double precision to check scores.
        batches = list(recovery_eval.batches(codec,history,key!="Discs"))
        scores = np.empty_like(expected,dtype=float)
        for j,t in enumerate((0,96000)):
            w = shift_train.checkpoint(root,t,"Pixels")["weights"].cuda()
            shift_train.M.bind(w,net.parameters())
            for i,z in enumerate(batches):
                s = slice(i*64,i*64+64)
                y = z[:,3:4]+net.ahead_block(z[:,:4].contiguous())
                p = codec.paint(y)
                np.testing.assert_array_equal((p*255).round().clip(0,255).byte().cpu().numpy(),images[j,s])
                scores[j,s,0] = (y-z[:,4:]).double().square().flatten(1).mean(1).cpu().numpy()
                target = torch.from_numpy(raw[s,16:]).cuda().double()/255
                scores[j,s,1] = (p.double()-target).square().flatten(1).mean(1).cpu().numpy()
        np.testing.assert_allclose(scores,expected,rtol=1.e-5,atol=1.e-8)
        best = scores.sum(-1).argmin(0)
        np.testing.assert_array_equal(choices["Suffix_"+key],best)
        # Select the archived scores by row, independently of the bulk gather.
        for j,t in enumerate((0,96000)):
            with np.load(root/f"{key}_forecast_{t}.npz") as f:
                candidate = f["pixels"].reshape(-1,8,64,64)[:,7 if key=="Discs" else 6]
            for arm in ("Original","Later","Suffix","Shuffled","Informed"):
                where = choices[arm+"_"+key] == j
                with np.load(out/(arm+".npz")) as routed:
                    np.testing.assert_array_equal(routed[key].reshape(-1,64,64)[where],candidate[where])
        print(key,"matched evidence, decisions and deployed frames")
    for arm in ("Suffix","Shuffled"):
        uses = sum(choices[arm+"_"+k].reshape(7,128).sum(1) for k in ("A","D"))
        if arm=="Suffix":
            original = uses
        else:
            np.testing.assert_array_equal(original,uses)
    require(choices["Suffix_Discs"].sum()==choices["Shuffled_Discs"].sum(),"Unmatched motion counts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","source","vision"):
        p.add_argument("--"+k,type=Path,required=True)
    check(**vars(p.parse_args()))
