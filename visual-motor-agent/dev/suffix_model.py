"""Task 00294. Ask each model to predict a part of its own input before deployment."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import cross_data
import cross_discs
from folio_train import initial
from priming_audit import require
from shift_train import M, checkpoint
from stream_live import save


WORLDS = ("A","D","Discs")
DIGESTS = {0:"311b0b27431feb78104dc673fa701af8f10d6f87a568b00baa4acfdc7443e6f1",
           96000:"46341917aef5c318fe2f92d08c7c4ffb3d7a2dd9c31972d088332c4129116aaa"}


def visible(world):
    if world=="Discs":
        return cross_discs.cases()[0]
    return cross_data.render(cross_data.exam(world)["history"].reshape(-1,24,16))


def predict(codec,predictor,z):
    y = z[:,-1:] + predictor.ahead_block(z)
    return y,codec.paint(y)


def costs(predicted,rendered,target,pixels):
    """Each row is independent. The score uses unrounded reconstructed pixels."""
    latent = (predicted-target).square().mean((1,2,3,4))
    image = (rendered-pixels.float()/255).square().mean((1,2,3))
    return torch.stack((latent,image),dim=1)


def image(x):
    if not torch.isfinite(x).all():
        raise ArithmeticError("Invalid forecast")
    return (x*255).round().clamp_(0,255).byte().cpu().numpy()


@torch.inference_mode()
def evaluate(out,source,vision):
    torch.use_deterministic_algorithms(True)
    codec,net = initial(vision,"cuda")
    root = source/"Reduced"
    weights = []
    for tick,digest in DIGESTS.items():
        with (root/f"{tick}.pt").open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==digest,"Unexpected checkpoint")
        weights.append(checkpoint(root,tick,"Pixels")["weights"].cuda())
    arrays = {}
    for world in WORLDS:
        history = visible(world)
        seen,loss,full = ([[],[]] for _ in range(3))
        for i in range(0,len(history),64):
            x = torch.from_numpy(history[i:i+64]).cuda()
            # Forecast from 16 frames only. The original six-clip predictor
            # accepts four clips directly with right-aligned positions.
            # Keep the encoder batch shape constant so CUDA uses the same
            # convolution kernels. Masked clips never enter the predictor.
            masked = x.clone()
            masked[:,16:] = 0
            prefix = codec.codes(masked)[:,:4].contiguous()
            masked[:,:16] = 0
            masked[:,16:] = x[:,16:]
            target = codec.codes(masked)[:,4:]
            whole = codec.codes(x)
            require(torch.equal(torch.cat((prefix,target),1),whole),"Evidence depends on hidden pixels")
            for j,w in enumerate(weights):
                M.bind(w,net.parameters())
                y,pixels = predict(codec,net,prefix)
                loss[j].append(costs(y,pixels,target,x[:,16:]).cpu().numpy())
                seen[j].append(image(pixels))
                # Full forecasts are for verification against the two parent archives.
                full[j].append(image(predict(codec,net,whole)[1]))
        arrays[world+"_loss"] = np.stack([np.concatenate(v) for v in loss])
        arrays[world+"_seen"] = np.stack([np.concatenate(v) for v in seen])
        require(np.isfinite(arrays[world+"_loss"]).all(),"Invalid evidence")
        for j,tick in enumerate(DIGESTS):
            with np.load(root/f"{world}_forecast_{tick}.npz") as f:
                np.testing.assert_array_equal(np.concatenate(full[j]),f["pixels"].reshape(-1,8,64,64),strict=True)
            print(world,tick,"all eight forecasts matched")
    out.mkdir(parents=True,exist_ok=True)
    save(out/"evidence.npz",arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out","source","vision"):
        parser.add_argument("--"+k,type=Path,required=True)
    evaluate(**vars(parser.parse_args()))
