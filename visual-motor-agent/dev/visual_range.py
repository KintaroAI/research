"""vm485. Global four-frame intensity range applied exclusively to the two-pair choice."""
import json

import numpy as np
import torch

import boardvision_eval
import shared_vision
import visual_choice as prior
from vision_drift import arguments, digest, PROBES, require, write

INPUTS = dict(prior.INPUTS)
INPUTS.update({
    "exp_00484/config.json": "f72256599a847098264ef105b461c3403fc8386e95f07271f4088fd371aa5efa",
    "exp_00484/observed.npz": "74ab1eb687bd5ccd7cfffe732e9d328461c62bb13af3cbaa5a58525d43118bba",
    "exp_00484/outcomes.npz": "2c6055b964fdae781524a8a121fb2cac8d72ce1fe686a331b8039aff3416383d",
    "exp_00484/routing.npz": "9f802169389bd601afadcc8ff68798ddb87d99aedc0dcd678d3d61532b8eb796",
    "exp_00484/summary.json": "32d529b31b4be71698c022f0b078c7c3efa5c26054cb6590e8d2edddd4617797",
})


def sources(data):
    for file,sha in INPUTS.items():
        require(digest((data/file).read_bytes())==sha,"Source mismatch "+file)


def scale(clips):
    """One min and max per clip, deterministic integer round-half-up."""
    require(clips.dtype==np.uint8 and clips.shape[1:]==(4,64,64),"Expected four 64-square gray images")
    x = clips.astype(np.int32)
    lo = x.min((1,2,3),keepdims=True)
    d = x.max((1,2,3),keepdims=True)-lo
    scaled = ((x-lo)*255 + d//2)//np.maximum(d,1)
    scaled[d[:,0,0,0]==0] = 127
    return scaled.astype(np.uint8)


def run(out,data):
    require(not out.exists() or not any(out.iterdir()),"Use an empty output folder")
    torch.use_deterministic_algorithms(True)
    sources(data)
    parent = data/"exp_00484"
    old = json.loads((parent/"config.json").read_text())
    require(old["gpu"]==torch.cuda.get_device_name() and old["torch"]==str(torch.__version__),
            "Changed GPU environment")
    clips = prior.observed(data)
    order = np.random.default_rng(prior.SEED).permutation(prior.N)
    pairs = [shared_vision.load("cuda",folder=data/"exp_00222"),
             boardvision_eval.load(data/"exp_00437","Clean",3000,"cuda")]

    # Same raw GPU shapes and row order as vm484. No answers needed for parity.
    results,decoded = prior.route(clips[order],pairs)
    with np.load(parent/"routing.npz") as f:
        np.testing.assert_array_equal(f["order"],order,strict=True)
        for key,value in results.items():
            np.testing.assert_array_equal(f[key],value,strict=True)
        require(f["ties"].item()==(results["original"]==results["standard"]).sum(),"Raw ties")
    with np.load(parent/"observed.npz") as f:
        np.testing.assert_array_equal(f["clips"],clips,strict=True)
        for key,images in zip(("original","standard"),decoded,strict=True):
            np.testing.assert_array_equal(f[key][order],images,strict=True)
    print("Matched every raw input, both mixed GPU outputs, scores, choices and ties.",flush=True)
    del results, decoded

    x = scale(clips[order])
    decision,repaints = prior.route(x,pairs)
    tied = np.int64((decision["original"]==decision["standard"]).sum())
    out.mkdir(parents=True,exist_ok=True)
    with (out/"routing.npz").open("xb") as f:
        np.savez(f,order=order,**decision,ties=tied)
    inv = np.argsort(order)
    with (out/"observed.npz").open("xb") as f:
        np.savez_compressed(f,clips=x[inv],original=repaints[0][inv],standard=repaints[1][inv])
    write(out/"config.json",dict(inputs=INPUTS,seed=prior.SEED,probes=PROBES,torch=str(torch.__version__),
          gpu=torch.cuda.get_device_name(),numpy=np.__version__,routing_sha256=digest((out/"routing.npz").read_bytes()),
          observed_sha256=digest((out/"observed.npz").read_bytes())))
    print("Sealed",len(x),"decisions for independently rescaled four-frame clips.",flush=True)


if __name__=="__main__":
    run(*arguments())
