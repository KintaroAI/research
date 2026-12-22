"""Task 00314. Judge a frozen prediction against repeating the latest visible clip."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from folio_train import initial
from keys_model import chunks
from priming_audit import require
from shift_train import M
import spread_inputs as S
from stream_live import save
from suffix_model import costs, predict, visible, WORLDS
from trace_train import original


def score(codec,net,batch):
    prefix,actual = codec.codes(batch[:,:16]),codec.codes(batch[:,16:])
    forecast,pixels = predict(codec,net,prefix)
    repeated = prefix[:,-1:].repeat(1,2,1,1,1)
    require(repeated.shape==actual.shape==forecast.shape,"Expected two future clips")
    future = batch[:,16:]
    return torch.stack((costs(forecast,pixels,actual,future),
                        costs(repeated,codec.paint(repeated),actual,future)),1)


@torch.inference_mode()
def run(out,vision,discs,parent,tape):
    torch.use_deterministic_algorithms(True)
    codec,net = initial(vision,"cpu")
    state,_ = original(discs,960000)
    M.bind(state["weights"],net.parameters())
    frames = np.load(tape,mmap_mode="r")
    require(frames.shape==(720000,64,64) and hashlib.sha256(frames).hexdigest()==S.TAPE,"Wrong motion tape")

    def probes(x,keys):
        parts = []
        for i,batch in enumerate(chunks(x)):
            predicted = score(codec,net,batch)
            require(torch.isfinite(predicted).all() and (predicted>=0).all(),"Invalid errors")
            np.testing.assert_array_equal(S.feature(codec.codes(batch).numpy()),keys[64*i:64*(i+1)],strict=True)
            parts.append(predicted.numpy())
        return np.concatenate(parts)

    out.mkdir(parents=True,exist_ok=True)
    with np.load(parent/"keys.npz") as f:
        training = []
        for phase,offset in enumerate(f["offset"]):
            training.append(probes(np.stack(list(S.inputs(frames,offset))),f["features"][phase]))
            print("Phase",phase,training[-1].shape,flush=True)
        arrays = dict(features=np.stack(training))
        for w in WORLDS:
            arrays[w] = probes(visible(w),f[w])
            print(w,arrays[w].shape,flush=True)
    save(out/"probe.npz",arrays)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","parent","tape"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
