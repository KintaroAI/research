"""F654 admission. Verify both trajectories, future schedules and scoring."""
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from . import acquire, colors, persist_colors as fit
from .audit import load, require
from .campaign import Setup
from .continue_model import labels, read_arrays
from .prefix_fit import initial_hash
from .prefix_model import configure, optimizer, snapshot
from .read_cases import events


def check(qwen,prior,prefix,teacher,red,varied,out,spec):
    configure()
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh continuation")
    proof = fit.sources(prior,prefix,teacher,red,varied)
    gate = Setup(out,spec)
    gate.passed("score","fixtures",acquire.fixtures())
    streams = fit.schedules()
    colors.validate(streams["varied"])
    for arm,stream in streams.items():
        entries,roles = stream.unbind(2)
        hist = torch.bincount((entries*2+roles).flatten(),minlength=512).view(8,8,8)
        n = 1 if arm=="red" else 4
        require((hist[:,:n]==512//n).all() and (hist[:,n:]==0).all(),"request counts")
        np.save(out/(arm+".npy"),stream.numpy(),allow_pickle=False)
        gate.passed("stream",arm,len(stream))
    require(torch.equal(streams["red"][:,:,1],streams["varied"][:,:,1]) and
            torch.equal(streams["red"][:,:,0],streams["varied"][:,:,0]//32*32+
                        streams["varied"][:,:,0]%4),"role or pair changed")
    gate.passed("stream","aligned",1024*32)
    reader = Reader(qwen)
    require(reader.info==proof["reader"] and not reader.net.training,"reader")
    frozen = snapshot(reader)
    arrays = read_arrays(reader,prior,teacher)
    gold = labels(reader,events("train")).cuda()
    colors.teacher_check(reader,prior,arrays,gold)
    gate.passed("teacher","direct",512)
    gate.passed("teacher","reverse",512)
    history = {}
    for arm,folder in (("red",red),("varied",varied)):
        net,opt,tensors = fit.restore(prior,folder,1024)
        require(initial_hash(net)==load(folder/"run.json")["final_hash"] and
                opt.state_dict()["param_groups"]==optimizer(net).state_dict()["param_groups"]
                and all(s["step"].item()==1024 for s in opt.state.values()),(arm,"optimizer"))
        gate.passed("archive",arm,tensors)
        history[arm] = {s:load(folder/f"step{s}.json") for s in (768,1024)}
        require(colors.evaluate(reader,net,arrays,gold,proof,1024)==history[arm][1024] and
                snapshot(reader)==frozen,(arm,"final replay"))
        gate.passed("repeat",arm,512)
    require([bool(colors.passes(history["red"][s],history["varied"][s],gold))
             for s in (768,1024)]==[False,True],"F648 outcome")
    gate.passed("repeat","previous",2)
    gate.finish(["red.npy","varied.npy"],reader=reader.info,
                red_sha256=fit.RED,varied_sha256=fit.VARIED)


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
