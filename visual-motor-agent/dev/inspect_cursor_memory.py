"""Summarize the existing vm486 direct-read archive. No model invocation."""
import hashlib
from pathlib import Path
import sys

import numpy as np


def inspect(folder):
    src, result = folder / "source.npz", folder / "Full.npz"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == "f1257790bcc1a54899ad591aacf2f11797a607fa1cb0204fb19c239058c8672f"
    assert hashlib.sha256(result.read_bytes()).hexdigest() == "8491c049abf5c878f1997de0c3d0be380bb80e92e9c37f880fe4f70938bc9236"
    with np.load(src) as data, np.load(result) as saved:
        state = data["states"]
        cursor = np.stack((state[:,:,:-1,0],state[:,:,1:,0]),-1).reshape(288,2,68)[:,:,8:64]
        observed = saved["readings"]
        coincide = (cursor == state[:,:,:1,1])
        print("Mazes with overlap", np.count_nonzero(coincide.any((1,2))))
        for i, label in enumerate(("aligned","shifted")):
            read = observed[:,:,i,:,0]
            print(label,"frames",read.size,"cursor errors",int((read!=cursor).sum()),
                  "missing on overlap",int((read[coincide]==-1).sum()),
                  "errors elsewhere",int(((read!=cursor)&~coincide).sum()))
        example = np.flatnonzero(coincide[0,0])
        cell = int(cursor[0,0,example[0]])
        print("Maze 1 move-first, 0-based cell",cell,"scored frames",example,"source frames",example+8)
        y,x=17+8*(cell//6),9+8*(cell%6)
        cross = np.zeros((7,7),bool)
        cross[3,1:6] = True
        cross[1:6,3] = True
        rows = [data["frames"][0,0,8:64], *saved["clips"][0,0]]
        for name, frames in zip(("raw","aligned","shifted"),rows,strict=True):
            tile = frames[example,y:y+7,x:x+7]
            print(name, "cross gray means",tile[:,cross].mean(axis=1))
        print("Nearest cross threshold",(37+168)/2)


if __name__=="__main__":
    inspect(Path(sys.argv[1]))
