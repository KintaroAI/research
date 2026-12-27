"""CPU replay of the input order, substitutions and passage checks for F00087."""

from hashlib import sha256
import numpy as np
import torch

import fresh_excerpts as ex


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def replay():
    train,probe,_=ex.mt.corpora()
    other,tests,_=ex.corpus()
    generator=torch.Generator().manual_seed(2703)
    offsets=(torch.randperm(6144,generator=generator)*128).numpy()
    require(len(train["H"])==len(offsets)*128+1,"H starting positions")
    old = {k:train[k] for k in ("S","G")}
    for i,k in enumerate("SG"):
        permutation=np.random.default_rng(2740+i).permutation(1024)
        earlier=other[k][np.argsort(permutation)].tobytes()
        require(sha256(earlier).hexdigest()==ex.CHECK[k],"Return stream alignment")
        old["return-"+k]=earlier
    old_probes={k:probe[k] for k in ("S","G")}
    for k in "SG":
        old_probes["end-"+k]=tests["end-"+k].tobytes()

    raw = np.frombuffer(train["H"],np.uint8)[offsets[:512,None]+np.arange(129)]
    inputs={}
    for key in ("H","ae","io","nt","bp","mw","ck","qz"):
        letters=key.encode() if key!="H" else b""
        transform=bytes.maketrans(letters,letters[::-1])
        new=train["H"].translate(transform)
        test=probe["H"].translate(transform)
        require(new.translate(transform)==train["H"] and test.translate(transform)==probe["H"],
                key+" reversal")
        require(not ex.mt.matches(test,{**old,"continuation":new}),key+" H test leakage")
        for name,passage in old_probes.items():
            require(not ex.mt.matches(passage,{"continuation":new}),key+" older test leakage "+name)
        seq=np.frombuffer(new,np.uint8)[offsets[:512,None]+np.arange(129)]
        read=np.lib.stride_tricks.sliding_window_view(np.frombuffer(test,np.uint8),129)[::128]
        require(read.shape==seq.shape==(512,129), "Wrong data shape")
        count=sum(raw[:,1:].tobytes().count(bytes([v])) for v in letters)
        starts=sum(raw[:,0].tobytes().count(bytes([v])) for v in letters)
        require(count==np.count_nonzero(raw[:,1:]!=seq[:,1:]) and starts==np.count_nonzero(raw[:,0]!=seq[:,0]),
                key+" context or target count")
        inputs[key]=dict(targets=count,contexts=starts,train=digest(seq),probe=digest(read))
    return digest(offsets),inputs


if __name__=="__main__":
    order,cases=replay()
    print("Permutation",order)
    for name,data in cases.items():
        print(name,data["targets"],"targets,",data["contexts"],"contexts")
