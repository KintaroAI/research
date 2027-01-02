"""F660. Verify pair exposure and write E5 events before either role is queried.

CLI QWEN E5 PRIOR PREFIX TEACHER RED VARIED PERSIST OUT SPEC. Only E5 is run
here. The reader stage verifies the Qwen weights and supplies the questions.
"""
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from memory_fetch import FILES as READER_FILES, REV as QWEN
from . import held_pairs, persist_colors
from .audit import load, require, save
from .continue_model import TRAIN_SUFFIXES
from .encode import Encoder, P
from .model import digest, REV
from .read_cases import events
from .read_path import configure

PERSIST = "543bcb9cd5d43ee66921e54f83d7da467849c9c2c3c5518f457a9e8aa0c343a9"
FILES = ("grid.json","x.npy","nearest.npy")


def scaling(prior):
    """Match prefix_model.fresh using only the original F627 training bank."""
    x,ids,table = [np.load(prior/f,allow_pickle=False) for f in
                   ("train.npy","train_ids.npy","table.npy")]
    vocab = np.unique(ids)
    require(x.shape==(2688,768) and x.dtype==np.float32 and ids.shape==(2688,8)
            and table.shape==(len(vocab),2048),"normalization inputs")
    energy = np.square(table,dtype=np.float64).mean(1)
    rms = np.sqrt(energy[np.searchsorted(vocab,ids)].mean())
    return dict(mean=x.mean(0,dtype=np.float64).astype(np.float32),
                std=x.std(0,dtype=np.float64).astype(np.float32),rms=np.asarray(rms,np.float32))


def sources(prior,prefix,teacher,red,varied,persist):
    """Verify the complete chain of archived inputs without creating a reader."""
    proof = persist_colors.sources(prior,prefix,teacher,red,varied)
    require(digest(persist/"audit.json")==PERSIST,"F654 audit")
    report = load(persist/"audit.json")
    require(report["passed"] and report["red_sha256"]==persist_colors.RED and
            report["varied_sha256"]==persist_colors.VARIED and
            all(digest(persist/f)==h for f,h in report["files"].items()),"F654 source files")
    archive = held_pairs.grid()
    prior_gate = load(prior/"qualification.json")
    require(archive["questions"]==list(TRAIN_SUFFIXES) and
            report["pairs"]==[p["names"] for p in archive["pairs"][:8]] and
            report["colors"]==archive["colors"] and
            prior_gate["archive"]["revision"]==REV and proof["reader"]["revision"]==QWEN and
            prior_gate["reader"]==proof["reader"]==load(persist/"run.json")["reader"],
            "source grid, reader or encoder")
    norm = scaling(prior)
    hashes = {}
    for arm,root in (("red",red),("varied",varied)):
        for folder,phase,step in ((root,"initial",1024),(persist/arm,"final",2048)):
            state = torch.load(folder/"final.pt",map_location="cpu",weights_only=True)["model"]
            encoded = sha256()
            for k,value in sorted(state.items()):
                require(value.dtype==torch.float32 and torch.isfinite(value).all().item(),"state")
                encoded.update(value.contiguous().numpy().tobytes())
            actual = encoded.hexdigest()
            require(actual==report["states"][arm][phase] and all(
                    np.array_equal(state[k].numpy(),v) for k,v in norm.items()),
                    (arm,step,"projection state or normalization"))
            hashes[arm.capitalize()+str(step)] = actual
    require(len(set(hashes.values()))==4,"repeated state")
    streams = persist_colors.schedules()
    for arm,n in (("red",1),("varied",4)):
        data = np.load(persist/(arm+".npy"),allow_pickle=False)
        require(data.dtype==np.int64 and np.array_equal(data,streams[arm].numpy()),
                "training schedule drift")
        freq = np.bincount((2*data[...,0]+data[...,1]).ravel(),minlength=512).reshape(8,8,4,2)
        require((freq[:,:n]==512//n).all() and not freq[:,n:].any() and
                np.array_equal(np.unique(data[...,0]),candidates(n)),"gradient exposure")
    return dict(prior=dict(train=proof["train"],teacher=persist_colors.acquire.PINS,
                           red=persist_colors.RED,varied=persist_colors.VARIED,persist=PERSIST),
                questions=list(TRAIN_SUFFIXES),reader=proof["reader"],revision=REV,states=hashes,
                normalization=dict(train_events=2688,pairs=84,colors=8,
                    hashes={k:sha256(v.tobytes()).hexdigest() for k,v in norm.items()}))


def candidates(n):
    return np.array([32*p+4*c+j for p in range(8) for c in range(n) for j in range(4)],np.int64)


def nearest(x):
    """Copy one schedule-visible address per event for both questions."""
    result = []
    for n in (1,4):
        ids = candidates(n)
        score = np.einsum("id,jd->ij",x,x[ids],dtype=np.float64,optimize=False)
        chosen = ids[score.argmax(1)]
        require(np.array_equal(chosen[ids],ids),"nearest self retrieval")
        result.append(chosen)
    return np.stack(result)


def encode(encoder,strings):
    parts = []
    for event in strings:
        part, = encoder.split(event,P)[1]
        parts.append(part)
    require(all(len(v)==12 for v in parts),"unexpected E5 tokenization")
    return np.concatenate([encoder.batch(parts[i:i+128]) for i in range(0,len(parts),128)])


def bank(encoder,prior,archive):
    train = events("train")
    require(train==load(prior/"train_events.json") and len(train)==2688,"F627 order")
    original = np.load(prior/"train.npy",allow_pickle=False)
    # Retain all original batch shapes, including rows omitted from this study.
    regenerated = encode(encoder,train)
    require(original.dtype==regenerated.dtype==np.float32 and
            original.shape==regenerated.shape==(2688,768) and
            original.tobytes()==regenerated.tobytes(),"F627 E5 byte parity")
    indices = np.array([32*p["index"]+j for p in archive["pairs"] if p["split"]=="train"
                        for j in range(32)])
    selected = archive["events"]
    outside = selected[len(indices):]
    require(len(indices)==1440 and len(outside)==672 and
            [train[i] for i in indices]==selected[:len(indices)] and
            set(outside).isdisjoint(train),"normalization partition")
    x = np.concatenate((regenerated[indices],encode(encoder,outside)))
    require(x.shape==(2112,768) and x.dtype==np.float32 and np.isfinite(x).all() and
            np.all(np.abs(np.linalg.norm(x,axis=1)-1.)<1.e-5) and
            len(np.unique(x,axis=0))==len(x),"E5 uniqueness or unit length")
    overlaps = {}
    for split in ("pilot","test"):
        old = set(load(prior/(split+"_events.json")))
        require(old.isdisjoint(train),"F627 pair partition")
        overlaps[split] = len(old.intersection(outside))
    return x,overlaps


def verify(prior,prefix,teacher,red,varied,persist,out,spec):
    report = load(out/"bank.json")
    require(report["files"]=={k:digest(out/k) for k in FILES} and
            report["spec_sha256"]==digest(spec) and report["counts"]==held_pairs.COUNTS and
            report["fixtures"]==held_pairs.fixtures() and load(out/"grid.json")==held_pairs.grid(),
            "event bank, spec or eligibility changed")
    original = sources(prior,prefix,teacher,red,varied,persist)
    require(all(report[k]==v for k,v in original.items()),"changed model or training inputs")
    return report


def run(qwen,e5,prior,prefix,teacher,red,varied,persist,out,spec):
    configure()
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh event bank required")
    start = perf_counter()
    require(digest(qwen/"tokenizer.json")==READER_FILES["tokenizer.json"],"Qwen tokenizer")
    source = sources(prior,prefix,teacher,red,varied,persist)
    checks = held_pairs.fixtures()
    archive = held_pairs.grid()
    encoder = Encoder(e5)
    x,overlap = bank(encoder,prior,archive)
    addresses = nearest(x)
    save(out/"grid.json",archive)
    np.save(out/"x.npy",x,allow_pickle=False)
    np.save(out/"nearest.npy",addresses,allow_pickle=False)
    report = dict(**source,counts=held_pairs.COUNTS,fixtures=checks,
                  files={k:digest(out/k) for k in FILES},spec_sha256=digest(spec),
                  prior_event_overlap=overlap,positions=(2688+672)*12,
                  nearest_dots=len(x)*(32+128),seconds=perf_counter()-start,
                  peak_bytes=torch.cuda.max_memory_allocated())
    save(out/"bank.json",report)
    print("F660 pair census",report["counts"],"F627 prior event overlap",overlap,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
