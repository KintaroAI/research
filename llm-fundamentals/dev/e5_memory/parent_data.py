"""F617. Distill an ABCD encoder on separate, pinned TinyStories archives."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from recsa_partition import levels
from story_corpus import BASE, canonical
from .audit import load, require, save
from .encode import Encoder
from .model import REV, digest
from .quads import identifier, pack, SEP
from .short_encode import passage_ids

SHARDS = {
    0:"f70e719a1dc8c4a0108cf88007abaff4665716d5191759a6c93200ba71b10074",
    2:"921d4c2efcb313dccc34d6795833672d37cf35505dddc8c332e98d24b8eff2b0",
    3:"1ae85e1df2348ded60ddf89d55907c7dfa7a3ab15e5fab11eb5a8cedf11bc137",
}
SIZE = 1024
LENGTH = SIZE*112+8


def stories(enc, shards, seen, count):
    stream = []
    used = 0
    for number in shards:
        path = BASE / f"data{number:02d}.json"
        require(digest(path) == SHARDS[number], path)
        data = json.loads(path.read_bytes())
        for off in range(0, len(data), 256):
            chunk = []
            for item in data[off:off+256]:
                text = item["story"].strip()
                h = canonical(text)
                if text and h not in seen:
                    chunk.append(text)
                    seen.add(h)
            pieces = enc.tok.backend_tokenizer.encode_batch(chunk, add_special_tokens=False)
            for row in pieces:
                used += 1
                stream.extend(row.ids)
                stream.append(SEP)
                if len(stream) >= count*LENGTH:
                    return np.asarray(stream[:count*LENGTH],dtype="<u2").reshape(count,LENGTH), used
    raise ValueError("short training stream")


def batch(enc, rows, budget):
    rows = [passage_ids(enc, row) for row in rows]
    size = budget // max(map(len, rows))
    out = np.concatenate([enc.batch(rows[i:i+size]) for i in range(0,len(rows),size)])
    require(np.allclose(np.linalg.norm(out,axis=1), 1., atol=1e-5), "invalid E5 vector")
    return out


def block(enc, stream, payloads, banned):
    table = np.empty((SIZE,121),dtype="<u2")
    table[:,0] = 120
    table[:,1:] = stream[np.arange(SIZE)[:,None]*112+np.arange(120)]
    keys = batch(enc,table[:,1:],24576)
    all_rows = np.arange(SIZE)
    owners = np.zeros(SIZE, dtype=int)
    data = []
    for arm in ("Time","Group"):
        order = (all_rows if arm=="Time" else levels(keys,"Group",610,order_only=True)[1])
        pairs = keys[order].astype(np.float64).reshape(-1,2,768).sum(1)
        pairs /= np.linalg.norm(pairs,axis=1,keepdims=True)
        passages = []
        for j, members in enumerate(order.reshape(-1,4)):
            ids = pack(table,all_rows,owners,members)
            if arm == "Time":
                require(np.array_equal(ids,stream[448*j:448*j+456]), "bad overlap")
            name = identifier(ids)
            require(name not in banned, "teacher payload collision")
            payloads.add(name)
            passages.append(ids)
        targets = batch(enc,passages,24576)
        data.append(np.concatenate([pairs.astype('f4').reshape(-1,2,768), targets[:,None,:]],axis=1))
    return np.concatenate(data)


def run(model, top, work):
    work.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    meta = load(top/"meta.json")
    require(meta["revision"] == REV and digest(top/"index.json") == meta["files"]["index.json"],
            "wrong F616 cache")
    banned = set(load(top/"index.json"))
    enc = Encoder(model)
    require(enc.tok.sep_token_id == SEP and not enc.net.training and
            not any(p.requires_grad for p in enc.net.parameters()), "unfrozen E5")
    seen = set()
    valid, va = stories(enc, [0], seen, 8)
    train, tr = stories(enc, [2,3], seen, 64)
    samples = [train[0,:120],train[0,:456],valid[0,:456]]
    fp = batch(enc,samples,24576)
    enc.net.half()
    cos = (batch(enc,samples,24576)*fp).sum(1)
    require(min(cos) >= .999 and float(fp[1]@fp[0]) > float(fp[2]@fp[0]), ("pilot",cos))
    print("Frozen teacher qualified",min(cos),tr,va,flush=True)
    info = dict(shards=SHARDS, revision=REV, train_stories=tr, valid_stories=va,
                min_cos=float(min(cos)), files={}, device=torch.cuda.get_device_name(),
                f616_payloads=len(banned))
    for split, streams in (("valid", valid), ("train", train)):
        file = work/f"{split}.npy"
        rows = np.lib.format.open_memmap(file, mode="w+", dtype="f4",shape=(len(streams)*512,3,768))
        payloads = set()
        for i, stream in enumerate(streams):
            rows[i*512:(i+1)*512] = block(enc, stream, payloads, banned)
            if (i+1)%8 == 0:
                print(split,i+1,len(streams),round(perf_counter()-start,1),"seconds",flush=True)
        rows.flush()
        info[split+"_payloads"] = len(payloads)
        banned.update(payloads)
        info["files"][file.name] = digest(file)
    info["seconds"] = perf_counter()-start
    save(work/"manifest.json",info)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
