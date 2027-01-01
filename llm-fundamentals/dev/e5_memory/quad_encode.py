"""F616. Materialize direct E5 calls on exact four-window payloads."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from .audit import load, require, save, log
from .encode import Encoder, P, Q, hf_version
from .flat import Vectors, dot
from .model import REV, digest
from .pair_audit import SYSTEMS
from .quads import Windows, SEP, identifier
from .short_encode import encode, passage_ids
from .verify_flat import DIGESTS, cases


def collect(sources, short, ref, enc):
    from hashlib import sha256
    bank = Vectors(short)
    tokens = np.load(short/"tokens.npy", mmap_mode="r")
    index, rows, samples = {}, {}, {}
    counts = defaultdict(Counter)
    for panel in ("local", "public", "fixed"):
        prior = ref/"pairs"/panel
        require(load(prior/"report.json")["digest"] == DIGESTS[panel], panel)
        originals = {(r["system"],r["dataset"],r["scale"],r["case"],r["index"]):r for r in log(prior/"queries.jsonl")}
        manifest = []
        for ds, size, case in cases(panel, sources):
            manifest.append([ds, size, case.digest()])
            for arm, plugin in SYSTEMS.items():
                system = Windows(bank, tokens, arm)
                c = counts[arm+"_"+ds]
                at = 0
                # Audit every F615 lower-level result, including partial archives.
                events = [(q.at, q) for q in case.queries] + [(len(case.records), None)]
                for i, (end, cue) in enumerate(events, 1):
                    if at != end:
                        for text in case.records[at:end]:
                            system.observe(text)
                        system.flush()
                        at = end
                        c["snapshots"] += 1
                        for payload, group in system.passages():
                            key = identifier(payload)
                            if key not in index:
                                idx = len(index)
                                index[key] = idx
                                rows[idx] = np.asarray(passage_ids(enc, payload), dtype="<u2")
                            c["groups"] += 1
                            c["payload_tokens"] += len(payload)
                            c["incomplete"] += int(len(group)<4)
                            if len(set(system.owners[group])) > 1:
                                c["multiple_records"] += 1
                            elif max(group)-min(group)+1 == len(group):
                                c["contiguous"] += 1
                            else:
                                c["gapped"] += 1
                            if len(group) == 4:
                                samples.setdefault((arm,ds),index[key])
                    if cue:
                        want = originals.pop((plugin, ds, size, case.id, i))
                        reply = system.ask(cue.text, 4)
                        require(want["at"] == at and all(reply[k] == want[k] for k in reply),
                                ("F615 mismatch",arm,case.id,i))
                c["histories"] += 1
            if len(manifest) % 500 == 0:
                print(panel, len(manifest), ds, len(index), "unique", flush=True)
        actual = sha256(json.dumps(manifest,separators=(",",":")).encode()).hexdigest()
        require(actual == DIGESTS[panel] and not originals, "panel coverage")
        print("Matched F615",panel,len(manifest),len(index),"unique",flush=True)
    return index, rows, list(samples.values()), counts


def qualify(enc, rows, samples):
    require(enc.tok.sep_token_id == SEP, "E5 separator")
    samples.append(max(rows,key=lambda x:len(rows[x])))
    q = enc.split("Which animal barks?", Q)[1][0]
    body = "kettle " * 336
    tails = ["A dog barks. " * 24, "A car drives. " * 30]
    literal = [enc.tok.encode(P+body+end) for end in tails]
    require([len(x) for x in literal] == [460,460] and literal[0][:339] == literal[1][:339],
            "planted fourth window")
    selected = [q] + literal + [rows[i] for i in samples]
    ref = np.concatenate([enc.batch([row]) for row in selected])
    enc.net.half()
    batch = enc.batch(selected)
    cosine = np.einsum("ij,ij->i",ref,batch)
    late = dot(batch[1:3],batch[0])
    require(np.min(cosine) >= .999 and late[0] > late[1], ("precision or cue", cosine,late))
    return dict(precision_pairs=len(selected), min_cosine=float(np.min(cosine)),
                direct_and_changed_tail=late.tolist())


def run(sources, model, short, ref, folder, out):
    require(load(short/"meta.json") == load(ref/"meta.json"), "wrong F615 cache")
    meta = load(short/"meta.json")
    require((meta["width"],meta["overlap"])==(120,8), "window mismatch")
    out.mkdir(exist_ok=True,parents=True)
    folder.mkdir(exist_ok=False,parents=True)
    enc = Encoder(model)
    start = perf_counter()
    index, rows, samples, counts = collect(sources,short,ref,enc)
    prep_s = perf_counter()-start
    pilot = qualify(enc, rows, samples)
    info = dict(revision=REV, short=meta["files"], groups=counts, prep_s=prep_s,
                vectors=len(index), pilot=pilot, longest=max(map(len,rows.values())),
                torch=torch.__version__, transformers=hf_version, numpy=np.__version__,
                gpu=torch.cuda.get_device_name())
    save(out/"admission.json",info)
    print("Admission",pilot,"max input", info["longest"],"unique",len(index),flush=True)
    (folder/"index.json").write_text(json.dumps(index,separators=(",",":")))
    vec = np.lib.format.open_memmap(folder/"vectors.npy",dtype="float32",mode="w+",
                                    shape=(len(index),768))
    info.update(encode(enc,vec,rows))
    info["files"] = {name:digest(folder/name) for name in ("vectors.npy","index.json")}
    for path in (folder,out):
        save(path/"meta.json",info)
    print("Verified vectors",len(index),info["files"],flush=True)


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
