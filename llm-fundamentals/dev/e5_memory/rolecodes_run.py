"""F635. Frozen reader evaluation and deterministic replay on stored payloads."""
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from memory_reader import Reader, START, END
from .audit import require, load, save
from .campaign import verify
from .codes import decode
from .codes_audit import archive
from .codes_score import ALL
from .model import digest
from .read_eval import diagnostic
from .read_fit import load_adapter
from .read_path import configure, assemble, answer, lexical
from .rolecodes_gate import sources
from .rolecodes_score import compare, collisions


def transcribe(name, payload, books, storage, model, table, train):
    """No query, text correction or nearest-token selection in the prediction path."""
    restored = decode(payload,"IDByte" if name=="Broken" else name,books)
    require(sha256(restored.tobytes()).hexdigest()==storage["decoded_sha256"],(name,"changed bytes"))
    slots = model(torch.as_tensor(restored,device=table.device))
    require(torch.isfinite(slots).all().item(),(name,"nonfinite projection"))
    return assemble(slots,table,train),slots


@torch.no_grad()
def evaluate(prior, source, qwen, out, spec):
    configure()
    proof = verify(out,spec)
    info, books = sources(prior,source)
    require(load(source/"audit.json")["methods"]["Raw"]["kept"]==8154,"passage reference")
    reader = Reader(qwen)
    require(info["reader"]==reader.info==proof["reader"],"reader")
    model = load_adapter(prior,"cuda")
    table = torch.as_tensor(np.load(prior/"table.npy"),device="cuda")
    train = np.load(prior/"train_ids.npy")
    rows = load(out/"reference.json")["rows"]
    first = reader.embed(reader.tokens([START]).expand(len(rows),-1))
    last = reader.embed(reader.tokens([r["suffix"]+END for r in rows]))
    ceiling,times,details = {},{},{}
    for name in ALL:
        payload = archive(out/(name+".npz"))
        for r in rows:
            r["address"][name] = r["address"]["Soft"]
        torch.cuda.synchronize()
        start = perf_counter()
        soft,slots = transcribe(name,payload,books,proof["storage"][name],model,table,train)
        torch.cuda.synchronize()
        took = perf_counter()-start
        times[name] = answer(reader,rows,name,first,last,soft)
        times[name]["decode_project_s"] = took
        ceiling[name] = collisions(rows,payload,name)
        require(ceiling[name]["reversal_pairs"]==192,"coverage")
        if name=="Raw":
            require(all(r[k]["Raw"]==r[k]["Soft"] for k in ("pred","top") for r in rows),
                    "F627 raw reader changed")
        # Diagnose transcription separately after all decisions have been made for the arm.
        nearest = assemble(lexical(slots,table,train),table,train)
        details[name] = diagnostic(reader,np.load(prior/"test_ids.npy"),soft,nearest)
    scores = compare(rows,ALL)
    for name,v in scores.items():
        require(v["panels"]<=ceiling[name]["panel_ceiling"],(name,"collision bound"))
        print(name,"kept",v["retained"],"solved",v["panels"],"rows",v["rows"],
              "collisions",ceiling[name]["collisions"],flush=True)
    return dict(rows=rows, metrics=scores, collision=ceiling, storage=proof["storage"],
                reconstruction=details,timing=times,peak_bytes=torch.cuda.max_memory_allocated())


def run(mode, prior, source, qwen, out, spec):
    main = out/"summary.json"
    replay = out/"replay.json"
    require(mode in ("run","replay") and (mode=="replay")==main.exists()
            and not replay.exists(),"expected fresh output or existing run")
    data = evaluate(prior,source,qwen,out,spec)
    if mode=="run":
        save(main,data)
        return
    original = load(main)
    require(original.keys()==data.keys(),"coverage")
    for k,v in data.items():
        if k not in ("timing","peak_bytes"):
            require(v==original[k],("replay",k))
    save(replay,dict(summary=digest(main),timing=data["timing"],peak_bytes=data["peak_bytes"],
                     decisions=len(data["rows"])*len(ALL)))
    print("Replayed all questions, top two tokens and logits, diagnostics and joint panels.")


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
