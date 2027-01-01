"""F618 qualification. Opening the added level fully must give F617 on every query."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import long_scan, mean_group, octets
from .audit import load, log, require, save
from .verify_flat import DIGESTS, cases


def reference(folder, name, digest):
    info = load(folder/"report.json")
    require(info["digest"] == digest and info["k"] == 4, folder)
    return {(r["dataset"], r["scale"], r["case"], r["index"]):r
            for r in log(folder/"queries.jsonl") if r["system"] == f"../dev/e5_memory/{name}.py"}


def compare(row, got, at, key, added=0):
    require(row["at"] == at and row["reads"]+added == got["reads"] and
            all(got[k] == row[k] for k in ("ranking","candidates")), key)


def run(sources, scan, ref, three, out):
    out.mkdir(parents=True,exist_ok=True)
    require(not (out/"qualification.json").exists(), "new output folder needed")
    old = load(Path(os.environ["E5_LONG"])/"meta.json")
    short = load(Path(os.environ["E5_CACHE"])/"meta.json")
    require(old == load(scan/"meta.json") and short == load(ref/"meta.json")
            and short["reference"] == old["files"] and
            short["files"] == load(three/"qualification.json")["short"] and
            (short["width"],short["overlap"],old["width"],old["overlap"]) ==
            (120,8,480,32), "cache mismatch")
    counts, ceilings = {}, []
    for panel,digest in DIGESTS.items():
        original = reference(scan/panel, "flat", digest)
        prior = reference(three/panel, "mean_group", digest)
        manifest, seen = [], set()
        n = 0
        for ds,size,case in cases(panel,sources):
            manifest.append([ds,size,case.digest()])
            first = (ds,size) not in seen
            seen.add((ds,size))
            flat = long_scan.create(None)
            full = octets.create(None)
            full.width8 = 1 << 24
            if first:
                baseline = mean_group.create(None)
            at = 0
            for j,q in enumerate(case.queries,1):
                key = (ds,size,case.id,j)
                require(np.array_equal(flat.bank.get(q.text,True),full.bank.get(q.text,True)),
                        ("changed query",key))
                if at != q.at:
                    for reader in ([full,flat,baseline] if first else [full,flat]):
                        for record in case.records[at:q.at]:
                            reader.observe(record)
                        reader.flush()
                    at = q.at
                if first:
                    for field in ("order","keys","owners","summaries","first","messages","minimum"):
                        require(np.array_equal(getattr(full,field),getattr(baseline,field)),field)
                    compare(prior[key],baseline.ask(q.text,4),at,key)
                compare(original.pop(key),flat.ask(q.text,4),at,key)
                groups = (len(full.keys)+7)//8
                require(groups == len(full.octets), ("top count",key))
                compare(prior.pop(key),full.ask(q.text,4),at,key,groups)
                if ds == "longmemeval":
                    ceilings.append(groups+112)
                n += 1
        actual = sha256(json.dumps(manifest,separators=(",",":")).encode()).hexdigest()
        require(not prior and not original and actual == digest, panel)
        counts[panel] = n
        print(panel, len(manifest), "histories and",n,"matched flat and exhaustive rankings",flush=True)
    require(len(ceilings)==500 and sum(ceilings)==119185, "changed primary budget")
    save(out/"qualification.json",dict(short=short["files"],long=old["files"],
                                      digests=DIGESTS,queries=counts,bound=sum(ceilings)))


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
