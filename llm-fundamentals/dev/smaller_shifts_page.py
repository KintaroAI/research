"""Render the archived scores without loading a model or the training data."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def render(out):
    record=json.loads((out/"summary.json").read_text())
    traces={}
    for key,group in record["arms"].items():
        traces[key]={}
        for order in group:
            with np.load(out/key/(order+"-winner.npz"),allow_pickle=False) as z:
                traces[key][order]={k:z[k].tolist() for k in ("live","saved","choice","routed")}
    template=Path(__file__).with_name("smaller_shifts.html.in").read_text()
    for name,payload in (("__RECORD__",record),("__TRACES__",traces)):
        template=template.replace(name,json.dumps(payload,separators=(",",":"),allow_nan=False))
    (out/"comparison.html").write_text(template)
    targets=sorted(p for p in out.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
    (out/"SHA256SUMS").write_text("".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n" for p in targets))
