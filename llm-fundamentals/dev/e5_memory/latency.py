"""Shared cost of a fresh question. Isolated from the CPU search over saved vectors."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from .encode import Encoder, Q
from .inputs import cases
from .flat import Vectors


def sample(root, model, folder):
    inputs = {}
    for panel, name, case in cases(root):
        items = inputs.setdefault(name, [])
        for q in case.queries:
            if q.text not in items and len(items)<8:
                items.append(q.text)
    encoder = Encoder(model)
    encoder.net.half()
    bank = Vectors(folder)
    rows = []
    for name, items in inputs.items():
        for index, query in enumerate(items):
            _, (tokens,) = encoder.split(query,Q)
            encoder.batch([tokens])  # warm up this shape before the timed call
            ms = []
            for _ in range(5):
                t = perf_counter()
                _, (ids,) = encoder.split(query,Q)
                result, = encoder.batch([ids])  # synchronous CPU result
                ms.append(1000*(perf_counter()-t))
            memo, = bank.get(query,True)
            similarity = float(np.dot(result,memo))
            if similarity < .999 or not np.isfinite(similarity):
                raise ValueError("different cached text")
            rows.append(dict(dataset=name,index=index,tokens=len(tokens),single_ms=ms,cosine=similarity))
    times = [np.median(x["single_ms"]) for x in rows]
    return dict(gpu=torch.cuda.get_device_name(), count=len(rows),
                p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                min_cosine=min(x["cosine"] for x in rows),samples=rows)


if __name__ == "__main__":
    root, model, cache, out = map(Path,sys.argv[1:])
    data = sample(root, model, cache)
    (out/"latency.json").write_text(json.dumps(data,indent=2))
    print({k:v for k,v in data.items() if k!="samples"})
