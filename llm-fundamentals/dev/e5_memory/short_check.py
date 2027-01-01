"""F615 qualification and independent replay on the same F611 inputs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from .audit import load, require
from .flat import Vectors, Flat, key
from .pairs import Pairs
from . import verify_flat, verify_pairs


def check_inputs(folder, old, sources):
    bank = Vectors(folder)
    previous = Vectors(old)
    require(previous.index.keys() == bank.index.keys(), "changed input manifest")
    tokens = np.load(folder/"tokens.npy", mmap_mode="r")
    n = len(bank.vectors)
    require(tokens.shape == (n, 121) and tokens.dtype == np.uint16, "token table")
    require(tokens[:, 0].max() == 120, "short window width")
    copied = set()
    for panel, expected in verify_flat.DIGESTS.items():
        records = []
        seen = set()
        for family, size, case in verify_flat.cases(panel, sources):
            records.append([family, size, case.digest()])
            for prefix, rows in (("query: ", [q.text for q in case.queries]), ("passage: ", case.records)):
                for text in rows:
                    h = key(prefix+text)
                    a, b = bank.index[h]
                    if prefix == "query: ":
                        require(b == a+1 and tokens[a, 0] == 0, "question rows")
                    if b == a+1:
                        copied.add(h)
            if (family, size) in seen:
                continue
            seen.add((family, size))
            flat = Flat(bank)
            time, group = (Pairs(bank, order, 1 << 24) for order in ("Time", "Group"))
            at = 0
            for q in case.queries:
                for system in (flat, time, group):
                    for text in case.records[at:q.at]:
                        system.observe(text)
                    if at != q.at:
                        system.flush()
                at = q.at
                want = flat.ask(q.text, 4)
                for system in (time, group):
                    got = system.ask(q.text, 4)
                    require(got["ranking"] == want["ranking"] and got["candidates"] == want["reads"],
                            (case.id, at, "exhaustive"))
        require(sha256(json.dumps(records,separators=(",", ":")).encode()).hexdigest()
                == expected, (panel, "digest"))
        print(panel, len(records), "verified histories and first-case exhaustive parity", flush=True)
    for h in copied:
        a, b = bank.index[h]
        c, d = previous.index[h]
        require(b-a == d-c == 1 and np.array_equal(bank.vectors[a], previous.vectors[c]),
                "unchanged vector differs")
    require(len(copied) == load(folder/"meta.json")["copied"], "coverage")
    print("Identical copies incl. questions", len(copied), flush=True)


def run(sources, old, out, replay):
    folder = Path(os.environ["E5_CACHE"])
    meta = load(folder/"meta.json")
    require(meta == load(out/"meta.json") and meta["width"] == 120 and meta["overlap"] == 8,
            "short cache changed")
    if replay:
        bank = Vectors(folder)
        matrix, index = verify_flat.load_cache(folder)
        for panel in verify_flat.DIGESTS:
            verify_flat.replay(out/"scan"/panel, sources, matrix, index)
            verify_pairs.replay(out/"pairs"/panel, sources, matrix, index)
    else:
        check_inputs(folder, old, sources)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), sys.argv[4:] == ["--replay"])
