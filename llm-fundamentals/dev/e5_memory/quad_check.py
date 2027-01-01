"""F616. Check frozen source IDs and test exhaustive upper routing before scoring."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from .audit import load, require, save
from .flat import key, dot
from .encode import Encoder, Q, P
from .pairs import Pairs
from .quads import system
from .verify_flat import DIGESTS, cases
from .verify_quads import load_top


def fourth_only(enc):
    """Keep A, B and C fixed, including the overlap between C and D."""
    tails = ["A dog barks. " * 22 + "Dog.", "A car drives. " * 28]
    variants = [enc.tok.encode(P+"kettle "*344+tail) for tail in tails]
    require(all(len(row) == 460 for row in variants) and variants[0][:347] == variants[1][:347],
            "first three windows changed")
    cue = enc.split("Which animal barks?", Q)[1][0]
    scores = []
    for half in (False, True):
        if half:
            enc.net.half()
        q, yes, no = enc.batch([cue, *variants])
        values = dot(np.stack((yes,no)), q).tolist()
        require(values[0] > values[1], ("fourth-only cue", values))
        scores.append(values)
    return scores


def check_text(tok, bank, tokens, records):
    """Re-tokenize all unique original records independently of F615's window builder."""
    require(tok.token_to_id("[SEP]") == 102 and len(tok.encode("passage: ").ids) == 4,
            "special tokens")
    ids = list(records)
    total = 0
    for offset in range(0, len(ids), 256):
        batch = ids[offset:offset+256]
        original = tok.encode_batch([records[h] for h in batch], add_special_tokens=False)
        for h, item in zip(batch, original, strict=True):
            source = item.ids
            total += len(source)
            start, stop = bank.index[h]
            pos = 0
            for row in tokens[start:stop]:
                length = int(row[0])
                require(0 < length <= 120 and row[1:1+length].tolist() == source[pos:pos+120],
                        ("changed source", h, pos))
                pos += 112
            require(pos-112+length == len(source), ("tail", h))
    return total


def run(sources, ref, out, model):
    short, top = (Path(os.environ[k]) for k in ("E5_CACHE", "ABCD_CACHE"))
    meta = load(top/"meta.json")
    require(meta == load(out/"meta.json") and meta["longest"] <= 487 and
            meta["encoded"] == meta["vectors"], "direct cache")
    require(load(short/"meta.json") == load(ref/"meta.json"), "F615 cache")
    load_top(top, short)
    records = {}
    checked = {}
    for panel, digest in DIGESTS.items():
        manifest, seen = [], set()
        count = 0
        for ds, size, case in cases(panel, sources):
            manifest.append([ds, size, case.digest()])
            for text in case.records:
                records[key("passage: "+text)] = text
            if (ds, size) in seen:
                continue
            seen.add((ds, size))
            for arm in ("Time", "Group"):
                full = system(arm)
                full.limit = 1 << 24
                normal = system(arm)
                pair = Pairs(normal.bank, arm)
                at = 0
                for cue in case.queries:
                    for reader in (full, normal, pair):
                        for record in case.records[at:cue.at]:
                            reader.observe(record)
                        if cue.at != at:
                            reader.flush()
                    for field in ("keys", "order", "summaries", "owners"):
                        for candidate in (full, normal):
                            require(np.array_equal(getattr(candidate,field), getattr(pair,field)),
                                    (field, arm, case.id))
                    at = cue.at
                    want = pair.ask(cue.text,4)
                    groups = (len(pair.keys)+3)//4
                    want["reads"] += groups
                    require(full.ask(cue.text,4) == want, ("exhaustive",arm,case.id))
                    got = normal.ask(cue.text,4)
                    require(got["reads"] <= groups+48 and
                            (groups > 16 or got == want), ("limit",arm,case.id))
                    count += 1
        require(sha256(json.dumps(manifest,separators=(",",":")).encode()).hexdigest() == digest,
                (panel, "digest"))
        checked[panel] = count
        print(panel, len(manifest), "histories and", count, "full openings verified", flush=True)
    enc = Encoder(model)
    scores = fourth_only(enc)
    print("Fourth-only matched / altered, fp32 and fp16", scores, flush=True)
    n = check_text(enc.tok.backend_tokenizer, normal.bank, normal.tokens, records)
    require(n == load(short/"meta.json")["unique_content_tokens"]["passage: "], "source coverage")
    save(out/"qualification.json", dict(records=len(records), tokens=n, full_openings=checked,
                                       fourth_only=scores))
    print("Rebuilt",n,"original WordPieces from",len(records),"distinct records",flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
