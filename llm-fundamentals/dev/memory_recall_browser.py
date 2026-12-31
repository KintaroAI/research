"""Build an offline F598 viewer from audited records and reader outputs."""
import json
from pathlib import Path
import sys

from memory_recall_audit import audit, check

ARMS = ("peak", "discrete", "literal", "common96", "bag", "latest", "supplied", "full")


def collect(data):
    root = data / "exp_00598" / "001_recall"

    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    streams = {}
    results = read("results")
    for tag in ("known", "new"):
        rows = read(tag + "-rows")
        sources = read(tag + "-sources")
        audit(sources, rows, results[tag])
        # Keep only referenced writes. A null address means no B input.
        used = {t for r in rows for t in r["refs"].values() if t is not None}
        pairs = []
        for i in range(0, len(rows), 2):
            first, last = sorted(rows[i:i + 2], key=lambda r: r["visit"])
            check(first["visit"] == 0 and last["visit"] == 1 and first["gold"] != last["gold"]
                  and first["cutoff"] < last["truth"], ("return", i))
            check(all(first[k] == last[k] for k in ("left", "query", "names")), ("cue", i))
            visits = []
            for r in (first, last):
                predictions = {}
                for key in ARMS:
                    out = r["arms"][key]
                    address = r["truth"] if key == "full" else r["refs"][key]
                    predictions[key] = [address, *out["logits"], out["top"], out["positions"]]
                visits.append(dict(end=r["cutoff"], truth=r["truth"], gold=r["gold"],
                                   predictions=predictions))
            pairs.append(dict(cue=first["left"], query=first["query"], names=first["names"],
                              visits=visits))
        streams[tag] = dict(pairs=pairs, sources={t: sources[t] for t in sorted(used)},
                            scores=results[tag]["scores"])
    return streams


def build(data, out):
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(collect(data), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "recall.html"
    path.write_text(template.replace("__STREAMS__", payload))
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
