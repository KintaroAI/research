"""Build the offline F597 report from the two verified aggregate files."""
import json
import math
from pathlib import Path
import sys

SIZES = [128, 512, 2048, 8192, 32768, 131072]
METHODS = {"bag", "literal", "peak", "raw96", "common96", "common32"}
CELLS = [f"{f}.{t}" for f in ("original", "reverse", "verbs", "direct") for t in ("past", "now")]


def check(ok, where):
    if not ok:
        raise ValueError(f"inconsistent F597 measurements at {where}")


def validate(data, timing):
    check(set(data) == set(timing["costs"]) == {"known", "new"}, "streams")
    for stream, panel in data.items():
        costs = timing["costs"][stream]
        check(set(panel["methods"]) == METHODS, stream)
        check(costs["queries_and_writes"] == 4096 and costs["stream"] > 0, stream)
        for key, history in panel["methods"].items():
            check(sorted(map(int, history)) == SIZES and costs[key] > 0, key)
            for size in SIZES:
                s = history[str(size)]
                where = (stream, key, size)
                check(s["n"] * 2 == size and s["n"] == s["right"] + s["wrong"] + s["miss"], where)
                check(all(0 <= s[k] <= s["n"] for k in ("right", "wrong", "miss", "false")), where)
                check(0 <= s["changed"][0] <= min(s["right"], s["changed"][1]) <= s["n"], where)
                check(s["changed"][1] <= s["n"] // 2, where)
                cells = [s[x] for x in CELLS]
                check(all(0 <= r <= n == s["n"] // 8 and 0 <= f <= n for r, n, f in cells), where)
                check([sum(v) for v in zip(*cells)] == [s["right"], s["n"], s["false"]], where)
                check(s["bound"] == 2 * math.ceil(math.log2(size + 1)), where)
                for mean, worst in (s["read"], s["insert"]):
                    check(0 < mean <= worst <= s["bound"], where)


def build(data_root, page):
    root = data_root / "exp_00597/001_index"
    results, timing = (json.loads((root / name).read_text()) for name in ("results.json", "time.json"))
    validate(results, timing)
    template = Path(__file__).with_suffix(".html").read_text()
    payload = dict(size=SIZES, methods={k: v["methods"] for k, v in results.items()}, costs=timing["costs"])
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    page.mkdir(parents=True, exist_ok=True)
    target = page / "indexing.html"
    target.write_text(template.replace("/*EVIDENCE*/", raw))
    print("Saved 72 checked F597 measurements in", target)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
