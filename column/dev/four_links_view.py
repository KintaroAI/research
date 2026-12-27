"""Build an offline comparison of C32 and C34 from the saved traces."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def load(folder):
    for line in (folder/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if name in ("evidence.json", "summary.json"):
            assert sha256((folder/name).read_bytes()).hexdigest() == digest
    return json.loads((folder/"evidence.json").read_text()), json.loads((folder/"summary.json").read_text())


def page(base, out):
    four, report = load(out)
    six, prior = load(base)
    assert four["pairs"] == six["pairs"]
    for name, digest in report["baseline"].items():
        assert sha256((base/(name+".json")).read_bytes()).hexdigest() == digest
    data = {}
    for key, case in four["cases"].items():
        assert case["training"] == six["cases"][key]["training"]
        item = dict(layout=case["config"]["layout"], rows=case["training"][384:],
                    flips=case["config"]["flips"] if key.endswith('flips') else [[]]*8,
                    ranks=case["records"]["Adjusted"]["scores"], tracks={}, table={})
        for arm in case["records"]:
            item["table"][arm] = []
            for width, archive, scores in ((4, four, report), (6, six, prior)):
                stats = scores["cases"][key]["stats"][arm]
                item["table"][arm].extend([stats["broken"]["errors"],
                    stats["probes"]["after"]["broken_fair"]["errors"]])
                if arm in ("Adjusted", "Raw"):
                    rec = archive["cases"][key]["records"][arm]
                    item["tracks"][arm+str(width)] = [
                        [[active[0], table] for active, table, _, _ in receiver[384:]]
                        for receiver in rec["trace"]]
        data[key] = item
    html = Path(__file__).with_suffix(".html.in").read_text()
    html = html.replace("__TRIALS__", json.dumps(data, separators=(",", ":")))
    html = html.replace("__PAIRS__", json.dumps(four["pairs"]))
    (out/"comparison.html").write_text(html)
    manifest = out/"SHA256SUMS"
    lines = [line for line in manifest.read_text().splitlines() if line.split()[1] != 'comparison.html']
    lines.append(sha256(html.encode()).hexdigest()+"  comparison.html")
    manifest.write_text("\n".join(lines)+"\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    page(**vars(parser.parse_args()))
