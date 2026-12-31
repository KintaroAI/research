"""Self-contained F601 evidence viewer."""
import json
from pathlib import Path
import sys


def build(data,dest):
    root = data/"exp_00601/001_insufficient"
    load = lambda name: json.loads((root/(name+".json")).read_text())
    bundle = {k:load(k) for k in ("known","new","results")}
    bundle["thresholds"] = load("preflight")["thresholds"]
    template = Path(__file__).with_suffix(".html").read_text()
    dest.mkdir(exist_ok=True,parents=True)
    html = dest/"evidence.html"
    html.write_text(template.replace("__EVIDENCE__",json.dumps(bundle,separators=(",",":")).replace("<",r"\u003c")))
    print(html,html.stat().st_size,"bytes")


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
