"""Build a self-contained view from qualified F611 logs. No public passage text."""
import json
from pathlib import Path
import sys

from verify import verify


def read(folder):
    return json.loads((folder / "report.json").read_text())


def render(out, reader):
    verify(out)
    public = read(out / "public")
    rows = read(out / "fixed")["results"] + [r for r in public["results"] if r["dataset"] != "nolima"]
    bridge = read(reader)
    if bridge["digest"] != "334947dfbc0accec040d98b78ac90211a04ae27dbabbaa56205bd6f6419b72a9":
        raise ValueError("unexpected bridge example")
    checks = [json.loads(line) for line in (reader / "queries.jsonl").read_text().splitlines()]
    if len(checks) != 6 or bridge["reader"] != "qwen":
        raise ValueError("expected all six frozen reader checks")
    data = json.dumps(dict(rows=rows, checks=checks), separators=(",", ":")).replace("<", r"\u003c")
    page = Path(__file__).with_name("page.html").read_text().replace("DATA_HERE", data)
    (out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))
