"""Add F616 routing costs and the first missing-source stage to the shared view."""
import json
from pathlib import Path
import runpy
import sys

TEMPLATE = Path(__file__).resolve().parents[1] / "00615-e5-short/page.py"


def insert_routing(page, data, out):
    summary = json.loads((out/"summary.json").read_text())
    windows = json.loads((out/"lost_windows.json").read_text())
    entries, detail = [], []
    for i, name in enumerate(("Time", "Group")):
        result, = (r for r in summary[name]["pairs"]["public"] if r["dataset"] == "longmemeval")
        work = [result[field+"_reads"] for field in ("top", "pair", "leaf")]
        losses = [result["lost_upper"], result["lost_pair"], result["lost_at_rank"]]
        matched = data["changes"]["all"]
        if (sum(work) != data["tasks"][0]["rows"][i+6]["reads"] or
                sum(losses) != matched["wins"][i+4]-matched["both"][i+4][i+6]):
            raise ValueError("inconsistent cost or loss breakdown")
        label = "Time" if i == 0 else "Similarity"
        w = windows[name]["counts"]
        if w["lost_queries"] != sum(losses) or w["source_present"] != sum(losses[1:]):
            raise ValueError("window audit does not match the source audit")
        detail.append(f'<b>{label}</b> · On {w["source_present"]} of {sum(losses)} losses, '
                      f'ABCD kept a window for every missing session. It kept the strongest '
                      f'previously selected window for each missing session on {w["best_window_present"]} '
                      f'of those {sum(losses)} losses.')
        reads = data["tasks"][0]["rows"][i+4]["reads"]
        entries.append(f'<tr><th scope="row">{label}</th>' +
                       ''.join(f'<td>{n:,}</td>' for n in [*losses, sum(losses), *work, sum(work)])+
                       f'<td>{1-sum(work)/reads:.1%}</td></tr>')
    panel = """
<h2>Where did the two-level successes go?</h2>
<p>Across all 470 eligible LongMemEval questions, each row compares the three-level search with
its own 120-token pair baseline. Each loss counts once, at the first stage where a required
session disappeared. A different window from the same session still counts as present.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Losses and work by stage">
<table id="stages"><thead><tr><th>Order</th><th>Lost at ABCD</th><th>At pairs</th><th>At rank</th>
<th>Total lost</th><th>ABCD reads</th><th>Pair reads</th><th>Window reads</th>
<th>Total reads</th><th>Saved vs pairs</th></tr></thead><tbody>""" + ''.join(entries) + """</tbody>
</table></div>
<p>""" + "</p><p>".join(detail) + """</p>
<p class="note">Reads count vector comparisons for all 500 requests. Score every ABCD summary,
open up to 16 groups, score their pairs and open up to eight pairs. The final ranking uses the
original windows and returns up to four distinct sessions. The top scan still grows linearly.</p>
"""
    anchor = "<h2>Evidence and cost by task</h2>"
    if page.count(anchor) != 1:
        raise ValueError("missing comparison table")
    return page.replace(anchor, panel+anchor)


if __name__ == "__main__":
    args = list(map(Path, sys.argv[1:]))
    if len(args) != 4:
        sys.exit("usage: python page.py LONGFLAT LONGPAIRS SHORT DIRECT")
    base = runpy.run_path(str(TEMPLATE))
    data = base["assemble"](*args)
    page = insert_routing(base["PAGE"], data, args[-1])
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    (args[-1]/"index.html").write_text(page.replace("DATA",payload), encoding="utf8")
