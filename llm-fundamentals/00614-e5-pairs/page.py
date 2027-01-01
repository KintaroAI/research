"""Offline F614 comparison of paired and deep searches at the same cutoff."""
import json
from pathlib import Path
import sys

from e5_memory.audit import FLAT, load, require
from e5_memory.pair_audit import SYSTEMS, DEEP
from e5_memory.verify_flat import DIGESTS


def build(flat, deep, out):
    data = load(out/"summary.json")
    old = load(deep/"summary.json")
    checks = load(out/"diagnostics.json")
    siblings = load(out/"siblings.json")["totals"]
    def main(d, arm):
        return next(x for x in d[arm]["public"] if x["dataset"] == "longmemeval")
    def count(d, arm):
        return main(d, arm)["retained"]
    pieces = [HEADER]
    table = []
    for arm, label in (("Time", "Time"), ("Group", "Similarity")):
        r, v = main(data, arm), checks["totals"][arm]
        require(r["retained"] == v["kept"] and v["flat_wins"] == r["baseline"] == 392, arm)
        before = count(old, arm)
        retained = v["kept"]
        require(before + v["recovered"] - v["dropped"] == retained, arm)
        pieces.append(f"""<article><b>{label} order</b>
          <h2>{before} → {retained} <small>of 392</small></h2>
          <div class="track"><i style="width:{100*r["fraction"]:.2f}%"></i></div>
          <p>{100*r["fraction"]:.1f}% retained · {v["recovered"]} recovered · {v["dropped"]} lost</p>
          <small>{r["gained"]} new successes beyond the scan → {r["candidate"]} complete results</small></article>""")
        for title, entry in (("Deep", main(old, arm)), ("Pairs", r), ("Old bottom only", siblings[arm])):
            cost = entry["comparison_ratio"] if "comparison_ratio" in entry else entry["reads"]/entry["flat_reads"]
            table.append(f'<tr><th>{label} · {title}</th><td>{entry["retained"]}</td>'
                         f'<td>{entry["gained"]}</td><td>{entry["lost"]}</td>'
                         f'<td>{entry["retained"]+entry["gained"]}</td><td>{cost*100:.1f}%</td></tr>')
    pieces.append(MIDDLE)
    pieces.extend(table)
    pieces.append(DETAIL)
    traces = {a:[(r["first_cover"], r["support_count"]) for r in checks["cases"]
                 if r["arm"] == a and r["flat"]] for a in SYSTEMS}
    pieces.append('<script>const coverage=' + json.dumps(traces) + ';</script>' + SLIDER)
    sources = [(flat, FLAT), (deep, DEEP["Time"]), (out, SYSTEMS["Time"]),
               (deep, DEEP["Group"]), (out, SYSTEMS["Group"])]
    titles = {"musique":"MuSiQue", "longmemeval":"LongMemEval", "locomoplus":"LoCoMo-Plus",
              "nolima-fixed":"NoLiMa isolated", "nolima":"NoLiMa host", "mqar":"MQAR copies",
              "chains":"Chains", "constraints":"Constraints", "bridges":"Bridges", "revisions":"Revisions"}
    for panel in ("public", "fixed", "copy", "local"):
        reports = {p:load(p/panel/"report.json") for p in (flat, deep, out)}
        require(all(r["digest"] == DIGESTS[panel] and r["k"] == 4 for r in reports.values()), panel)
        systems = [{(x["dataset"], x["scale"]):x for x in reports[p]["results"]
                    if x["system"] == s} for p,s in sources]
        for key in systems[0]:
            if panel == "local" and key[0] == "mqar":
                continue
            scores = [s[key]["scores"]["em_all" if panel == "copy" else "all"] for s in systems]
            require(len({x["n"] for x in scores}) == 1, key)
            size = "" if key[1] == "mixed" else f" · {key[1]:,}"
            pieces.append(f'<tr><th>{titles[key[0]]}{size}</th><td>{scores[0]["n"]:,}</td>'
                          + ''.join(f'<td>{x["total"]:,}</td>' for x in scores) + '</tr>')
    pieces.append('</tbody></table></div><p>For the full protocols and limitations see F612, F613 and F614.</p></main></body></html>')
    (out/"index.html").write_text(''.join(pieces))


HEADER = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>One layer of memory · F614</title>
<style>
body{background:#f3f6fa;color:#1d3041;font:16px/1.5 system-ui;margin:0}
main{max-width:970px;margin:auto;padding:3rem 5vw}
h1{font-size:clamp(2rem,5vw,3.6rem);letter-spacing:-.04em;line-height:1.1;margin:.4em 0}
h2{font-size:1.45rem;margin:1.7em 0 .3em}p{max-width:80ch;margin:.6rem 0 1rem}
article h2{font-size:2rem;margin:.35rem 0}small{font-size:.9rem}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(22rem,100%),1fr));gap:1em}
article{color:white;background:#17344f;padding:1.3rem;border-radius:1rem}
article b{color:#8de0cf}.track{height:10px;background:#466078;border-radius:.5em;position:relative}
.track:after{content:'';position:absolute;left:90%;height:18px;top:-4px;width:2px;background:#ffd483}
.track i{display:block;background:#63d5bb;height:100%;border-radius:.5em}
div.scroll{overflow:auto}table{background:white;border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid #dae4ed;padding:.55em .75em}th:first-child{text-align:left}
thead{background:#dfe7f0}tbody th{position:sticky;left:0;background:white}
input{width:min(100%,30rem);display:block;margin:1em 0;accent-color:#147263}
output{font-size:1.1em;font-weight:650;color:#135d51;display:block}
aside{background:white;border-radius:1em;padding:1.3rem;margin:1em 0}
</style><body><main>
<small>F614 &nbsp; / &nbsp; ASSOCIATIVE MEMORY &nbsp; / &nbsp; LONGMEMEVAL S</small>
<h1>One layer of memory</h1>
<p>We averaged each pair of E5 windows, scored every pair summary and opened the best eight pairs.
A question succeeds when the final four records contain every required source.</p>
<p>Of 470 eligible questions, flat search succeeded on 392. How many of those same successes
survived? Each arrow goes from the deep tree to direct pairs. The gold tick marks 90%.</p><section>"""

MIDDLE = """</section>
<h2>Quality and search work</h2>
<p>Kept, new and lost are measured against flat search. The work column includes scoring both summaries
and leaves on all 500 queries. It excludes index construction. The old bottom groups contain many single
windows, so scoring them all approaches the cost of a full scan.</p>
<div class="scroll" tabindex="0"><table><thead><tr><th>Method</th><th>Kept</th><th>New</th><th>Lost</th>
<th>Complete / 470</th><th>Work vs flat</th></tr></thead><tbody>"""

DETAIL = """</tbody></table></div><h2>How early does the evidence appear?</h2>
<p>Slide to change how many top summaries we inspect. This shows how often windows from all
needed sources are available before ranking among the 392 flat successes. Opening a weak window
from a session does not guarantee the session will make the final four. We tested final ranking
only at eight.</p><aside><label for="k">Summary pairs to inspect &nbsp; <b id="limit"></b></label>
<input id="k" type="range" min="1" max="32" value="8" step="1">
<label><input id="multi" type="checkbox" style="width:auto;display:inline"> Only questions needing several sources</label>
<output id="readout" for="k multi"></output></aside>"""

SLIDER = """<script>
const k=document.getElementById("k"), multi=document.getElementById("multi")
function draw(){
 document.getElementById("limit").textContent=k.value
 document.getElementById("readout").textContent=["Time","Group"].map(key=>{
   const rows=coverage[key].filter(r=>!multi.checked||r[1]>1)
   const hit=rows.filter(r=>r[0]<=Number(k.value)).length
   return (key==="Group"?"Similarity":"Time")+" "+hit+"/"+rows.length+" ("+(100*hit/rows.length).toFixed(1)+"%)"
 }).join("  ·  ")
}
k.oninput=multi.onchange=draw
draw()
</script>
<h2>Complete retrieval by task</h2>
<p>All methods see the same stream. MQAR uses a scripted reader to copy a value.
The public tasks measure evidence only. Compare the isolated NoLiMa rows for length.
The original host wording changes and can attract a query.</p>
<div class="scroll" tabindex="0"><table><thead><tr><th>Task · size</th><th>Eligible</th><th>Flat</th>
<th>Deep time</th><th>Time pairs</th><th>Deep similarity</th><th>Similarity pairs</th></tr></thead><tbody>"""


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
