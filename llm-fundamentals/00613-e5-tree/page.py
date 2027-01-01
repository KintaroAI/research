"""Render the F611–613 comparison offline. Usage: python page.py REF FLAT TREE."""
from html import escape
import json
from pathlib import Path
import sys


METHODS = ("Notebook", "E5 scan", "Similarity tree", "Time tree")
SCAN, GROUP, TIME = ("../dev/e5_memory/" + f for f in ("flat.py", "group.py", "time_tree.py"))
SYSTEMS = ("notebook", SCAN, GROUP, TIME)
TASKS = {
    "longmemeval": "LongMemEval S · sessions",
    "musique": "MuSiQue · linked paragraphs",
    "locomoplus": "LoCoMo-Plus · two cue turns",
    "nolima-fixed": "NoLiMa · isolated target",
    "nolima": "NoLiMa · target on a host line",
    "mqar": "MQAR · arbitrary bindings",
    "bridges": "Direct and indirect cues",
    "revisions": "Revised facts",
    "chains": "Competing chains",
    "constraints": "Implicit preferences",
}


def read(path):
    return json.loads(path.read_text())


def panel(paths, name):
    """Align by identifiers. Reject any mismatch before displaying comparisons."""
    reports = {p: read(p/name/"report.json") for p in set(paths)}
    ref = reports[paths[0]]
    if ref["k"] != 4 or any(r["k"] != 4 or r["digest"] != ref["digest"] or
                            r["reader"] != ref["reader"] for r in reports.values()):
        raise ValueError(f"{name} needs identical inputs, k=4 and the same reader")
    methods = [{(r["dataset"], r["scale"]): r for r in reports[p]["results"] if r["system"] == s}
               for p, s in zip(paths, SYSTEMS)]
    if not methods[0] or any(m.keys() != methods[0].keys() for m in methods):
        raise ValueError(f"{name} has missing or inconsistent rows")
    return {key: [m[key] for m in methods] for key in methods[0]}


def fraction(a, n):
    return f"{a:,}/{n:,} · {100*a/n:.1f}%" if n else "—"


def headline(paths, rows):
    # Compare actual intersections. A new win cannot offset a missed old win.
    won = {s: set() for s in SYSTEMS[1:]}
    for path in set(paths[1:]):
        with (path/"public"/"queries.jsonl").open() as log:
            for row in map(json.loads, log):
                if row["dataset"] == "longmemeval" and row["scores"].get("all"):
                    won[row["system"]].add((row["case"], row["index"]))
    if [len(x) for x in won.values()] != [r["scores"]["all"]["total"] for r in rows[1:]]:
        raise ValueError("LongMemEval log and report disagree")
    base = rows[1]["reads"]["total"]
    cards = []
    for title, s, row in zip(METHODS[2:], SYSTEMS[2:], rows[2:]):
        kept = len(won[s] & won[SCAN])
        cost = row["reads"]["total"]
        cards.append(f'<article><h3>{title}</h3><strong>{fraction(kept, len(won[SCAN]))}</strong>'
                     f' kept · {len(won[SCAN])-kept} lost · {len(won[s])-kept} new'
                     f'<div>{fraction(cost, base)} of scan comparisons</div></article>')
    return '<div class="cards">' + "".join(cards) + '</div>'


def table(rows, copy):
    first = rows[0]
    n = first["scores"]["all"]["n"]
    size = first["scale"]
    title = TASKS[first["dataset"]] + (f" · {size:,} records" if size != "mixed" else "")
    labels = ["Method", "All", "Any", "Mean work", "Median ms", "Bytes", "Write ms"]
    if copy:
        labels[1:1] = ["Exact answer"]
    note = f'{first["queries"]:,} queries · {n:,} eligible'
    if first["too_many_sources"]:
        note += f' · {first["too_many_sources"]} need more than four records and count as misses'
    out = [f'<h3>{title}</h3><div class="small">{note}</div><div class="scroll" tabindex="0" '
           f'role="region" aria-label="{title}"><table><thead><tr>',
           *[f'<th scope="col">{label}</th>' for label in labels], '</tr></thead><tbody>']
    for i, (method, row) in enumerate(zip(METHODS, rows)):
        scores = row["scores"]
        if row["queries"] != first["queries"] or any(scores[k]["n"] != n for k in ("all", "any")):
            raise ValueError("Different eligible sets")
        out.append(f'<tr><th scope="row">{method}</th>')
        if copy:
            out.append(f'<td>{fraction(scores["em"]["total"], scores["em"]["n"])}</td>')
        for k in ("all", "any"):
            count = scores[k]["total"]
            width = 100 * count / n if n else 0
            out.append(f'<td class="{k}" style="--w:{width:.3f}%">{fraction(count, n)}</td>')
        unit = "vectors" if i else "postings"
        out.append(f'<td>{row["reads"]["mean"]:,.1f} {unit}</td><td>{row["p50_ms"]:.3f}</td>'
                   f'<td>{row["returned_bytes"]["mean"]:,.0f}</td>'
                   f'<td>{row["write_ms"]/row["cases"]:,.2f}</td></tr>')
    return "".join(out) + "</tbody></table></div>"


def damage(flat, tree, fixed):
    counts = [read(p)["counts"] for p in (flat/"swaps.json", tree/"group_swaps.json",
                                          tree/"time_swaps.json")]
    out = ['<div class="scroll" role="region" aria-label="Rotated cues" tabindex="0"><table>'
           '<thead><tr><th>Method</th><th>Records</th><th>Correct cue</th><th>Rotated cue</th>'
           '<th>Net hits</th></tr></thead><tbody>']
    for (_, size), rows in fixed.items():
        for title, data, row in zip(METHODS[1:], counts, rows[1:]):
            r = data[str(size)]
            score = row["scores"]["all"]
            if (r["n"], r["intact"]) != (score["n"], score["total"]):
                raise ValueError("Cue replay and original score disagree")
            out.append(f'<tr><th scope="row">{title}</th><td>{size}</td>'
                       f'<td>{fraction(r["intact"], r["n"])}</td>'
                       f'<td>{fraction(r["damaged"], r["n"])}</td>'
                       f'<td>{r["intact"]-r["damaged"]:+d}</td></tr>')
    return "".join(out) + "</tbody></table></div>"


HEADER = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Four records to remember · F611–613</title>
<style>
body{color:#182e34;background:#f6f7f3;font:16px/1.5 system-ui,sans-serif;margin:0}
main{max-width:1100px;margin:auto;padding:2em 4vw 4em}
h1{font-size:clamp(2rem,5vw,3.4rem);letter-spacing:-.045em;line-height:1.1;margin:.3em 0}
h2{font-size:1.45rem;margin:1.4em 0 .3em}h3{margin:1.2em 0 .18em;font-size:1.1rem}
p{max-width:85ch;margin:.5em 0 .8em}a,summary{color:#056660;font-weight:650}
nav{display:flex;flex-wrap:wrap;gap:.3em 1.2em;margin-top:1.2em}
.small{font-size:.9rem;color:#4c6268}summary{cursor:pointer;padding:.8em 0}
details{margin:.9em 0;border-top:1px solid #c9d4d2}
.scroll{overflow-x:auto;margin:.5em 0 1.4em}.cards{display:grid;gap:1em;grid-template-columns:repeat(auto-fit,minmax(min(100%,24em),1fr))}
article{background:#163e41;color:white;padding:1em 1.2em;border-radius:.6em}
article h3{margin:0}article strong{color:#8ef0d7}article div{color:#e2eeeb}
table{width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:.91rem;
border-spacing:0;background:white;text-align:right}
th,td{padding:.52em .75em;border-bottom:1px solid #e2e9e5}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#e6ece9}
.all,.any{background:linear-gradient(to right,var(--c) var(--w),transparent var(--w))}
.all{--c:#b1e5d5;font-weight:650}.any{--c:#e2edf5}
@media print{.scroll{overflow:visible}table{font-size:8pt}article{background:white;color:black}
article strong,article div{color:black}table{break-inside:avoid}}
</style><main>
<div class="small">ASSOCIATIVE MEMORY &nbsp; / &nbsp; F611–613 &nbsp; / &nbsp; OPEN DEVELOPMENT TESTS</div>
<h1>Four records to remember</h1>
<p>Which search method brings back enough evidence? Each gets the same questions and up to four
records. <b>All</b> counts questions with every required record. <b>Any</b> counts questions with
at least one. Only the synthetic copy test checks answers.</p>
<nav><a href="#evidence">Public tasks</a><a href="#routes">Pruning losses</a><a href="#speed">Speed</a><a href="#indirect">Indirect cues</a>
<a href="#copy">Copy test</a><a href="#local">Local probes</a></nav>
<h2>How much of the E5 scan survives?</h2>
<p>LongMemEval S. Can the tree keep 90% of the scan’s complete results while using at most 50% of its
vector comparisons? New successes are separate. Work includes every query, even those without a target.</p>
"""

GUIDE = """
<h2 id="evidence">Public tasks</h2>
<p>The notebook matches words and word pairs. E5 scans all visible passage vectors.
The trees search groups formed by similarity or by time, keeping up to eight branches for further expansion
at each level. Both use the same E5 passage vectors as the scan.</p>
<p class="small">Mean work per query counts notebook index postings or E5 vector comparisons.
Compare these counts only within the same unit. Median query time excludes E5 encoding. Bytes are
mean returned text per query. Write time averages over histories and includes tree construction.
Short histories can cost more to search through a tree. Swipe wide tables to see costs.</p>
"""


def diagnostics(tree, flat, local):
    summary = read(tree/"summary.json")
    latency = read(flat/"latency.json")
    timing = read(tree/"timing.json")
    out = ['<h2 id="routes">Where did the evidence go?</h2>'
           '<p>Start with questions where the E5 scan found the whole set. A lost case either '
           'lost a required source during pruning, or delivered it to the ranker and left it '
           'out of the final four. These counts describe access to evidence.</p>'
           '<div class="scroll" role="region" aria-label="Lost evidence" tabindex="0">'
           '<table><thead><tr><th>Tree</th><th>Task</th><th>Kept from scan</th>'
           '<th>Lost during pruning</th><th>Lost at ranking</th><th>New wins</th></tr></thead><tbody>']
    for arm, title in zip(("Group", "Time"), METHODS[2:]):
        for row in summary[arm]["public"]:
            if row["dataset"] not in ("longmemeval", "musique", "locomoplus"):
                continue
            miss = row["lost_before_rank"]
            out.append(f'<tr><th scope="row">{title}</th><td>{TASKS[row["dataset"]].split(" · ")[0]}</td>'
                       f'<td>{fraction(row["retained"], row["baseline"])}</td>'
                       f'<td>{miss}</td><td>{row["lost"]-miss}</td><td>{row["gained"]}</td></tr>')
    out.append('</tbody></table></div><h2 id="speed">Does less search mean less waiting?</h2>'
               '<p>Two fixed bridge questions after the index is ready. Each size uses 200 timed '
               'calls per method with randomized order. Memory counts the active NumPy arrays '
               'only. Write time comes from the original benchmark. Repeating each cue improves the timing estimate but adds no new questions.</p>'
               f'<p>Each E5 method also needs the same encoder. A fresh question took a median '
               f'<b>{latency["p50_ms"]:.2f} ms</b> on the RTX 3090 in a separate test. '
               'The CPU timings below exclude that shared cost.</p>'
               '<div class="scroll" role="region" aria-label="CPU retrieval" tabindex="0">'
               '<table><thead><tr><th>Method</th><th>Records</th><th>Cues found</th><th>Comparisons</th>'
               '<th>Median ms</th><th>p95 ms</th><th>Write ms</th><th>Index MiB</th></tr></thead><tbody>')
    for n, costs in timing.items():
        for index, (arm, title) in enumerate(zip(("Flat", "Group", "Time"), METHODS[1:]), 1):
            item = costs[arm]
            pair = local["bridges", int(n)][index]
            hits = pair["scores"]["all"]["total"]
            out.append(f'<tr><th scope="row">{title}</th><td>{int(n):,}</td>'
                       f'<td>{hits}/2</td><td>{item["replies"][0]["reads"]:,}</td>'
                       f'<td>{item["p50_us"]/1e3:.3f}</td><td>{item["p95_us"]/1e3:.3f}</td>'
                       f'<td>{pair["write_ms"]:.2f}</td><td>{item["bytes"]/1048576:.2f}</td></tr>')
    return "".join(out) + "</tbody></table></div>"


def main(ref, flat, tree):
    paths = (ref, flat, tree, tree)
    public, fixed, local, copy = [panel(paths, name) for name in ("public", "fixed", "local", "copy")]
    data = read(tree/"summary.json")
    primary = next(r for r in data["Group"]["public"] if r["dataset"] == "longmemeval")
    verdict = {True:"met", False:"missed", None:"could not test"}[primary["met_target"]]
    out = [HEADER, headline(paths, public["longmemeval", "mixed"]),
           f'<p><b>The similarity tree {verdict} the combined target.</b> It lost {primary["lost"]} '
           f'previously complete cases. Pruning removed a required session in {primary["lost_before_rank"]} '
           'of them. Check the remaining candidates before trying to change their ranking.</p>', GUIDE]
    out.extend(table(public[name, "mixed"], False) for name in ("longmemeval", "musique", "locomoplus"))
    out.append(diagnostics(tree, flat, local))
    descriptions = []
    for row, name in zip(local["bridges", 4096][1:], METHODS[1:]):
        cues = [g for g, group in row["groups"].items() if group["scores"]["all"]["total"]]
        descriptions.append(name + " · " + (" and ".join(cues) if cues else "neither"))
    out.append('<p>Recovered cues at 4,096 records</p><ul>' +
               ''.join(f'<li>{escape(s)}</li>' for s in descriptions) + '</ul>')
    out.append('<h2 id="indirect">Do the words of the question matter?</h2>'
               '<p>The first 16 records stay fixed as the archive grows. Rotate the questions to other '
               'templates and count how often the original target still surfaces. A distinctive sentence '
               'or position could attract unrelated queries. Check the net hits at 16 first.</p>')
    out.append(damage(flat, tree, fixed))
    out.extend(table(rows, False) for rows in fixed.values())
    out.append('<details><summary>Original NoLiMa placement · confounded length comparison</summary>'
               '<p>Unrelated words on the host line produced every short notebook hit. The host '
               'changes with length. Use the isolated records above for the length comparison.</p>')
    out.extend(table(rows, False) for (key, _), rows in public.items() if key == "nolima")
    out.append('</details><h2 id="copy">Can a reader copy an arbitrary value?</h2>'
               '<p>The same scripted reader sees each return. Median query time here includes copying. '
               'This repeats the MQAR probes below with the reader enabled.</p>')
    out.extend(table(rows, True) for rows in copy.values())
    out.append('<h2 id="local">Local probes</h2><p>Each size uses fixed generated histories. Some questions arrive '
               'before the archive is full. These small counts diagnose specific errors.</p>')
    for name in dict.fromkeys(k for k, _ in local):
        out.append(f'<details><summary>{escape(TASKS[name])}</summary>')
        out.extend(table(rows, False) for (key, _), rows in local.items() if key == name)
        out.append("</details>")
    (tree/"index.html").write_text("\n".join(out) + "</main></html>\n", encoding="utf8")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
