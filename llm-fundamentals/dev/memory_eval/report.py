"""Persist small auditable results. Never write the original corpus to the report."""
import json
from pathlib import Path


def ratio(row, key):
    item = row["scores"].get(key)
    if not item:
        return "—"
    return f"{item['total']}/{item['n']}"


def markdown(report, *, brief=False):
    k = report["k"]
    lines = [
        "# Associative memory · open diagnostics", "",
        f"Suite v{report['version']} · {report['cases']} histories · k = {k}"
        f" · reader {report['reader'] or 'system only'}", "",
        "These are local probes or retrieval adaptations. They have no official leaderboard scores.",
        "An em dash means no eligible measurement. An empty ranking and an explicit abstention are separate.",
        "Oracle exposes the labeled sources, up to k. Treat it as a reader check.", "",
        f"| Input | Records | System | Queries | First | Any@{k} | All@{k} | Need >{k} | EM | EM + all | Refuse answerable | Abstain on missing | p95 ms | Max file KiB |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["results"]:
        first = " | ".join(ratio(r, key) for key in ("first","any","all"))
        answers = " | ".join(ratio(r, key) for key in ("em","em_all","refused","abstained"))
        lines.append(f"| {r['dataset']} | {r['scale']} | {r['system']} | {r['queries']} | {first} | "
                     f"{r['too_many_sources']} | {answers} | "
                     f"{r['p95_ms']:.2f} | {r['max_file_bytes']/1024:.1f} |")
    if brief:
        return "\n".join(lines)
    lines += ["", "Records gives the archive length, including any suffix after the final query. "
              "Mixed lengths are pooled only within a dataset. Max file KiB is the largest end-of-stream "
              "file footprint in the temporary work directory. It excludes RAM and model weights.",
              "", "See report.json for subgroups, unsupported budgets, recall, reciprocal rank, costs and denominators.",
              "See queries.jsonl for the visible cutoff, supporting records, returned positions and per-query scores.",
              "", "Input fingerprint `" + report["digest"] + "`", ""]
    return "\n".join(lines)


def save(folder: Path, report, histories, queries):
    # Create the summary last. Interrupted or partial runs lack a report.json.
    for name, rows in (("histories", histories), ("queries", queries)):
        with (folder / (name + ".jsonl")).open("x") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
    (folder / "report.md").write_text(markdown(report), encoding="utf-8")
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (folder / "report.json").write_text(payload, encoding="utf-8")
