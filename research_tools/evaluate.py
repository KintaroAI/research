"""Compare research retrieval on fixed questions, without running any models."""

import json
from pathlib import Path

from research_tools.catalog import Catalog


def grade(catalog, expected, hits):
    if expected is None:
        return "empty" if not hits else "false lead"
    if any(h["kind"] == "report" and h["key"] == expected for h in hits):
        return "report"
    if any(h["kind"] == "tool" and expected in catalog.tools[h["key"]]["reports"] for h in hits):
        return "method"
    return "miss"


def main():
    c = Catalog()
    sets = json.loads(Path(__file__).with_name("search_cases.json").read_text())
    print("Top three results. A method counts only when it directly cites the target report.")
    print("Controls pass when no results are returned.")
    for group, cases in sets.items():
        print(f"\n{group}")
        for strict in (True, False):
            counts = []
            for expected, query in cases:
                if expected is not None:
                    c.require_report(expected)
                top = c.find(query, strict=strict)[:3]
                result = grade(c, expected, top)
                counts.append(result)
                if not strict and result in {"miss", "false lead"}:
                    print(f"  {result}  {expected or 'control'}  {query}")
            passed = sum(r in {"report", "method", "empty"} for r in counts)
            mode = "strict" if strict else "default"
            detail = "" if cases[0][0] is None else (
                f"  ({counts.count('report')} direct, {counts.count('method')} via method)")
            print(f"  {mode:<8} {passed}/{len(cases)}{detail}")


if __name__ == "__main__":
    main()
