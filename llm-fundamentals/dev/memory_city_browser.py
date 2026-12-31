"""Build a standalone F595 viewer from the archived Qwen answers."""
import json
from pathlib import Path
import sys

from memory_reuse_audit import ARMS, audit


def collect(folder):
    old, rows, results = (json.loads((folder / f"{name}.json").read_text())
                          for name in ("old", "rows", "results"))
    audit(old, rows, results)
    predictions = []
    for case in old:
        for slot, pred in enumerate(case["sweep"]):
            i = slot ^ case["order_a"]
            assert pred["owner"] == case["names"][i ^ case["b"]]
            assert pred["other"] == case["names"][1 ^ i ^ case["b"]]
            assert min(pred["p"], pred["alt"]) >= 0 and pred["p"] + pred["alt"] <= 1.000001
            predictions.append(pred)
    sweep = results["sweep"]
    assert len(predictions) == sweep["n"] == len(old) * 2
    assert sum(p["top"] == p["owner"] for p in predictions) == sweep["unrestricted"]
    assert sum(p["p"] > p["alt"] for p in predictions) == round(sweep["n"] * sweep["accuracy"])

    scenes = []
    for i in range(0, len(rows), 64):
        # C depends on two independent switches, sentence order and city assignment.
        texts = [rows[i + offset]["text"] for offset in (0, 1, 16, 17)]
        scenes.append(dict(cities=rows[i]["cities"], texts=texts))
    trials = {arm: [[*x["arms"][arm]["logits"], x["arms"][arm]["top"]] for x in rows]
              for arm in ARMS}
    return dict(old=old, scenes=scenes, trials=trials, totals=results["arms"],
                gold=[x["gold"] for x in rows], style=results["style"], hint=results["hint"])


def build(data, page):
    evidence = collect(data / "exp_00595/001_reuse")
    template = Path(__file__).with_suffix(".html").read_text()
    raw = json.dumps(evidence, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    page.mkdir(exist_ok=True, parents=True)
    (page / "cities.html").write_text(template.replace("/*EVIDENCE*/", raw))
    print("Saved", len(evidence["scenes"]), "F595 scenes to", page / "cities.html")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
