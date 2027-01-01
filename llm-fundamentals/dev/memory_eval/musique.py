"""MuSiQue-Ans v1.0 dev, official paragraph order, with evaluator-only annotations."""
import json

from .schema import Case, Query, text


def convert(row):
    paragraphs = row["paragraphs"]
    if row["answerable"] is not True or type(paragraphs) is not list:
        raise ValueError("expected the answerable MuSiQue-Ans split")
    records, gold = [], []
    seen = set()
    for i, p in enumerate(paragraphs, 1):
        idx = p["idx"]
        if (type(idx) is not int or idx in seen or type(p["is_supporting"]) is not bool
                or not text(p["paragraph_text"]) or not isinstance(p["title"], str)):
            raise ValueError("invalid or unlabelled paragraph")
        seen.add(idx)
        records.append(p["title"] + "\n" + p["paragraph_text"])
        if p["is_supporting"]:
            gold.append(i)
    steps = row["question_decomposition"]
    if not isinstance(steps, list):
        raise ValueError("invalid question decomposition")
    hops = len(steps)
    sources = [part["paragraph_support_idx"] for part in steps]
    if (hops not in (2, 3, 4) or hops != len(gold)
            or any(type(i) is not int for i in sources)
            or set(sources) != {paragraphs[i-1]["idx"] for i in gold}):
        raise ValueError("missing supporting paragraph")
    if not isinstance(row["answer_aliases"], list):
        raise ValueError("invalid aliases")
    answers = (row["answer"], *row["answer_aliases"])
    q = Query(row["question"], len(records), tuple(gold), answers, f"{hops}-hop")
    return Case(row["id"], tuple(records), (q,))


def load(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield convert(json.loads(line))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{path}:{number}: {e}") from e
