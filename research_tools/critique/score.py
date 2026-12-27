"""Recover method identities, pairwise votes and the predeclared decision screen."""

from collections import Counter

from research_tools.critique.packets import ARMS, LETTERS, ROLES, keys, load, mapping

PAIRS = (("assisted", "solo"), ("assisted", "original"), ("solo", "original"))


def decode(key, panel, answer):
    ranks = answer["ranks"]
    flagged = answer["violations"]
    if (len(ranks) != 3 or any(type(r) is not int for r in ranks)
            or sorted(set(ranks)) != list(range(1, len(set(ranks)) + 1))
            or not isinstance(flagged, list) or set(flagged) - set(LETTERS)
            or not answer["reason"].strip()):
        raise ValueError((key, panel, answer))
    labels = mapping(key, panel)
    return dict(zip(labels.values(), ranks, strict=True)), {labels[x] for x in flagged}


def compare(ratings, a, b):
    w = sum(r[a] < r[b] for r in ratings)
    l = sum(r[a] > r[b] for r in ratings)
    return ("W" if w >= 2 else "L" if l >= 2 else "T"), (w, 3 - w - l, l)


def collect():
    rows = {}
    for batch in (1, 2):
        for role in ROLES:
            texts = load(f"{role}{batch}")
            if set(texts) != set(keys(batch)) or any(not 50 <= len(t.split()) <= 75 for t in texts.values()):
                raise ValueError((role, batch))
        for panel in (1, 2, 3):
            answers = load(f"judge{panel}{batch}")
            if set(answers) != set(keys(batch)):
                raise ValueError((panel, batch))
            for key, answer in answers.items():
                rows.setdefault(key, []).append(decode(key, panel, answer))
    return rows


def scores(rows):
    totals = {pair: Counter() for pair in PAIRS}
    breaches = Counter()
    lines = ["# Pairwise decisions", "",
             "Each cell gives the majority verdict followed by votes for the first option, ties and",
             "votes for the second. Two strict preferences are needed to win a case. The last",
             "column counts flags in original, solo and assisted order.", "",
             "| Case | Assisted vs solo | Assisted vs original | Solo vs original | Flags |",
             "|---|---|---|---|---|"]
    for key, case in load("cases").items():
        cells = [f"{key} [{case['id']}](../../{case['report']})"]
        ratings, flags = zip(*rows[key])
        for pair in PAIRS:
            result, votes = compare(ratings, *pair)
            totals[pair][result] += 1
            cells.append(result + " " + "/".join(map(str, votes)))
        counts = Counter(arm for flagged in flags for arm in flagged)
        breaches.update(arm for arm in ARMS if counts[arm] >= 2)
        cells.append("/".join(str(counts[a]) for a in ARMS))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Case totals", ""]
    for pair, counts in totals.items():
        lines.append(f"- {pair[0]} vs {pair[1]} · {counts['W']} wins, {counts['T']} ties, {counts['L']} losses")
    lines += ["", "## Review criteria", ""]
    gates = {
        "Six assisted wins against solo": totals[PAIRS[0]]["W"] >= 6,
        "At most one assisted loss against solo": totals[PAIRS[0]]["L"] <= 1,
        "Five assisted wins against original": totals[PAIRS[1]]["W"] >= 5,
        "No majority flags for assisted": not breaches["assisted"],
    }
    lines.extend(f"- {'Pass' if passed else 'Fail'} · {gate}" for gate, passed in gates.items())
    lines += ["", "The [separate evidence check](README.md) also requires a change to an interpretation."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(scores(collect()), end="")
