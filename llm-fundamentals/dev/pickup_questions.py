"""F610. Read only the chosen version and ask for the fact through two distinct paths."""
from __future__ import annotations

from reading_cases import Requests, prompt, mentions, majority
from reading_panel import NAMES


def selected(row):
    result = {"global":row["global"]["picks"]["open4"], "hint":row["hint"]["picks"]["open4"]}
    if row["stage"] == "final":
        for arm in ("global", "hint", "wide"):
            result[arm + "_all"] = row[arm]["picks"]["source"]
        result.update(wide=row["wide"]["picks"]["open4"], recent=row["recent"], wrong=row["wrong"])
    return result


def city_prompt(text, records):
    lines = "\n".join(f"{r['name']} is visiting {r['city']}." for r in records)
    return (f"Earlier passage:\n{text}\n\nCurrent visits:\n{lines}\n\n"
            "Which of these cities is the person mentioned in the earlier passage visiting now? "
            "Reply with just the city name.")


def prepare(rows, qs, docs, index, notes, timeline, pilot):
    req = Requests()
    reads, direct = [], []
    for row, q in zip(rows, qs, strict=True):
        assert row["i"] == q["i"] and row["cue"] == q["cue"]
        now = timeline.time(row["at"])
        pair = q["pair"]
        for arm, chosen in dict(oracle=q["stamp"], **selected(row)).items():
            name = dict(i=q["i"], stage=row["stage"], at=now, arm=arm, passage=chosen,
                        source=timeline.time(chosen) if chosen else None, versions=[])
            reads.append(name)
            for v in range(2):
                if chosen:
                    j = chosen - 1
                    field = "alt" if chosen == q["stamp"] and q["base"] != v else "body"
                    text = docs[j][field]
                    memo = notes[index[j][field]]["text"]
                else:
                    text = memo = ""
                probes = [req.add(prompt([text] if text else [], q["cue"], pair[::step])) for step in (1,-1)]
                name["versions"].append(dict(probes=probes, present=[bool(mentions(text,w)) for w in pair],
                                             copy=majority([text],pair)))
                if row["stage"] != "final" or arm not in ("oracle", "hint"):
                    continue
                cast = "Names in the passage: " + (", ".join(w for w in NAMES if mentions(text,w)) or "none") + "."
                views = dict(source=text, note=memo, augmented=memo+"\n"+cast, cast=cast)
                if pilot and arm == "oracle":
                    views["fixture"] = f"The person was {pair[v]}."
                for view, shown in views.items():
                    probes = []
                    for flip in (False, True):
                        visits = [timeline.lookup(w, now, pair, flip) for w in pair]
                        for step in (1,-1):
                            probes.append(req.add(city_prompt(shown, visits[::step])))
                    assert len(set(probes)) == 4
                    direct.append(dict(i=q["i"], arm=arm, view=view, version=v, at=now,
                                       source=name["source"], passage=chosen, probes=probes,
                                       present=[bool(mentions(shown,w)) for w in pair],
                                       copy=majority([shown],pair)))
            if chosen != q["stamp"]:
                assert name["versions"][0]["probes"] == name["versions"][1]["probes"]
    return req.prompts, reads, direct


def supported(source, observation, expected_source, expected_observation):
    """Value equality does not make a different event a valid citation."""
    return source == expected_source and observation == expected_observation


def follow(read, q, logs, timeline, stale=False):
    """Never look up a visit for a guess lacking physical evidence and order agreement."""
    pair = q["pair"]
    source = timeline.time(q["stamp"])
    assert read["at"] >= source
    flips = (False,True) if read["stage"] == "final" else (False,)
    at = timeline.time(timeline.total//4) if stale else read["at"]
    rows = []
    attempts = individual = guesses = copies = 0
    for v, case in enumerate(read["versions"]):
        proposals = [dict(zip("AB", pair[::step])).get(logs[i]["answer"])
                     for i,step in zip(case["probes"], (1,-1), strict=True)]
        individual += proposals.count(pair[v])
        who = proposals[0] if proposals[0] and proposals[0] == proposals[1] else None
        if who and not case["present"][pair.index(who)]:
            who = None
        attempts += int(who is not None)
        for flip in flips:
            actual = timeline.lookup(who,at,pair,flip) if who else None
            gold = timeline.lookup(pair[v],read["at"],pair,flip)
            guesses += int(actual is not None and actual["city"] == gold["city"])
            literal = (timeline.lookup(pair[case["copy"]],at,pair,flip)
                       if case["copy"] is not None else None)
            copies += supported(read["source"],literal,source,gold)
            rows.append(dict(version=v,flip=flip,proposals=proposals,visit=actual,
                             correct=supported(read["source"],actual,source,gold)))
    return dict(read, arm="stale" if stale else read["arm"], rows=rows,
                hit=source == read["source"], individual=individual, accepted=attempts,
                cities=guesses, answer=guesses == len(rows), copy=copies == len(rows),
                strict=all(x["correct"] for x in rows))


def join(read, q, logs, timeline):
    pair = q["pair"]
    wanted = pair[read["version"]]
    hit = read["source"] == timeline.time(q["stamp"])
    visible = read["present"][read["version"]]
    results = []
    for i, probe in enumerate(read["probes"]):
        flip = i >= 2
        visits = [timeline.lookup(w,read["at"],pair,flip) for w in pair]
        answer = logs[probe]["answer"]
        visit = next((v for v in visits if v["city"] == answer),None)
        ok = visit is not None and visit["name"] == wanted
        results.append(dict(answer=answer,visit=visit,correct=ok))
    count = sum(r["correct"] for r in results)
    return dict(read, rows=results, hit=hit, visible=visible, individual=count, answer=count==4,
                strict=hit and visible and count==4, literal=hit and read["copy"]==read["version"])
