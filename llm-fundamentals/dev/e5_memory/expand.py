"""F645. One more source read from the same F626 selection.

Only the visible question, prepared records and full E5 order enter select().
Each branch receives the same pool and victim, and one chosen body.
"""
from time import perf_counter_ns

from .audit import require
from .links import choose, words

READS = ("Follow", "Parallel")
ARMS = ("Link", "Follow", "FollowShift", "FollowRank",
        "Parallel", "ParallelShift", "ParallelRank")


def allocation(titles, order, first):
    link = first["ranking"]["Link"]
    anchor, runner = order[:2]
    entrants = set(link).difference(order[:4])
    entrant = next((i for i in order if i in entrants), None)
    reserved = {anchor, runner, *first["linked"]}
    protected = [j for j in link if j in reserved]
    victim = next((j for j in reversed(link) if j not in reserved), None)
    # Even when a duplicate is the title representative, exclude a title
    # already in the return. Unmentioned paragraphs displaced by Link can return.
    excluded = {titles[i-1] for i in (*link, runner)}
    mentioned = set(first["asked"]) | set(first["linked"])
    pool = [i for i in first["eligible"] if i not in mentioned and titles[i-1] not in excluded]
    require((runner in link or victim is None) and entrants <= reserved and
            len({titles[i-1] for i in pool}) == len(pool), "source protection")
    return dict(entrant=entrant, protected=protected, victim=victim, pool=pool)


def scan(titles, body, source, eligible, link, pool, victim):
    # Match before filtering so both policies inspect every representative,
    # including saturated cases and the chosen source's own title.
    text = " " + words(body) + " "
    named = [i for i in eligible if " " + titles[i-1] + " " in text]
    flagged = set(named)
    matches = [i for i in pool if i in flagged]
    pick = shift = rank = None
    if matches and victim is not None and len(pool) >= 2:
        pick = matches[0]
        shift = pool[(pool.index(pick) + len(pool)//2) % len(pool)]
        rank = pool[0]
        require(shift != pick and not set(pool).intersection(link), "unmatched control")
    trace = dict(source=source, named=named, matches=matches, pick=pick, shift=shift, rank=rank)
    outputs = {suffix: [new if new is not None and i == victim else i for i in link]
               for suffix, new in (("", pick), ("Shift", shift), ("Rank", rank))}
    return trace, outputs


def select(prepared, question, order, reverse=False):
    require(len(order) >= 4 and sorted(order) == list(range(1, len(prepared)+1)), "E5 order")
    start = perf_counter_ns()
    first = choose(prepared, question, order)
    stamp = perf_counter_ns()
    titles = [title for title, _ in prepared]
    link = first["ranking"]["Link"]
    common = allocation(titles, order, first)
    runner = order[1]
    sources = {"Follow": common["entrant"] or runner, "Parallel": runner}
    ranking = {"Link": link}
    row = dict(order=order, eligible=first["eligible"], linked=first["linked"], asked=first["asked"],
               ranking=ranking, **common)
    times = dict(first=stamp-start, pool=perf_counter_ns()-stamp)
    # Alternate timing order across histories. Neither branch sees the other's read.
    for arm in reversed(READS) if reverse else READS:
        start = perf_counter_ns()
        address = sources[arm]
        row[arm], outputs = scan(titles, prepared[address-1][1], address, row["eligible"],
                                 link, common["pool"], common["victim"])
        ranking.update({arm+suffix: hits for suffix, hits in outputs.items()})
        times[arm] = perf_counter_ns()-start
    if common["entrant"] is None:
        require(row["Follow"] == row["Parallel"], "fallback divergence")
    require(ranking.keys() == set(ARMS) and all(len(set(r)) == len(r) == 4 and
            r[0] == order[0] for r in ranking.values()), "expanded addresses")
    row["ranking"] = {k:ranking[k] for k in ARMS}
    return row, times
