"""F656 mixed-cast fixture. No models, archive reads, fitting or scoring.

Supply events() to the encoder. Construct queries() only after the prediction
banks have been frozen. The actor substitution addresses are offline controls.
"""
from collections import Counter
from itertools import product


OLD = "Alice Bob Tom Jane Jack Kate Sam Ben Amy Max Tim John Rose Emma Grace Mark".split()
NEW = "Sarah David Lisa Jeff Joe James June Eric Susan Adam Mary Paul Andy Chris Dan Alex".split()
COLORS = ("red","white")
FAMILIES = (("gave","received"),("handed","took"))
PREP = ("to","from")
N = 4096
CHANGE_OLD = 8 << 6
CHANGE_NEW = 8 << 2
DISJOINT = CHANGE_OLD | CHANGE_NEW


def _require(ok,where):
    if not ok:
        raise ValueError(where)


def events():
    """All 16 x 16 pairs, both colors, both vocabularies, orders and directions."""
    result = []
    for verbs,color,a,b in product(FAMILIES,COLORS,OLD,NEW):
        for x,y in ((a,b),(b,a)):
            for verb,prep in zip(verbs,PREP,strict=True):
                result.append(f"{x} {verb} the {color} box {prep} {y}.")
    return result


def grammar(event):
    """Independently parse the ordered owners. Mixed casts fail drift_cases.grammar."""
    x,verb,the,color,box,prep,y = event.removesuffix(".").split()
    _require(event.endswith(".") and the=="the" and box=="box" and color in COLORS and
             ((x in OLD and y in NEW) or (x in NEW and y in OLD)) and
             (verb,prep) in (("gave","to"),("handed","to"),("received","from"),("took","from")),
             event)
    return (x,y) if prep=="to" else (y,x)


def queries():
    """F627 row schema. A panel has all eight requests for one family, color and pair."""
    rows = []
    for a,event in enumerate(events()):
        order,verb = (a>>1)&1,a&1
        cast = OLD[(a>>6)&15],NEW[(a>>2)&15]
        for role,when in enumerate(("before","after")):
            suffix = f"Who had the box {when} the transfer? Reply with just the person's name."
            rows.append(dict(panel=a//4,order=order,verb=verb,role=role,assignment=0,display=0,
                             event=event,suffix=suffix,gold=cast[order^verb^role],
                             address=dict(Text=a,Empty=None,ReverseText=a^2,Soft=a,Reverse=a^2,
                                          Fixed=a&~2,Unrelated=a^DISJOINT,Constant=0,Nearest=a)))
    return rows


def validate(rows):
    """Check source words, gold labels, controls and independently reconstructed addresses."""
    archive = events()
    index = {s:i for i,s in enumerate(archive)}
    _require(len(set(OLD+NEW))==32 and len(archive)==len(index)==N and len(rows)==2*N,"coverage")
    counts = Counter()
    for j,r in enumerate(rows):
        a,role = divmod(j,2)
        addresses = r["address"]
        text = r["event"]
        x,v,_,color,_,_,y = text[:-1].split()
        family = int(v in ("handed","took"))
        direction = int(v in ("received","took"))
        order = int(x in NEW)
        person,partner = ((x,y),(y,x))[order]
        _require(archive[a]==text and (family,color,person,partner)==
                 (a//2048,COLORS[(a//1024)%2],OLD[a//64%16],NEW[a//4%16]),(j,"archive ID"))
        _require((r["panel"],r["role"],r["order"],r["verb"],r["assignment"],r["display"])==
                 (a//4,role,order,direction,0,0) and r["gold"]==grammar(text)[role],(j,"answer"))
        expected = "Who had the box {} the transfer? Reply with just the person's name."
        _require(r["suffix"]==expected.format(("before","after")[role]),(j,"question"))
        _require(addresses==dict(Text=a,Empty=None,ReverseText=a^2,Soft=a,Reverse=a^2,
                                 Fixed=a&~2,Unrelated=a^DISJOINT,Constant=0,Nearest=a),(j,"addresses"))
        _require(grammar(archive[a^2])==grammar(archive[a^1])==grammar(text)[::-1] and
                 grammar(archive[a^2048])==grammar(archive[a^1024])==grammar(text),(j,"reversal"))
        _require(set(grammar(archive[a^DISJOINT])).isdisjoint(grammar(text)),(j,"replacement"))
        for mask,kept in ((CHANGE_OLD,partner),(CHANGE_NEW,person)):
            donor = archive[a^mask]
            _require(donor.split()[1:6]==text.split()[1:6] and
                     set(grammar(donor))&set(grammar(text))=={kept} and
                     (grammar(donor)[role]==r["gold"])==(r["gold"]==kept),(j,"one-actor change"))
        counts[family,color,r["gold"],role] += 1
    _require(len(counts)==2*2*32*2 and set(counts.values())=={32},"name balance")
    return len(rows)


def fixtures():
    """Structural sanity checks only. A one-position shortcut cannot solve a panel."""
    rows = queries()
    validate(rows)
    result = {}
    for key in ("Text","ReverseText","Fixed","Unrelated"):
        correct = [rows[2*r["address"][key]+r["role"]]["gold"]==r["gold"] for r in rows]
        result[key] = [sum(correct),sum(all(correct[i:i+8]) for i in range(0,len(correct),8))]
    _require(result==dict(Text=[8192,1024],ReverseText=[0,0],Fixed=[4096,0],Unrelated=[0,0]),
             "scoring controls")
    return result
