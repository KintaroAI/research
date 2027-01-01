"""F607. Use the answer to an invented question as a request, never as a record."""
from memory_policy import choose
from memory_program_text import TARGETS

OWNERS = (
    (("Alice","Toronto"),("Ben","Houston"),("Jane","Singapore")),
    (("Ben","Singapore"),("Jane","Toronto"),("Alice","Houston")),
)
WORDS = tuple(sorted(x for row in OWNERS[0] for x in row))
STAGES = (
    "Original owner, before either handover",
    "Middle owner, received it in the first handover and passed it on in the second",
    "Final owner, after both handovers",
)
CONDITIONS = ((0,False),(0,True),(1,False),(1,True))
ARMS = ("examples","literal","oracle","concrete","fixed","ordered","damaged")


def codebook(pairs):
    if len(pairs)!=3 or any(len(pair)!=2 for pair in pairs):
        raise ValueError("each of three owners needs a location")
    labels = [x for pair in pairs for x in pair]
    if sorted(labels)!=list(WORDS):
        raise ValueError("use each of the six words once")
    return dict(zip(labels,TARGETS,strict=True))


def question(text,item,setup,reverse):
    """The only information supplied from outside is the visible item and the question."""
    lines=[f"The {item} changed hands twice. Here is the complete list of its owners and where they are now."]
    facts=[f"{role}: {name}. {name} is now in {city}."
           for role,(name,city) in zip(STAGES,OWNERS[setup],strict=True)]
    lines.extend(reversed(facts) if reverse else facts)
    lines.extend(("Question: "+text, "Answer with the person's name or the city, just one word."))
    return "\n".join(lines)


def rotate(value):
    return None if value is None else TARGETS[(TARGETS.index(value)+2)%6]


def interpret(log):
    decisions=[]
    for (setup,_),out in zip(CONDITIONS,log,strict=True):
        word=choose(WORDS,out["scores"])
        decisions.append(codebook(OWNERS[setup]).get(word))
    return dict(concrete=decisions,fixed=decisions[:2],ordered=decisions[::2],
                damaged=[rotate(v) for v in decisions])


def unanimous(choices):
    if not choices:
        raise ValueError("missing readings")
    return choices[0] if len(set(choices))==1 else None
