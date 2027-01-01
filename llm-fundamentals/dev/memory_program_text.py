"""F606. A question denotes a time and a property. No archive access here."""
from pathlib import Path
import re
import json

TIMES = {"First":"initial","Middle":"middle","Last":"current"}
PROPERTIES = {"Name":"name","City":"city"}
OUTPUTS = (TIMES,PROPERTIES)
TARGETS = [t+"-"+p for t in TIMES.values() for p in PROPERTIES.values()]
ARMS = ("definitions","examples","literal","oracle")
PILOT = {
    "initial-name":["Who owned the {item} at the beginning?", "What's the name of the original owner of the {item}?"],
    "middle-name":["Who had the {item} between round one and round two?", "Name the person who got the {item} and then gave it away."],
    "current-name":["Who has the {item} now?", "Who got the {item} in the second round?"],
    "initial-city":["What city is the original owner of the {item} in?", "Where is the first owner of the {item} now?"],
    "middle-city":["Which city is the person who held the {item} between rounds visiting now?", "Where is the second of the three owners of the {item} now?"],
    "current-city":["Which city does the final owner of the {item} visit today?", "Where is the last person to receive the {item} now?"]
}
EXAMPLES = (
    ("Who started out with the parcel?", "First","Name"),
    ("Who received the parcel in the first handover?", "Middle","Name"),
    ("Who ended up with the parcel?", "Last","Name"),
    ("Where is the person who first had the parcel today?", "First","City"),
)
DESCRIPTIONS = {
    "First":"the person who had the item before either handover",
    "Middle":"the person who received it in handover one and gave it away in handover two",
    "Last":"the final owner who received it in handover two",
    "Name":"the person's identity",
    "City":"the person's present location",
}


def policy(question, axis, examples, reverse):
    choices = list(OUTPUTS[axis])
    if reverse:
        choices.reverse()
    text = ["An item changed hands twice. Three different people owned it.",
            "Which owner does this question concern?" if not axis else
            "What does this question ask us to report about that owner?"]
    text.extend(f"{k} means {DESCRIPTIONS[k]}." for k in choices)
    if examples:
        text += [q+" → "+labels[axis] for q,*labels in EXAMPLES]
    text += ["Question: "+question,"Reply with one word only. Choose "+" or ".join(choices)+"."]
    return "\n".join(text)


def literal(question):
    """Small lexical rule. No fitted words or access to the test prompts."""
    text=question.casefold()
    if re.search(r"\b(between|middle|intermediate|temporarily)\b|after (?:the )?first|before (?:the )?second|received.*first|got.*first|then gave",text):
        t="middle"
    elif re.search(r"\b(original|originally|first|earliest|beginning|start|initial|initially)\b|before (?:any|both)",text):
        t="initial"
    else:
        t="current"
    p="city" if re.search(r"\b(where|city|location|town|visiting)\b",text) else "name"
    return t+"-"+p


def validate(phrases,n):
    if sorted(phrases)!=sorted(TARGETS):
        raise ValueError("six combinations required")
    seen=set()
    for target in TARGETS:
        items=phrases[target]
        if len(items)!=n:
            raise ValueError("missing template")
        for q in items:
            if q.count("{item}")!=1 or q in seen or len(q)>512:
                raise ValueError("need a new question with one placeholder")
            seen.add(q)


def templates(pilot):
    tests=PILOT if pilot else json.loads(Path(__file__).with_name("memory_paraphrases.json").read_text())
    validate(tests,2 if pilot else 8)
    return tests
