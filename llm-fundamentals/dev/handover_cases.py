"""F603 open benchmark. Ground truth comes from the generating state."""
import random

from handover_stream import QUESTIONS

PEOPLE = "Peter Nick Ray Michael Mike Ian Daniel Anna Carl Fred Jake Ann Pat Robert Bill Jim Luke Leo George Rachel Kim Andrew Steve Anne Ted Brian Tony Louis Maria Frank Laura Charles".split()
CITIES = "Paris London Berlin Boston Miami Dallas Seattle Denver Chicago Austin".split()
ITEMS = "key coin book hat pen ball ring card toy cup bell leaf doll sock drum stone".split()
COLORS = "red blue green yellow white black orange pink".split()
FAMILIES = {"original": ("gave", "received"), "novel": ("handed", "took")}


def transfer(a, b, color, verb):
    if verb in ("gave", "handed"):
        return f"{a} {verb} the {color} box to {b}."
    return f"{b} {verb} the {color} box from {a}."


def generate(pilot):
    rng = random.Random(10603 if pilot else 603)
    names = PEOPLE[:8] if pilot else PEOPLE[8:]
    serial = 0
    for pair in range(8 if pilot else 64):
        p = rng.sample(names, 4)
        starts, middle = p[:2], p[2:]
        colors, items = rng.sample(COLORS, 2), rng.sample(ITEMS, 2)
        places = rng.sample(CITIES, 6)
        early = dict(zip(p, places[:4]))
        late = dict(zip(starts, places[4:]))
        order = [rng.sample(range(n), n) for n in (4, 2, 2, 2, 2)]
        # Balance both voices inside each round. Randomize their color assignment.
        inverse = [rng.randrange(2) for _ in range(2)]
        for family, verbs in FAMILIES.items():
            for variant in range(2):
                activity = f"day-{serial + 1}"
                serial += 1
                events, sources = [], {}
                def add(key, text, **metadata):
                    events.append(dict(text=text, **metadata))
                    sources[key] = len(events)
                for i in order[0]:
                    add(("old", p[i]), f"{p[i]} is in {early[p[i]]}.")
                paths = [(starts[i ^ variant], middle[i], middle[1-i]) for i in range(2)]
                for k in range(2):
                    for i in order[1+k]:
                        a, b = paths[i][k:k+2]
                        verb = verbs[i ^ inverse[k]]
                        add((k+1, i), transfer(a,b,colors[i],verb),
                            step=k+1, verb=verb, truth=[a,b])
                    if k == 0:
                        for i in order[3]:
                            name = starts[i]
                            add(("new", name), f"{name} is in {late[name]}.")
                for i in order[4]:
                    add(("box", i), f"The {colors[i]} box has contained the {items[i]} throughout.")
                questions = []
                for i, (a,b,c) in enumerate(paths):
                    s = [sources[k] for k in (("box", i), (1,i), (2,i), ("new",a))]
                    paths_for_query = ([s[0],s[1]], s[:3], [s[0],s[2]], [s[0],s[1],s[3]])
                    for ask, gold, path in zip(QUESTIONS, [a,b,c,late[a]], paths_for_query, strict=True):
                        questions.append(dict(item=items[i], ask=ask, gold=gold, path=path))
                yield dict(activity=activity, family=family, pair=pair, variant=variant,
                           events=events, questions=questions)


def writer_question(text, role):
    return (text + "\nWho had the box " + role +
            " the transfer? Reply with just the person's name.")


def english_question(events, item, ask):
    lines = [(f"Round {e['step']}. " if "step" in e else "") + e["text"] for e in events]
    wording = {
        "initial": f"Who had the {item} before round 1?",
        "middle": f"Who had the {item} after round 1 and before round 2?",
        "current": f"Who has the {item} after round 2?",
        "city": f"Which city is the person who had the {item} before round 1 in now?",
    }
    return "\n".join(lines + [wording[ask] + " Reply with just the " +
                               ("city." if ask == "city" else "person's name.")])
