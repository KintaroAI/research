"""Deterministic open diagnostics. These small stories are NOT upstream datasets."""
import random

from . import mqar
from .schema import Case, Query


FAMILIES = ("mqar", "bridges", "revisions", "chains", "constraints")
PEOPLE = "Alina Bruno Chen Dora Farid Grace Hilda Joana Mateo Niko Priya Tobias".split()
PLACES = "Athens Beijing Dublin Genoa Helsinki Lisbon Milan Nairobi Oslo Prague Quito Tokyo".split()
OBJECTS = "lantern trumpet blanket violin ribbon compass poster medal mirror rocket wagon watch".split()
# No shared content word between the indirect question and the true record.
BRIDGES = (
    ("climbed the Eiffel Tower", "Paris", "Eiffel Tower"),
    ("climbed Mount Fuji", "Japan", "Mount Fuji"),
    ("toured the Colosseum", "Rome", "Colosseum"),
    ("toured the Taj Mahal", "India", "Taj Mahal"),
    ("toured the Acropolis", "Greece", "Acropolis"),
    ("explored the Grand Canyon", "Arizona", "Grand Canyon"),
)


def background(rng):
    return rng.choice((
        "During lunch {} discussed a {}.",
        "Yesterday {} ordered a new {}.",
        "After class {} sketched a {}.",
        "At the museum {} photographed a {}.",
    )).format(rng.choice(PEOPLE), rng.choice(OBJECTS))


def build(family, size, seed):
    if family == "mqar":
        yield mqar.generate(size, seed)
        return
    rng = random.Random(f"{seed}/{family}")
    people = rng.sample(PEOPLE, 5)
    places = rng.sample(PLACES, 4)
    name, other = people[:2]
    event, location, landmark = rng.choice(BRIDGES)
    codes = rng.sample("amber basil cedar jasper coral nickel quartz".split(), 2)
    tag = f"{family}-{seed}-{size}"
    # Keep the targets, foil and questions fixed as the amount of interference grows.
    positions = sorted(rng.sample(range(1, size//2+1), 4))
    a, b, c, d = positions
    later = rng.randint(size//2+1, size-2)
    records = [background(rng) for _ in range(size)]

    def put(pos, sentence):
        records[pos-1] = sentence

    if family == "bridges":
        put(a, f"{name} {event} yesterday.")
        put(later, f"{other} bought a guide to {location} but stayed home.")
        yield Case(tag, tuple(records), (
            Query(f"Who actually visited {location}?", size, (a,), (name,), "indirect"),
            Query(f"Who saw the {landmark}?", size, (a,), (name,), "literal"),
        ))
    elif family == "revisions":
        put(b, f"{name}'s office is in {places[0]}.")
        put(c, f"{other}'s office is in {places[2]}.")
        put(later, f"{name}'s office is in {places[1]}.")
        question = f"Which city is {name}'s office in?"
        yield Case(tag, tuple(records), (
            Query(question, b-1, (), (), "not-yet"),
            Query(question, later-1, (b,), (places[0],), "original"),
            Query(question, size, (later,), (places[1],), "updated"),
            Query(f"Where was {name}'s first office?", size, (b,), (places[0],), "historical"),
            Query(f"Where is {other}'s office?", size, (c,), (places[2],), "unchanged"),
            Query(f"Which city is {people[3]}'s office in?", size, (), (), "missing"),
        ))
    elif family == "chains":
        # Two complete parallel chains in independent random positions. Knowing
        # only the relation template leaves two different possible answers.
        a, b, c, d, u, v, w, x = rng.sample([i for i in range(1, size+1) if i != later], 8)
        for positions, keeper, mentor, city, color, code in (
            ((a,b,c,d), name, other, places[0], "cobalt", codes[0]),
            ((u,v,w,x), people[2], people[3], places[1], "copper", codes[1]),
        ):
            job, safe, teacher, area = positions
            put(job, f"{mentor} works in {city}.")
            put(safe, f"The keeper of the {color} safe is {keeper}.")
            put(teacher, f"{keeper}'s mentor is {mentor}.")
            put(area, f"The local code for {city} is {code}.")
        put(later, f"{people[4]} wrote about the cobalt safe and works in {places[2]}.")
        yield Case(tag, tuple(records), (
            Query("Who mentors the keeper of the cobalt safe?", size, (b,c), (other,), "2-hop"),
            Query("Where does the mentor of the cobalt safe keeper work?", size,
                  (b,c,a), (places[0],), "3-hop"),
            Query("What is the local code where the mentor of the cobalt safe keeper works?",
                  size, (b,c,a,d), (codes[0],), "4-hop"),
        ))
    elif family == "constraints":
        # An intervention pair. A fixed answer or a fixed record position cannot
        # demonstrate that the reader used the constraint.
        put(later, "A waiter recommends either the walnut tart or the strawberry sorbet.")
        for forbidden, answer in (("nuts", "sorbet"), ("berries", "tart")):
            put(c, f"I strongly dislike the taste of {forbidden} in desserts.")
            yield Case(tag+"-"+forbidden, tuple(records), (
                Query("My two options are walnut tart and strawberry sorbet. "
                      "Which should I pick? Reply tart or sorbet.", size, (c,), (answer,), "implicit"),
            ))
    else:
        raise ValueError("unknown local family")
