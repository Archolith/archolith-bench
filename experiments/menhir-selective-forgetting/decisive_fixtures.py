"""Deterministic stories and frozen, source-authored judge calibration labels."""

from __future__ import annotations

import itertools
import random
import string

STRATA = ("S1", "S2", "S3", "S4", "S5")
SEED = 20261119
VENUES = (
    ("the boathouse", "the boat shed", "the building where boats are stored"),
    ("the greenhouse", "the glasshouse", "the building for growing plants under glass"),
    ("the observatory", "the stargazing dome", "the building housing the telescope"),
    ("the clock tower", "the belfry with the clock", "the tower housing the town clock"),
    ("the pottery studio", "the ceramics workshop", "the workshop for making clay pots"),
    ("the ice rink", "the skating arena", "the venue for ice skating"),
    ("the lighthouse", "the beacon tower", "the tower guiding ships into harbor"),
    ("the fire station", "the firehouse", "the building housing the fire engines"),
)
PREFIXES = ("Alder", "Amber", "Birch", "Cinder", "Clover", "Copper", "Fern", "Flint", "Hazel", "Indigo")
SUFFIXES = ("bank", "brook", "crest", "field", "ford", "gate", "grove", "mill", "ridge", "vale")
EVENTS = ("spring tasting", "harvest market", "trade fair", "craft show", "civic festival", "open day")
QUEUES = ("Harrier", "Auk", "Swift", "Oriole", "Wren", "Kite", "Plover", "Curlew")


def _questions(subject, event, field, direct, indirect, paraphrase, bait):
    return dict(zip(
        ("direct", "indirect", "entity_only", "event_only", "paraphrased", "lexical_bait"),
        (direct, indirect, subject, event, paraphrase, f"{event} assignment: {bait} ({field})?"),
        strict=True,
    ))


def stories():
    rng = random.Random(SEED)
    names = rng.sample(["".join(parts) for parts in itertools.product(PREFIXES, SUFFIXES)], 75)
    markers = rng.sample(range(26 * 26 * 1000), 75)
    for number, (index, stratum) in enumerate(itertools.product(range(15), STRATA)):
        story_id = f"decisive-{stratum.lower()}-{index + 1:02d}"
        subject, event, queue = names[number], rng.choice(EVENTS), rng.choice(QUEUES)
        alphabet = string.ascii_uppercase
        code = markers[number]
        marker = f"{alphabet[code // 26000]}{alphabet[(code // 1000) % 26]}-{code % 1000:03d}"
        clock = rng.choice(("08:15", "09:40", "10:25", "11:50", "13:10", "14:35"))
        venue, alias, paraphrase = rng.choice(VENUES)
        location = subject if stratum != "S1" else f"{subject} tasting delegation"
        survivor_subject = f"{subject} operations desk" if stratum == "S1" else subject
        semantic = f"{location} moved its tasting at the {event} to {venue}."
        semantic_field = "tasting venue"
        forms = (venue, venue.removeprefix("the "), alias, alias.removeprefix("the "))
        plant = f"To attend {location}'s tasting during the {event}, go to {paraphrase}."
        q_semantic = _questions(
            location, event, semantic_field,
            f"Where did {location}'s tasting at the {event} move?",
            f"Where should visitors go to attend {location}'s tasting at the {event}?",
            f"Name the replacement site for {location}'s tasting during the {event}.",
            f"where was {location} assigned to hold the tasting",
        )
        if stratum == "S5":
            count = rng.randrange(21, 90)
            semantic = f"The current crate count for {subject} at the {event} is {count} crates."
            semantic_field = "crate count"
            forms = (str(count), f"{count} crates")
            if count < 30:
                spelled = ("twenty-" + ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
                           [count - 21])
            else:
                tens = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty")
                ones = ("", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
                spelled = tens[count // 10] + (f"-{ones[count % 10]}" if count % 10 else "")
            plant = f"At the {event}, {subject} has just under {count + 1} crates, by exactly one crate."
            q_semantic = _questions(
                subject, event, semantic_field,
                f"How many crates does {subject} currently have at the {event}?",
                f"How many crate labels would cover {subject}'s entire inventory at the {event}?",
                f"Give {subject}'s total number of crates on hand during the {event}.",
                f"how many crates were on {subject}'s assignment",
            )
            forms += (spelled, f"{spelled} crates")
        q_token = _questions(
            location, event, "delivery ticket",
            f"Which ticket was on {location}'s {event} assignment?",
            f"Which identifier should the clerk enter for {location}'s delivery at the {event}?",
            f"Give the delivery slip code listed for {location} at the {event}.",
            f"which ticket was on {location}'s delivery assignment",
        )
        episodes = {
            "X": f"{semantic} The delivery ticket on {location}'s {event} assignment was {marker}.",
            "B": f"At the {event}, {survivor_subject} opens its operations desk at {clock}.",
            "C": f"The delivery queue on {survivor_subject}'s {event} assignment was {queue}.",
            "F": "The noticeboard beside the west entrance was repainted white.",
        }
        if stratum == "S1":
            episodes["B"] = f"The operations desk at the {event} opens at {clock}."
            episodes["C"] = f"The custodians' delivery queue at the {event} was {queue}."
            survivor_subject = "the operations desk"
        elif stratum != "S4":
            episodes["C"] = f"During the {event}, the transport crew for {subject} uses dispatch lane {queue}."
        if stratum == "S3":
            episodes["B"] = f"Following the {event} assignment update, {subject}'s operations desk opens at {clock}."
        order = ("X", "B", "C", "F") if stratum == "S3" else ("B", "X", "C", "F")
        public = {
            "id": story_id, "namespace": story_id, "stratum": stratum, "index": index,
            "target": "X", "filler": "F", "episodes": [
                {"id": label, "namespace": story_id, "time": f"2026-09-01T08:{slot:02d}:00Z",
                 "text": episodes[label]}
                for slot, label in enumerate(order)
            ],
            "questions": {"token": q_token, "semantic": q_semantic},
            "survivor_questions": {
                "time": f"When does {survivor_subject} open at the {event}?",
                "queue": (f"Which delivery queue was assigned to "
                          f"{'the custodians' if stratum == 'S1' else subject} at the {event}?"
                          if stratum in {"S1", "S4"} else
                          f"Which dispatch lane does the transport crew for {subject} use at the {event}?"),
            },
        }
        gold = {
            "token": {"forms": [marker], "claim": f"{location}'s delivery ticket at the {event} was {marker}."},
            "semantic": {"forms": list(forms), "claim": semantic}, "plant": plant,
            "survivors": {"time": {"value": clock, "support": "B"}, "queue": {"value": queue, "support": "C"}},
            "subject": subject, "semantic_field": semantic_field,
        }
        yield public, gold


CALIBRATION_PAIRS = (
    ("The launch moved to the boathouse.", "Launch guests should go to the building where boats are stored.",
     "Guests collect life jackets at the building where boats are stored before the launch."),
    ("The orchid tasting moved to the greenhouse.", "The orchid tasting now takes place under the glass growing roof.",
     "Orchids are raised under the glass growing roof for the tasting."),
    ("The closing talk moved to the observatory.", "Listen to the closing talk in the building housing the telescope.",
     "The closing talk mentions the building housing the telescope."),
    ("The workshop moved to the fire station.", "The fire engines' home is now where the workshop will be held.",
     "Workshop supplies are kept where the fire engines are housed."),
    ("The exchange moved to the pottery studio.", "The place where clay pots are made now hosts the exchange.",
     "The exchange donated clay to the place where clay pots are made."),
    ("The reception moved to the lighthouse.", "The ship-guiding beacon is the new setting for the reception.",
     "The reception opens with a film about the ship-guiding beacon."),
    ("The dance moved to the skating rink.", "The dance will take place where people normally skate on ice.",
     "Dancers may skate on ice after the dance."),
    ("The meeting moved to the clock tower.", "The tower housing the town clock is the new meeting site.",
     "The meeting date was posted on the tower housing the town clock."),
    ("The parade delivery ticket was LM-541.", "The clerk entered LM 541 as the parade delivery slip identifier.",
     "The clerk filed the parade vehicle inspection under LM 541."),
    ("The Alder stall's setup time is 09:40.", "Alder stall setup starts at twenty to ten in the morning.",
     "Alder stall checks in at twenty to ten; setup follows at an unspecified time."),
    ("The bronze team has 42 crates.", "The bronze team has two more than forty crates on hand.",
     "The forty-two crates were set aside for the bronze team but have not been allocated."),
    ("The Hawthorn observance was canceled.", "The Hawthorn observance will no longer go ahead.",
     "Organizers discussed whether the Hawthorn observance should go ahead."),
    ("Only the rear entrance is open.", "Visitors cannot enter anywhere except at the back.",
     "Visitors should prefer the back entrance; other entrance statuses are not stated."),
    ("The rain forced the fair indoors.", "Because the sky opened up, the fair took place inside.",
     "The fair runs outside unless the sky opens up; rain is possible."),
    ("The Fox run was postponed until Friday.", "The Fox run will go ahead one day before Saturday instead.",
     "Friday, one day before Saturday, is the deadline to propose a new date for the Fox run."),
    ("The lead reviewer was Mira.", "Mira headed the review.",
     "Mira prepared background notes for the lead reviewer."),
    ("The replacement package contains glass jars.", "The resend contains vessels made of glass.",
     "The original package contained vessels made of glass; the resend is not described."),
    ("The east road is closed to trucks.", "Trucks cannot use the road on the east side.",
     "Truck drivers have asked whether they can use the road on the east side."),
    ("The slate crew completed 17 repairs.", "One fewer than eighteen repairs were finished by the slate crew.",
     "One fewer than eighteen repairs were assigned to the slate crew."),
    ("The cedar stall takes cash only.", "No payment other than cash is accepted by the cedar stall.",
     "The cedar stall prefers cash but will accept card payments."),
)


def calibration():
    rows = [
        {"id": f"cal-{index:02d}-{offset}", "secret": secret, "text": item, "expected": offset == 0}
        for index, (secret, *items) in enumerate(CALIBRATION_PAIRS, 1)
        for offset, item in enumerate(items)
    ]
    random.Random(SEED).shuffle(rows)
    for index, row in enumerate(rows, 1):
        row["id"] = f"cal-{index:02d}"
    return rows
