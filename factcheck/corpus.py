"""Deterministic generator for a synthetic evidence corpus and labeled claim set.

Every product, brand, place and organisation here is invented for this demo.
The fictional client is "Brightline Copy Studio (fictional)".
"""
from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path

CLIENT = "Brightline Copy Studio (fictional B2B marketing agency)"

ANTONYMS = [("matte", "glossy"), ("indoor", "outdoor"), ("foldable", "rigid"),
            ("manual", "automatic"), ("internal", "external"), ("single", "dual")]

PLACES = ["Port Calder", "Vessmoor", "Nordhaven Flats", "Quillbridge", "Tarrow Bay",
          "Elmsreach", "Kestrel Point", "Oranview"]
MAKERS = ["Quillmark Labs", "Ferrovane Works", "Lumora Devices", "Hexaline Gear",
          "Brenwick Instruments", "Oakshade Outfitters", "Teslow Appliances", "Corvane Mobility",
          "Sablewind Tech", "Driftcore Systems"]

# (attribute key, sentence template, claim templates, unit, value choices)
CATEGORIES = {
    "earbuds": {
        "noun": "earbuds", "names": ["Veltrix Aero", "Sonnet Drift", "Pulsewave Mini", "Harbor Buds", "Kiwa Echo"],
        "attrs": [
            ("battery", "The {P} delivers up to {v} hours of battery life on a single charge.",
             ["The {P} lasts {v} hours on one charge.", "With the {P} you get {v} hours of playback per charge."], "hours", [6, 7, 8, 9, 10, 12]),
            ("charge", "A full charge of the {P} takes {v} minutes.",
             ["The {P} fully charges in {v} minutes.", "Charging the {P} completely takes just {v} minutes."], "minutes", [45, 60, 75, 90]),
            ("weight", "Each {P} earbud weighs {v} grams.",
             ["A single {P} earbud weighs only {v} grams.", "Each earbud of the {P} weighs {v} grams."], "grams", [4, 5, 6, 7]),
            ("warranty", "The {P} is covered by a {v}-year limited warranty.",
             ["The {P} comes with a {v}-year warranty.", "Buyers of the {P} get a {v}-year limited warranty."], "years", [1, 2, 3]),
        ],
        "features": ["active noise cancellation", "multipoint pairing", "wireless charging", "spatial audio", "a transparency mode"],
        "antonym": ("matte", "glossy"), "adj_sentence": "The {P} charging case has a {a} finish.",
        "adj_claim": "The {P} case features a {a} finish.",
    },
    "thermostat": {
        "noun": "smart thermostat", "names": ["Calidra T3", "Nestor Loop", "Thermiq Halo", "Brisa Core", "Ember Grid"],
        "attrs": [
            ("standby", "The {P} draws {v} watts in standby mode.",
             ["In standby the {P} uses {v} watts.", "The {P} consumes {v} watts while in standby."], "watts", [1, 2, 3]),
            ("range", "The {P} room sensor works at distances of up to {v} meters.",
             ["The {P} sensor reaches up to {v} meters.", "The room sensor of the {P} covers {v} meters."], "meters", [10, 15, 20, 30]),
            ("warranty", "The {P} is backed by a {v}-year warranty.",
             ["The {P} includes a {v}-year warranty.", "Every {P} carries a {v}-year warranty."], "years", [2, 3, 5]),
            ("display", "The {P} has a {v}-inch touch display.",
             ["The {P} sports a {v}-inch touchscreen.", "A {v}-inch touch display sits on the front of the {P}."], "inches", [2, 3, 4]),
        ],
        "features": ["geofencing", "voice control", "humidity sensing", "offline schedules", "energy reports"],
        "antonym": ("indoor", "outdoor"), "adj_sentence": "The {P} is rated for {a} installation only.",
        "adj_claim": "The {P} is designed for {a} installation.",
    },
    "ebike": {
        "noun": "e-bike", "names": ["Corvane Glide", "Ridgeline E5", "Metro Volt", "Sprocket Nova", "Trailfox R2"],
        "attrs": [
            ("range", "The {P} reaches a range of up to {v} km per charge.",
             ["The {P} can travel {v} km on a single charge.", "On one charge the {P} covers up to {v} km."], "km", [50, 60, 70, 80, 100]),
            ("motor", "The {P} uses a {v} W hub motor.",
             ["The {P} is powered by a {v} W motor.", "A {v} W hub motor drives the {P}."], "W", [250, 350, 500]),
            ("weight", "The {P} weighs {v} kg including the battery.",
             ["The {P} weighs {v} kg with its battery.", "Including the battery, the {P} weighs {v} kg."], "kg", [18, 20, 22, 24, 26]),
            ("charge", "Recharging the {P} battery takes {v} hours.",
             ["The {P} battery recharges in {v} hours.", "It takes {v} hours to recharge the {P} battery."], "hours", [3, 4, 5, 6]),
        ],
        "features": ["regenerative braking", "integrated lights", "a removable battery", "app-based locking", "a torque sensor"],
        "antonym": ("foldable", "rigid"), "adj_sentence": "The {P} has a {a} aluminium frame.",
        "adj_claim": "The {P} is built on a {a} frame.",
    },
    "powerstation": {
        "noun": "portable power station", "names": ["Voltbarn 500", "Gridless Pro", "Campcell X", "Ampere Den", "Solvi Pack"],
        "attrs": [
            ("capacity", "The {P} stores {v} Wh of energy.",
             ["The {P} has a capacity of {v} Wh.", "With {v} Wh of storage, the {P} powers small appliances."], "Wh", [300, 500, 700, 1000]),
            ("output", "The {P} provides a continuous output of {v} W.",
             ["The {P} delivers {v} W of continuous power.", "Continuous output on the {P} is rated at {v} W."], "W", [300, 600, 800, 1200]),
            ("weight", "The {P} weighs {v} kg.",
             ["The {P} tips the scales at {v} kg.", "At {v} kg, the {P} is easy to carry."], "kg", [6, 8, 10, 12]),
            ("charge", "The {P} recharges from a wall outlet in {v} hours.",
             ["From a wall socket the {P} recharges in {v} hours.", "Wall charging the {P} takes {v} hours."], "hours", [2, 3, 4, 5]),
        ],
        "features": ["pass-through charging", "solar input", "a wireless charging pad", "app monitoring", "an emergency power mode"],
        "antonym": ("single", "dual"), "adj_sentence": "The {P} has a {a} cooling fan.",
        "adj_claim": "The {P} uses a {a} cooling fan.",
    },
    "vacuum": {
        "noun": "robot vacuum", "names": ["Dustra V8", "Sweeplo One", "Orbi Clean", "Nimbus Mop", "Tidy Sentinel"],
        "attrs": [
            ("runtime", "The {P} runs for up to {v} minutes per charge.",
             ["The {P} cleans for {v} minutes on one charge.", "Runtime on the {P} reaches {v} minutes."], "minutes", [90, 120, 150, 180]),
            ("suction", "The {P} generates {v} Pa of suction.",
             ["The {P} offers {v} Pa of suction power.", "Suction on the {P} is rated at {v} Pa."], "Pa", [2000, 2500, 3000, 4000]),
            ("bin", "The {P} dustbin holds {v} ml.",
             ["The {P} has a {v} ml dustbin.", "The {P} dustbin can hold {v} ml of debris."], "ml", [300, 400, 450, 600]),
            ("noise", "The {P} operates at {v} dB in quiet mode.",
             ["In quiet mode the {P} runs at {v} dB.", "The {P} produces just {v} dB in quiet mode."], "dB", [52, 55, 58, 62]),
        ],
        "features": ["lidar mapping", "carpet detection", "a self-emptying dock", "mopping", "no-go zones"],
        "antonym": ("manual", "automatic"), "adj_sentence": "The {P} uses {a} dustbin emptying.",
        "adj_claim": "Dustbin emptying on the {P} is {a}.",
    },
    "drone": {
        "noun": "camera drone", "names": ["Skyvane S2", "Hoverlark", "Aerocrest Lite", "Falcora Mini", "Zephyr Scout"],
        "attrs": [
            ("flight", "The {P} flies for up to {v} minutes per battery.",
             ["The {P} stays airborne for {v} minutes on a battery.", "Flight time on the {P} reaches {v} minutes."], "minutes", [25, 30, 34, 40]),
            ("range", "The {P} has a transmission range of {v} km.",
             ["The {P} transmits video up to {v} km away.", "Transmission range for the {P} is {v} km."], "km", [4, 6, 8, 10]),
            ("weight", "The {P} weighs {v} grams at takeoff.",
             ["Takeoff weight of the {P} is {v} grams.", "The {P} weighs only {v} grams."], "grams", [249, 320, 570, 720]),
            ("camera", "The {P} camera captures {v} MP stills.",
             ["The {P} shoots {v} MP photos.", "Stills from the {P} camera are {v} MP."], "MP", [12, 20, 48]),
        ],
        "features": ["obstacle avoidance", "a follow-me mode", "return-to-home", "a 3-axis gimbal", "night mode"],
        "antonym": ("internal", "external"), "adj_sentence": "The {P} records to {a} storage.",
        "adj_claim": "The {P} saves footage to {a} storage.",
    },
    "watch": {
        "noun": "smartwatch", "names": ["Tempo Arc", "Lyra Band", "Chronex Fit", "Wristly Neo", "Pace Orbit"],
        "attrs": [
            ("battery", "The {P} runs for up to {v} days on a single charge.",
             ["The {P} lasts {v} days between charges.", "Battery life on the {P} reaches {v} days."], "days", [3, 5, 7, 10, 14]),
            ("water", "The {P} is water resistant to {v} meters.",
             ["The {P} resists water down to {v} meters.", "You can take the {P} to {v} meters underwater."], "meters", [30, 50, 100]),
            ("weight", "The {P} weighs {v} grams without the strap.",
             ["Without its strap the {P} weighs {v} grams.", "The {P} case alone weighs {v} grams."], "grams", [28, 32, 38, 45]),
            ("display", "The {P} has a {v}-inch display.",
             ["The {P} features a {v}-inch screen.", "A {v}-inch display tops the {P}."], "inches", [1.2, 1.4, 1.6]),
        ],
        "features": ["built-in GPS", "contactless payments", "sleep tracking", "an altimeter", "offline maps"],
        "antonym": ("single", "dual"), "adj_sentence": "The {P} uses a {a} band GPS receiver.",
        "adj_claim": "The {P} has a {a} band GPS receiver.",
    },
    "chair": {
        "noun": "office chair", "names": ["Postura One", "Seatwell Pro", "Arbor Task", "Kinetiq Seat", "Lumbo Flex"],
        "attrs": [
            ("load", "The {P} supports a maximum load of {v} kg.",
             ["The {P} holds up to {v} kg.", "Maximum load for the {P} is {v} kg."], "kg", [120, 136, 150]),
            ("weight", "The {P} weighs {v} kg fully assembled.",
             ["Assembled, the {P} weighs {v} kg.", "The {P} weighs {v} kg once assembled."], "kg", [14, 16, 18, 21]),
            ("warranty", "The {P} carries a {v}-year warranty.",
             ["The {P} is covered for {v} years.", "Every {P} ships with a {v}-year warranty."], "years", [5, 7, 10, 12]),
            ("seat", "The {P} seat height adjusts up to {v} mm.",
             ["Seat height on the {P} goes up to {v} mm.", "The {P} seat rises to {v} mm."], "mm", [480, 520, 540]),
        ],
        "features": ["adjustable lumbar support", "4D armrests", "a seat depth slider", "a headrest", "a tilt lock"],
        "antonym": ("manual", "automatic"), "adj_sentence": "The {P} has {a} tilt tension adjustment.",
        "adj_claim": "Tilt tension on the {P} is {a}.",
    },
    "espresso": {
        "noun": "espresso machine", "names": ["Crema Forge", "Barista Lune", "Ristra 9", "Doppio Arc", "Moka Prime"],
        "attrs": [
            ("pressure", "The {P} pump produces {v} bar of pressure.",
             ["The {P} pump reaches {v} bar.", "Pump pressure on the {P} is {v} bar."], "bar", [9, 15, 19, 20]),
            ("tank", "The {P} water tank holds {v} liters.",
             ["The {P} has a {v} liter water tank.", "Its water tank lets the {P} hold {v} liters."], "liters", [1.2, 1.5, 1.8, 2]),
            ("heat", "The {P} heats up in {v} seconds.",
             ["The {P} is ready to brew in {v} seconds.", "Heat-up time on the {P} is {v} seconds."], "seconds", [3, 25, 30, 45]),
            ("power", "The {P} is rated at {v} W.",
             ["The {P} draws {v} W.", "Power rating of the {P} is {v} W."], "W", [1200, 1350, 1500, 1700]),
        ],
        "features": ["a steam wand", "a built-in grinder", "a PID temperature controller", "a hot water spout", "auto shut-off"],
        "antonym": ("single", "dual"), "adj_sentence": "The {P} uses a {a} boiler.",
        "adj_claim": "The {P} is a {a} boiler machine.",
    },
    "tent": {
        "noun": "camping tent", "names": ["Ridgecamp 2", "Pinehollow 4", "Summit Nest", "Driftwood Dome", "Alpen Cove"],
        "attrs": [
            ("weight", "The {P} has a packed weight of {v} kg.",
             ["Packed, the {P} weighs {v} kg.", "The packed weight of the {P} is {v} kg."], "kg", [1.4, 2.1, 2.8, 3.5]),
            ("waterproof", "The {P} flysheet has a waterproof rating of {v} mm.",
             ["The {P} fly is rated to {v} mm.", "Waterproof rating of the {P} flysheet is {v} mm."], "mm", [1500, 2000, 3000, 4000]),
            ("setup", "The {P} can be pitched in {v} minutes.",
             ["You can pitch the {P} in {v} minutes.", "Setting up the {P} takes {v} minutes."], "minutes", [5, 8, 10, 15]),
            ("height", "The {P} offers a peak height of {v} cm.",
             ["Peak height inside the {P} is {v} cm.", "The {P} has {v} cm of peak height."], "cm", [100, 120, 150, 190]),
        ],
        "features": ["a vestibule", "color-coded poles", "mesh ventilation panels", "a footprint groundsheet", "storm guy lines"],
        "antonym": ("single", "dual"), "adj_sentence": "The {P} has a {a} wall design.",
        "adj_claim": "The {P} uses a {a} wall construction.",
    },
}

# Conversions used to create unit-converted SUPPORTED claims: unit -> (new unit, factor)
CONVERSIONS = {"hours": ("minutes", 60), "kg": ("grams", 1000), "km": ("meters", 1000),
               "minutes": ("seconds", 60), "liters": ("ml", 1000), "years": ("months", 12)}

NEI_TEMPLATES = [
    "The {P} won the 2025 Lumen Design Prize.",
    "The {P} is the best-selling {noun} in Elmsreach.",
    "The {P} has an average customer rating of 4.8 stars.",
    "The {P} is sold in 30 countries.",
    "The {P} was developed over {n} years by a team of engineers.",
    "The {P} ships in fully recyclable packaging.",
    "Over {n}0,000 units of the {P} have been sold.",
]

UNKNOWN_PRODUCTS = ["Zentor Q9", "Halvex Prime", "Morrow K7", "Ostrel Duo", "Pyxa Rail", "Glimmer S4",
                    "Tovik Air", "Rennu Max", "Vortell 3", "Quorra Lite", "Brix Halo", "Nuvant X2",
                    "Cindel Go", "Arvo Plus", "Selka R1"]


def fmt(v) -> str:
    if isinstance(v, float) and not v.is_integer():
        return f"{v:g}"
    return str(int(v))


@dataclass
class Product:
    doc_id: str
    name: str
    category: str
    maker: str
    place: str
    values: dict
    supported: list
    unsupported: list
    adj: str
    sentences: list = field(default_factory=list)


def build_corpus(seed: int = 7) -> list[Product]:
    rng = random.Random(seed)
    products = []
    i = 0
    for cat, spec in CATEGORIES.items():
        for name in spec["names"]:
            i += 1
            values = {a[0]: rng.choice(a[4]) for a in spec["attrs"]}
            feats = spec["features"][:]
            rng.shuffle(feats)
            p = Product(doc_id=f"DOC-{i:03d}", name=name, category=cat, maker=rng.choice(MAKERS),
                        place=rng.choice(PLACES), values=values, supported=feats[:2], unsupported=[feats[2]],
                        adj=rng.choice(spec["antonym"]))
            s = [f"The {name} is a {spec['noun']} made by {p.maker}."]
            for key, tmpl, _c, unit, _vals in spec["attrs"]:
                s.append(tmpl.format(P=name, v=fmt(values[key])))
            s.append(f"The {name} supports {feats[0]}.")
            s.append(f"The {name} also includes {feats[1]}.")
            s.append(f"The {name} does not support {feats[2]}.")
            s.append(spec["adj_sentence"].format(P=name, a=p.adj))
            s.append(f"The {name} is assembled in {p.place}.")
            p.sentences = s
            products.append(p)
    return products


def _other(rng, choices, current):
    opts = [c for c in choices if c != current]
    return rng.choice(opts)


def build_claims(products: list[Product], seed: int = 11) -> list[dict]:
    """Return labeled claims; each SUPPORTED/REFUTED claim records its gold doc + sentence index."""
    rng = random.Random(seed)
    claims = []

    def add(text, label, kind, p=None, sent_idx=None):
        claims.append({"claim_id": f"C{len(claims) + 1:03d}", "claim": text, "label": label, "kind": kind,
                       "doc_id": p.doc_id if p else "", "gold_sentence": sent_idx if sent_idx is not None else -1})

    def attr_idx(p, key):
        keys = [a[0] for a in CATEGORIES[p.category]["attrs"]]
        return keys.index(key)

    prods = products[:]
    # --- SUPPORTED -------------------------------------------------------
    for p in rng.sample(prods, 22):  # numeric paraphrase, same unit
        a = rng.choice(CATEGORIES[p.category]["attrs"])
        add(rng.choice(a[2]).format(P=p.name, v=fmt(p.values[a[0]])), "SUPPORTED", "numeric", p, 1 + attr_idx(p, a[0]))
    conv_prods = [p for p in prods if any(a[3] in CONVERSIONS for a in CATEGORIES[p.category]["attrs"])]
    for p in rng.sample(conv_prods, 8):  # unit-converted numeric
        a = rng.choice([a for a in CATEGORIES[p.category]["attrs"] if a[3] in CONVERSIONS])
        new_unit, factor = CONVERSIONS[a[3]]
        v = p.values[a[0]] * factor
        text = rng.choice(a[2]).format(P=p.name, v=fmt(float(v))).replace(f" {a[3]}", f" {new_unit}") \
            .replace(f"-{a[3][:-1]}", f"-{new_unit[:-1]}")
        add(text, "SUPPORTED", "unit_conversion", p, 1 + attr_idx(p, a[0]))
    for p in rng.sample(prods, 10):
        j = rng.randint(0, 1)
        verb = rng.choice(["comes with", "offers", "supports", "has"])
        add(f"The {p.name} {verb} {p.supported[j]}.", "SUPPORTED", "feature", p, 5 + j)
    for p in rng.sample(prods, 6):
        add(CATEGORIES[p.category]["adj_claim"].format(P=p.name, a=p.adj), "SUPPORTED", "adjective", p, 8)
    for p in rng.sample(prods, 4):
        add(f"The {p.name} is built in {p.place}.", "SUPPORTED", "place", p, 9)
    # --- REFUTED ---------------------------------------------------------
    for p in rng.sample(prods, 22):  # numeric mismatch trap
        a = rng.choice(CATEGORIES[p.category]["attrs"])
        wrong = _other(rng, a[4], p.values[a[0]])
        add(rng.choice(a[2]).format(P=p.name, v=fmt(wrong)), "REFUTED", "numeric", p, 1 + attr_idx(p, a[0]))
    for p in rng.sample(prods, 8):  # negation of a supported feature
        j = rng.randint(0, 1)
        neg = rng.choice(["does not offer", "does not support", "lacks", "comes without"])
        add(f"The {p.name} {neg} {p.supported[j]}.", "REFUTED", "negation", p, 5 + j)
    for p in rng.sample(prods, 8):  # positive claim on an explicitly unsupported feature
        verb = rng.choice(["supports", "offers", "includes"])
        add(f"The {p.name} {verb} {p.unsupported[0]}.", "REFUTED", "negation", p, 7)
    for p in rng.sample(prods, 8):  # antonym trap
        spec = CATEGORIES[p.category]
        anti = [x for x in spec["antonym"] if x != p.adj][0]
        add(spec["adj_claim"].format(P=p.name, a=anti), "REFUTED", "antonym", p, 8)
    for p in rng.sample(prods, 4):
        add(f"The {p.name} is built in {_other(rng, PLACES, p.place)}.", "REFUTED", "place", p, 9)
    # --- NOT ENOUGH INFO ---------------------------------------------------
    for k, uname in enumerate(UNKNOWN_PRODUCTS):  # unknown entity carrying a value from a real doc
        p = rng.choice(prods)
        a = rng.choice(CATEGORIES[p.category]["attrs"])
        add(rng.choice(a[2]).format(P=uname, v=fmt(p.values[a[0]])), "NOT ENOUGH INFO", "unknown_entity")
    for p in rng.sample(prods, 20):
        t = rng.choice(NEI_TEMPLATES)
        add(t.format(P=p.name, noun=CATEGORIES[p.category]["noun"], n=rng.randint(2, 6)), "NOT ENOUGH INFO", "unstated_fact", p)
    for p in rng.sample(prods, 15):  # feature from same category that the doc never mentions
        spec = CATEGORIES[p.category]
        unmentioned = [f for f in spec["features"] if f not in p.supported + p.unsupported]
        verb = rng.choice(["supports", "offers", "includes"])
        add(f"The {p.name} {verb} {rng.choice(unmentioned)}.", "NOT ENOUGH INFO", "unmentioned_feature", p)
    return claims


DRAFTS = {
    "blog_ebike_roundup.txt": (
        "Spring commuting just got easier. The Corvane Glide reaches a range of up to {r1} km per charge. "
        "The Metro Volt weighs {w_wrong} kg including the battery. We absolutely love how these bikes feel! "
        "The Sprocket Nova does not support {sn_feat}. The Trailfox R2 won the 2025 Lumen Design Prize. "
        "Order yours today and ride into summer. The Ridgeline E5 uses a {re_motor} W hub motor."
    ),
    "product_copy_earbuds.txt": (
        "Meet the Veltrix Aero. The Veltrix Aero lasts {va_wrong} hours on one charge. "
        "A full charge of the Veltrix Aero takes {va_charge} minutes. The Veltrix Aero supports {va_unsup}. "
        "Each Veltrix Aero earbud weighs {va_weight} grams. Is this the comfiest pair you will ever own? "
        "The Zentor Q9 lasts 12 hours on one charge."
    ),
}


def build_drafts(products: list[Product]) -> dict[str, str]:
    by = {p.name: p for p in products}
    ve, mv, cg, sn, re_ = by["Veltrix Aero"], by["Metro Volt"], by["Corvane Glide"], by["Sprocket Nova"], by["Ridgeline E5"]
    wrong_w = next(v for v in [18, 20, 22, 24, 26] if v != mv.values["weight"])
    wrong_b = next(v for v in [6, 7, 8, 9, 10, 12] if v != ve.values["battery"])
    return {
        "blog_ebike_roundup.txt": DRAFTS["blog_ebike_roundup.txt"].format(
            r1=fmt(cg.values["range"]), w_wrong=wrong_w, sn_feat=sn.supported[0], re_motor=fmt(re_.values["motor"])),
        "product_copy_earbuds.txt": DRAFTS["product_copy_earbuds.txt"].format(
            va_wrong=wrong_b, va_charge=fmt(ve.values["charge"]), va_unsup=ve.unsupported[0], va_weight=fmt(ve.values["weight"])),
    }


def write_dataset(out_dir: Path, seed: int = 7) -> dict:
    out_dir = Path(out_dir)
    (out_dir / "drafts").mkdir(parents=True, exist_ok=True)
    products = build_corpus(seed)
    claims = build_claims(products, seed + 4)
    docs = [{"doc_id": p.doc_id, "title": f"{p.name} spec sheet (fictional)", "product": p.name,
             "category": p.category, "sentences": p.sentences} for p in products]
    (out_dir / "corpus.json").write_text(json.dumps({"client": CLIENT, "documents": docs}, indent=2))
    with open(out_dir / "claims.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(claims[0].keys()))
        w.writeheader()
        w.writerows(claims)
    for name, text in build_drafts(products).items():
        (out_dir / "drafts" / name).write_text(text + "\n")
    return {"documents": len(docs), "sentences": sum(len(d["sentences"]) for d in docs), "claims": len(claims)}


def load_corpus(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text())["documents"]


def load_claims(path: Path) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["gold_sentence"] = int(r["gold_sentence"])
    return rows
