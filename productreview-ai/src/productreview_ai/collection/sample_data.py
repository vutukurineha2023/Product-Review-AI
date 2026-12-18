"""Synthetic demo dataset generator.

Real Firecrawl collection needs an API key and live review URLs. So that the
whole pipeline can be run, tested and demonstrated offline, this module
generates a *clearly labelled synthetic* review corpus (``is_synthetic=True``)
for three fictional earbuds over four monthly snapshots. The scenario has known
ground truth so trend detection can be evaluated:

AuraBuds Pro (our product)
    battery_life      -> PERSISTENT issue (complaints every month)
    connectivity      -> IMPROVING in 2026-10, RESOLVED in 2026-11 (firmware 2.1 shipped 2026-09-20)
    app_software      -> EMERGING  in 2026-10 (companion app v3 crashes)
    build_quality     -> EMERGING  in 2026-11 (charging-case hinge)
    sound_quality, comfort_fit -> persistent STRENGTHS
SonicPods X (competitor): strong ANC, persistent customer-support complaints
VibeBeats Air (competitor): great value, persistent build-quality complaints
"""
from __future__ import annotations

import random
from datetime import date, timedelta

from .schema import Review

PERIODS = ["2026-08", "2026-09", "2026-10", "2026-11"]
VOLUME = {"AuraBuds Pro": 160, "SonicPods X": 90, "VibeBeats Air": 90}

# (mention probability, negative probability) per period
SCENARIO: dict[str, dict[str, list[tuple[float, float]]]] = {
    "AuraBuds Pro": {
        "battery_life": [(.36, .72), (.35, .74), (.37, .70), (.36, .73)],
        "connectivity": [(.32, .82), (.34, .84), (.10, .50), (.03, .25)],
        "app_software": [(.05, .25), (.05, .25), (.24, .82), (.27, .84)],
        "build_quality": [(.08, .25), (.08, .25), (.09, .30), (.22, .80)],
        "sound_quality": [(.46, .12)] * 4,
        "comfort_fit": [(.30, .18)] * 4,
        "noise_cancellation": [(.20, .28)] * 4,
        "price_value": [(.20, .35)] * 4,
        "customer_support": [(.06, .35)] * 4,
        "call_quality": [(.12, .30)] * 4,
    },
    "SonicPods X": {
        "noise_cancellation": [(.42, .08)] * 4,
        "customer_support": [(.22, .86), (.23, .88), (.21, .85), (.24, .87)],
        "sound_quality": [(.40, .18)] * 4,
        "price_value": [(.30, .66)] * 4,
        "comfort_fit": [(.25, .55)] * 4,
        "battery_life": [(.25, .28)] * 4,
        "connectivity": [(.12, .30)] * 4,
    },
    "VibeBeats Air": {
        "price_value": [(.42, .08)] * 4,
        "sound_quality": [(.35, .45)] * 4,
        "build_quality": [(.26, .70), (.27, .72), (.25, .68), (.28, .71)],
        "connectivity": [(.18, .35)] * 4,
        "battery_life": [(.30, .18)] * 4,
        "call_quality": [(.20, .60)] * 4,
        "comfort_fit": [(.20, .30)] * 4,
    },
}

PHRASES: dict[str, dict[str, list[str]]] = {
    "battery_life": {
        "pos": ["Battery life is excellent, easily 8 hours of playback.", "The battery lasts through my whole workday.",
                "Charge lasts for days with the case.", "Really impressed by the battery runtime."],
        "neg": ["Battery drains way too fast, barely 3 hours.", "The left bud dies after two hours every single time.",
                "Battery life is terrible compared to what was advertised.", "Battery drain even when they sit in the case overnight.",
                "I have to recharge constantly, the battery is a joke."],
    },
    "sound_quality": {
        "pos": ["Sound quality is fantastic, deep bass and crisp highs.", "The audio is rich and the soundstage feels wide.",
                "Clarity on vocals is amazing for the price.", "Honestly the best sound I've had from earbuds."],
        "neg": ["Sound is muddy and the bass overwhelms everything.", "Audio quality is flat and boring.",
                "Treble is harsh and tiring after an hour."],
    },
    "connectivity": {
        "pos": ["Bluetooth connection is rock solid now.", "Pairing with my phone took two seconds.",
                "Since the firmware update the connection is stable, no more dropouts.", "Switching between laptop and phone is seamless."],
        "neg": ["Bluetooth keeps disconnecting every few minutes.", "The right earbud drops out constantly on my commute.",
                "Pairing is a nightmare, I have to reset them daily.", "Connection cuts out whenever my phone is in my pocket.",
                "Constant audio dropouts make them unusable."],
    },
    "comfort_fit": {
        "pos": ["Super comfortable, I forget I'm wearing them.", "The fit is snug and they never fall out during runs.",
                "Ear tips are soft and comfortable for hours."],
        "neg": ["They hurt my ears after an hour.", "Keeps falling out of my ears when I walk.", "The fit is awkward and uncomfortable."],
    },
    "noise_cancellation": {
        "pos": ["Noise cancellation blocks out the subway completely.", "ANC is genuinely impressive on flights.",
                "Transparency mode sounds natural."],
        "neg": ["Noise cancelling barely does anything.", "ANC creates a weird pressure and hiss.", "Noise cancellation is weak compared to rivals."],
    },
    "app_software": {
        "pos": ["The companion app is clean and the EQ settings are useful.", "Firmware updates install smoothly through the app."],
        "neg": ["The app crashes every time I open the EQ settings.", "Since the latest app update it crashes on launch.",
                "The companion app keeps crashing and forgets my settings.", "App v3 is buggy and freezes my phone."],
    },
    "build_quality": {
        "pos": ["Build quality feels premium and sturdy.", "The case is solid and feels durable."],
        "neg": ["The charging case hinge broke after a month.", "Case lid is flimsy and snapped off.",
                "Cheap plastic build, one bud already cracked.", "The hinge on the case feels loose and broken already."],
    },
    "price_value": {
        "pos": ["Great value for the money.", "At this price it's an absolute steal.", "Worth every penny."],
        "neg": ["Way too expensive for what you get.", "Overpriced compared to the competition.", "Not worth the money at all."],
    },
    "customer_support": {
        "pos": ["Customer service replaced my unit quickly.", "Support was helpful and the warranty claim was easy."],
        "neg": ["Customer support never answered my ticket.", "The warranty replacement took six weeks and three emails.",
                "Support agents were rude and refused a refund.", "Customer service is the worst I have dealt with."],
    },
    "call_quality": {
        "pos": ["Mic quality is clear, people hear me fine on calls.", "Call quality is great even outside."],
        "neg": ["People say I sound muffled on calls.", "The microphone picks up all the wind noise.", "Call quality is poor, nobody can hear me."],
    },
}

OPENERS = ["Bought these a few weeks ago.", "Mixed feelings.", "", "", "Upgraded from my old pair.", "Using them daily for work.", "", "Second pair I've owned."]
CLOSERS = ["", "", "Would recommend.", "Returning them.", "Overall okay.", "Hope they fix it.", "", "Love them!"]
SOURCES = [("retailer", .6), ("forum", .25), ("tech_blog", .15)]
NON_ENGLISH = ["Muy buenos auriculares, el sonido es excelente y la batería dura mucho.",
               "Très bon produit mais la batterie se vide trop vite."]


def _pick(rng: random.Random, weighted: list[tuple[str, float]]) -> str:
    r, acc = rng.random(), 0.0
    for v, w in weighted:
        acc += w
        if r <= acc:
            return v
    return weighted[-1][0]


def _noisify(rng: random.Random, text: str) -> str:
    r = rng.random()
    if r < .05:
        text = f"<p>{text}</p><br/>"
    elif r < .09:
        text += " More details: https://example.com/my-review"
    elif r < .14:
        text += rng.choice([" 😡", " 👍👍", " 🎧❤️", " 😭"])
    elif r < .18:
        text = text.replace("battery", "BATTERY").replace("app", "APP")
    elif r < .21:
        text = "  " + text.replace(" ", "  ", 2) + "   "
    return text


def generate(seed: int = 42) -> list[Review]:
    rng = random.Random(seed)
    out: list[Review] = []
    for pi, period in enumerate(PERIODS):
        y, m = map(int, period.split("-"))
        start = date(y, m, 1)
        for product, n in VOLUME.items():
            n_period = n + rng.randint(-10, 10)
            for _ in range(n_period):
                sentences, score, labels = [], 0.0, {}
                for aspect, plan in SCENARIO[product].items():
                    mention_p, neg_p = plan[pi]
                    if rng.random() < mention_p:
                        pol = "neg" if rng.random() < neg_p else "pos"
                        # after the firmware fix, positive connectivity phrasing references the update
                        bank = PHRASES[aspect][pol]
                        sentences.append(rng.choice(bank))
                        score += -1 if pol == "neg" else 1
                        labels[aspect] = pol
                if not sentences:
                    aspect = rng.choice(list(SCENARIO[product]))
                    sentences.append(rng.choice(PHRASES[aspect]["pos"]))
                    score, labels = 1, {aspect: "pos"}
                rng.shuffle(sentences)
                text = " ".join(filter(None, [rng.choice(OPENERS), *sentences, rng.choice(CLOSERS)]))
                rating = max(1, min(5, round(3 + score * 0.9 + rng.gauss(0, .6))))
                d = start + timedelta(days=rng.randint(0, 27))
                rev = Review(product=product, text=_noisify(rng, text), rating=float(rating), review_date=d.isoformat(),
                             source=_pick(rng, SOURCES), source_url=f"synthetic://{product.lower().replace(' ', '-')}/{period}",
                             author=f"user{rng.randint(1000, 99999)}", title="", is_synthetic=True)
                rev.__dict__["_gold_aspects"] = labels  # kept out of to_dict; used for evaluation export
                out.append(rev)
            # noise records the cleaning stage must remove
            if out:
                out.append(Review(**{k: v for k, v in out[-1].to_dict().items() if k != "review_id"}))  # exact duplicate
                out[-1].review_id = out[-2].review_id
            out.append(Review(product=product, text="ok", rating=3.0, review_date=start.isoformat(), source="retailer", is_synthetic=True))
            out.append(Review(product=product, text=rng.choice(NON_ENGLISH), rating=4.0, review_date=start.isoformat(),
                              source="retailer", is_synthetic=True))
    return out


def gold_labels(reviews: list[Review]) -> list[dict]:
    """Aspect/polarity labels the generator used, for evaluating the NLP stage."""
    rows = []
    for r in reviews:
        labels = r.__dict__.get("_gold_aspects")
        if labels:
            rows.append({"review_id": r.review_id, "product": r.product, "gold_aspects": labels,
                         "gold_label": "negative" if (r.rating or 3) <= 2 else "positive" if (r.rating or 3) >= 4 else "neutral"})
    return rows


# Ground truth for evaluating the trend classifier. Each value is the set of
# acceptable statuses for (product, period, aspect).
EXPECTED_TRENDS_BY_PERIOD = {
    ("AuraBuds Pro", "2026-08"): {"battery_life": {"baseline"}, "connectivity": {"baseline"}, "sound_quality": {"strength"}},
    ("AuraBuds Pro", "2026-09"): {"battery_life": {"persistent"}, "connectivity": {"persistent", "worsening"}},
    ("AuraBuds Pro", "2026-10"): {"battery_life": {"persistent"}, "connectivity": {"improving"},
                                   "app_software": {"emerging"}},
    ("AuraBuds Pro", "2026-11"): {"battery_life": {"persistent"}, "connectivity": {"resolved"},
                                   "app_software": {"persistent", "worsening"}, "build_quality": {"emerging"},
                                   "sound_quality": {"strength"}, "comfort_fit": {"strength"}},
    ("SonicPods X", "2026-11"): {"customer_support": {"persistent"}, "noise_cancellation": {"strength"}},
    ("VibeBeats Air", "2026-11"): {"build_quality": {"persistent"}, "price_value": {"strength"}},
}
