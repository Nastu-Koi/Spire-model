"""Potion prices read from a table a fit wrote (docs/trials/63-fitted-potion-prices.md).

A potion used in a fight costs its price in HP (`costs.cost`). Fitted, the price was what
keeping the potion saved from where the player stood to the next act's start, measured
on pairs of greedy continuations of the same point with and without the potion. The fit
itself is gone with the repository's slimming; what is left reads the tables it wrote
(`load`), each a JSON of one kind:

- `fixed`: a `costs.Prices`, its three tiers, its last fight's and its free potions;
- `linear`: a price linear in the state a fight was entered in (`features` of its record's
  `entry_state`, with the run's character and ascension): a base price for each act with
  the belt full or not; a slope in the share of HP missing for each act; slopes in the
  floors left to the act's boss, the potions held, the ascension, the deck's counts and
  the relics (standardized as the fit found them); an offset for each character, each of
  the solver's tiers above the base (`costs.tier`) and each potion the fit named. In the
  run's last fight its `final` by tier, the free potions at 0;
- `smoothed`: the mean of a `previous` table's price and a `fitted` one's, held within
  `cap` of the previous. The run's last fight and the free potions keep the previous.

A table whose columns are not this code's (`Design.columns`) is refused: its coefficients
would be read against the wrong features.
"""

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from main.env.protocol import CHARACTERS
from main.learn import costs

ACTS = (1, 2, 3)
# The floors of each act where a state does not say (its map's rows and one).
ACT_FLOORS = (17, 16, 15)
# The slopes, by name: the share of HP missing at each act, then the rest.
SLOPES = (
    "hp_missing_1",
    "hp_missing_2",
    "hp_missing_3",
    "floors_left",
    "held",
    "ascension",
    "cards",
    "attacks",
    "skills",
    "powers",
    "upgraded",
    "curses",
    "relics",
)
TIERS = ("elevated", "high")  # the base tier is the base prices'
CAP = 0.3  # how far a smoothed table moves a price from the previous, as a share of it


def features(state, character, ascension):
    """What a price depends on, from where the player stands and what they have
    (`fights.state`) and the run's character and ascension."""
    act = state["act"]
    if act not in ACTS:
        raise ValueError(f"A state of act {act!r} has no price")
    floors = state.get("act_floors") or ACT_FLOORS[act - 1]
    potions = list(state.get("potions") or ())
    capacity = state.get("capacity")
    deck = state.get("deck") or {}
    found = dict(
        act=act,
        full=capacity is not None and len(potions) >= capacity,
        character=character,
        floors_left=max(floors - (state.get("floor") or 0), 0),
        held=len(potions),
        ascension=ascension or 0,
        cards=deck.get("cards", 0),
        attacks=deck.get("attacks", 0),
        skills=deck.get("skills", 0),
        powers=deck.get("powers", 0),
        upgraded=deck.get("upgraded", 0),
        curses=deck.get("curses", 0) + deck.get("statuses", 0),
        relics=state.get("relics", 0),
    )
    found["hp"] = state.get("hp")
    found["max_hp"] = state.get("max_hp")
    missing = 1.0 - state["hp"] / state["max_hp"] if state.get("max_hp") else 0.0
    for number in ACTS:
        found[f"hp_missing_{number}"] = missing if number == act else 0.0
    return found


def fight_features(fight):
    """`features` of the state a fight was entered in (its record's `entry_state`)."""
    state = fight.get("entry_state")
    if not state:
        raise ValueError(
            f"The fight at floor {fight.get('floor')} of {fight.get('run_id')} has no entry state: "
            "a linear price needs one"
        )
    return features(state, fight.get("character"), fight.get("ascension"))


@dataclass
class Design:
    """The columns of the linear price: the base prices, the slopes (standardized by
    `means` and `scales`), the characters, the tiers and the potions named in `potions`
    (a potion it does not name has its tier's offset)."""

    potions: tuple
    means: dict
    scales: dict

    @classmethod
    def of(cls, rows):
        """The design of `rows` (each `features` with its `potion`), its slopes standardized on them."""
        means, scales = {}, {}
        for name in SLOPES:
            values = [row[name] for row in rows]
            if name.startswith("hp_missing_"):
                # Each act's slope stands on its own act's rows: the others are zero.
                values = [row[name] for row in rows if row["act"] == int(name[-1])] or [
                    0.0
                ]
            mean = sum(values) / len(values)
            spread = math.sqrt(
                sum((value - mean) ** 2 for value in values) / len(values)
            )
            means[name], scales[name] = mean, spread if spread > 1e-9 else 1.0
        return cls(tuple(sorted({row["potion"] for row in rows})), means, scales)

    @property
    def columns(self):
        return (
            [
                f"base_{act}_{'full' if full else 'room'}"
                for act in ACTS
                for full in (False, True)
            ]
            + list(SLOPES)
            + [f"character_{c}" for c in CHARACTERS]
            + [f"tier_{t}" for t in TIERS]
            + [f"potion_{p}" for p in self.potions]
        )

    def row(self, found, potion):
        """The columns of a potion priced at `found` (`features`)."""
        values = np.zeros(len(self.columns))
        values[(found["act"] - 1) * 2 + int(found["full"])] = 1.0
        for index, name in enumerate(SLOPES):
            if name.startswith("hp_missing_") and found["act"] != int(name[-1]):
                continue  # zero in another act: not centered there
            values[6 + index] = (found[name] - self.means[name]) / self.scales[name]
        start = 6 + len(SLOPES)
        if found["character"] in CHARACTERS:
            values[start + CHARACTERS.index(found["character"])] = 1.0
        start += len(CHARACTERS)
        tier = costs.tier(potion)
        if tier:
            values[start + tier - 1] = 1.0
        start += len(TIERS)
        if potion in self.potions:
            values[start + self.potions.index(potion)] = 1.0
        return values

    def to_json(self):
        return dict(potions=list(self.potions), means=self.means, scales=self.scales)


@dataclass
class LinearPrices:
    """Prices linear in a fight's entry state (`Design`). In the run's last fight `final`
    by tier, the potions in `free` at 0."""

    design: Design
    coefficients: tuple
    final: tuple = costs.FIXED.final
    free: frozenset = costs.FIXED.free
    info: dict = field(default_factory=dict)

    def value(self, potion, found):
        """The price of `potion` at `found` (`features`), in HP."""
        return float(self.design.row(found, potion) @ np.asarray(self.coefficients))

    def price(self, potion, fight):
        if potion in self.free:
            return 0.0
        if costs.relief(fight) == costs.RUN_ENDING:
            return float(self.final[costs.tier(potion)])
        return self.value(potion, fight_features(fight))

    def to_json(self):
        return dict(
            kind="linear",
            design=self.design.to_json(),
            columns=self.design.columns,
            coefficients=list(self.coefficients),
            final=list(self.final),
            free=sorted(self.free),
            info=self.info,
        )

    def describe(self):
        return dict(
            kind="linear",
            digest=digest(self),
            columns=len(self.coefficients),
            info=self.info,
        )


@dataclass
class Smoothed:
    """The mean of `previous`'s price and `fitted`'s, held within `cap` of the previous.
    The run's last fight and the free potions keep the previous prices."""

    previous: object
    fitted: object
    cap: float = CAP

    def price(self, potion, fight):
        old = self.previous.price(potion, fight)
        if potion in costs.FIXED.free or costs.relief(fight) == costs.RUN_ENDING:
            return old
        middle = (old + self.fitted.price(potion, fight)) / 2
        return min(max(middle, old * (1 - self.cap)), old * (1 + self.cap))

    def to_json(self):
        return dict(
            kind="smoothed",
            cap=self.cap,
            previous=to_json(self.previous),
            fitted=to_json(self.fitted),
        )

    def describe(self):
        return dict(
            kind="smoothed",
            digest=digest(self),
            cap=self.cap,
            fitted=describe(self.fitted),
        )


def describe(prices):
    """What a table says of itself: a `costs.Prices`' tables, another kind's `describe()`."""
    if isinstance(prices, costs.Prices):
        return dict(
            kind="fixed",
            tiers=list(prices.tiers),
            final=list(prices.final),
            free=sorted(prices.free),
        )
    return prices.describe()


def to_json(prices):
    if isinstance(prices, costs.Prices):
        return dict(
            kind="fixed",
            tiers=list(prices.tiers),
            final=list(prices.final),
            free=sorted(prices.free),
        )
    return prices.to_json()


def from_json(data):
    kind = data.get("kind")
    if kind in ("potion-mlp-v1", "potion-mlp-v2"):
        from main.learn.potion_model import MLPPrices

        return MLPPrices.from_json(data)
    if kind == "fixed":
        return costs.Prices(
            tiers=tuple(data["tiers"]),
            final=tuple(data["final"]),
            free=frozenset(data["free"]),
        )
    if kind == "linear":
        design = Design(
            tuple(data["design"]["potions"]),
            data["design"]["means"],
            data["design"]["scales"],
        )
        if data["columns"] != design.columns:
            raise ValueError(
                "The price table's columns are not this code's: its coefficients would be misread"
            )
        return LinearPrices(
            design,
            tuple(data["coefficients"]),
            tuple(data["final"]),
            frozenset(data["free"]),
            data.get("info", {}),
        )
    if kind == "smoothed":
        return Smoothed(
            from_json(data["previous"]), from_json(data["fitted"]), data["cap"]
        )
    raise ValueError(f"Unknown kind of prices: {kind!r}")


def digest(prices):
    text = json.dumps(to_json(prices), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(spec):
    """Prices by name: None or "fixed" (`costs.FIXED`), or the path of a table."""
    if spec in (None, "fixed"):
        return costs.FIXED
    return from_json(json.loads(Path(spec).read_text(encoding="utf-8")))
