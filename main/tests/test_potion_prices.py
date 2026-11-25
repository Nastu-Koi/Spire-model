"""Potion prices read from a table a fit wrote (`main.learn.potion_prices`): the features of a
state, the linear prices and their smoothing, their files, and what the fights' cost says of them."""

import json

import numpy as np
import pytest

from main.learn import costs
from main.learn.fight_groups import describe as describe_prices
from main.learn.potion_prices import (
    Design, LinearPrices, Smoothed, digest, features, fight_features, from_json, load, to_json)

DECK = dict(cards=20, attacks=8, skills=9, powers=2, curses=1, statuses=0, upgraded=4)


def state(act=1, hp=60, max_hp=80, potions=("POTION.FIRE_POTION",), capacity=3, floor=5, deck=DECK, relics=3):
    return dict(act=act, floor=floor, act_floors=17, hp=hp, max_hp=max_hp, potions=list(potions), capacity=capacity,
                deck=dict(deck), relics=relics)


def fight(potions=("POTION.FIRE_POTION",), *, act=1, kind="normal", hp=60, entry=None, **changes):
    return dict(dict(kind=kind, act=act, floor=5, second_boss=False, ascension=0, character="Silent",
                     entry_hp=hp, entry_max_hp=80, exit_hp=hp - 10, exit_max_hp=80, last_hp=hp - 10, last_max_hp=80,
                     potions_used=list(potions), died=False,
                     entry_state=state(act, hp) if entry is None else entry), **changes)


def test_the_features_of_a_state():
    found = features(state(act=2, hp=60, potions=("POTION.A", "POTION.B", "POTION.C")), "Regent", 4)
    assert (found["act"], found["full"], found["held"], found["floors_left"], found["ascension"]) == (2, True, 3, 12, 4)
    assert (found["hp_missing_2"], found["hp_missing_1"], found["hp_missing_3"]) == (0.25, 0.0, 0.0)
    assert (found["cards"], found["attacks"], found["curses"], found["upgraded"], found["relics"]) == (20, 8, 1, 4, 3)
    assert features(state(capacity=None), "Regent", 0)["full"] is False
    with pytest.raises(ValueError, match="entry state"):
        fight_features(fight(entry={}))


def linear():
    """Prices of 5 HP in the first act with room in the belt, 2 HP a standard deviation of HP
    missing, 3 more for the high tier."""
    rows = [dict(features(state(hp=hp), "Silent", 0), potion="POTION.FIRE_POTION") for hp in (40, 60, 80)]
    design = Design.of(rows)
    beta = np.zeros(len(design.columns))
    beta[design.columns.index("base_1_room")] = 5.0
    beta[design.columns.index("hp_missing_1")] = 2.0
    beta[design.columns.index("tier_high")] = 3.0
    return LinearPrices(design, tuple(beta))


def test_linear_prices_price_a_fight_by_its_entry_state_and_come_back_from_their_file():
    prices = linear()
    standardized = ((0.25 - prices.design.means["hp_missing_1"]) / prices.design.scales["hp_missing_1"])
    assert prices.price("POTION.FIRE_POTION", fight(hp=60)) == pytest.approx(5.0 + 2.0 * standardized)
    assert prices.price("POTION.SWIFT_POTION", fight(hp=60)) == pytest.approx(8.0 + 2.0 * standardized)
    # The run's last fight and the free potions as the fixed prices.
    assert prices.price("POTION.FIRE_POTION", fight(act=3, kind="boss")) == 1.0
    assert prices.price("POTION.POTION_SHAPED_ROCK", fight()) == 0.0
    again = from_json(json.loads(json.dumps(to_json(prices))))
    assert again.price("POTION.SWIFT_POTION", fight(hp=60)) == pytest.approx(prices.price("POTION.SWIFT_POTION",
                                                                                         fight(hp=60)))
    assert digest(again) == digest(prices)
    # Columns of another code: refused, not misread.
    data = to_json(prices)
    data["columns"] = data["columns"][:-1]
    with pytest.raises(ValueError, match="columns"):
        from_json(data)


class Flat:
    """Prices of one value everywhere."""

    def __init__(self, value):
        self.value = value

    def price(self, potion, fight):
        return self.value


def test_a_smoothed_table_moves_a_price_halfway_and_by_at_most_its_cap():
    assert Smoothed(Flat(7.0), Flat(1.0)).price("POTION.FIRE_POTION", fight()) == pytest.approx(4.9)
    assert Smoothed(Flat(7.0), Flat(8.0)).price("POTION.FIRE_POTION", fight()) == pytest.approx(7.5)
    assert Smoothed(Flat(7.0), Flat(20.0)).price("POTION.FIRE_POTION", fight()) == pytest.approx(9.1)
    # The run's last fight and the free potions keep the previous prices.
    fixed = Smoothed(costs.FIXED, Flat(100.0))
    assert fixed.price("POTION.FIRE_POTION", fight(act=3, kind="boss")) == 1.0
    assert fixed.price("POTION.POTION_SHAPED_ROCK", fight()) == 0.0
    assert fixed.price("POTION.FIRE_POTION", fight()) == pytest.approx(9.1)


def test_a_table_loads_by_its_path_and_the_fights_cost_says_which_it_was(tmp_path):
    assert load(None) is costs.FIXED and load("fixed") is costs.FIXED
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(to_json(Smoothed(costs.FIXED, linear()))))
    table = load(path)
    assert isinstance(table, Smoothed) and isinstance(table.fitted, LinearPrices)
    assert costs.fight_return(fight(), table) != costs.fight_return(fight(), costs.FIXED)
    assert costs.fight_return(fight(()), table) == costs.fight_return(fight(()), costs.FIXED)
    # Under the death by the enemies' HP, the advantage header names the table by its digest.
    told = describe_prices(costs.ByEnemies(table))
    assert told["prices"]["kind"] == "smoothed" and told["prices"]["digest"] == digest(table)
    assert told["prices"]["fitted"]["kind"] == "linear"
    assert describe_prices(costs.ByEnemies(costs.FIXED))["prices"]["tiers"] == [7.0, 9.0, 11.0]
    with pytest.raises(ValueError, match="kind of prices"):
        from_json(dict(kind="growing"))


def test_mlp_snapshot_preserves_prices_and_fixed_special_cases(tmp_path):
    import torch
    from main.learn.potion_model import PotionMLP,MLPPrices,PriceVersions
    model=PotionMLP(['POTION.FIRE_POTION'])
    prices=MLPPrices(model,{'POTION.FIRE_POTION':10},1,{})
    restored=from_json(json.loads(json.dumps(prices.to_json())))
    assert restored.price('POTION.FIRE_POTION',fight())==pytest.approx(prices.price('POTION.FIRE_POTION',fight()))
    assert 4.9-1e-8<=restored.price('POTION.FIRE_POTION',fight())<=9.1+1e-8
    assert restored.price('POTION.FIRE_POTION',fight(act=3,kind='boss'))==1
    assert restored.price('POTION.POTION_SHAPED_ROCK',fight())==0
    assert PriceVersions(tmp_path).snapshot(0) is costs.FIXED


def test_incremental_fit_is_seed_split_and_idempotent(tmp_path):
    from main.learn.potion_model import PriceVersions,MLPPrices
    rows=[dict(seed=f'fit-{i}',potion='POTION.FIRE_POTION',features=features(state(),'Defect',9),target=1.,policy_digest='policy-a') for i in range(16)]
    versions=PriceVersions(tmp_path)
    result=versions.refresh(rows,round_number=20,policy_digest='policy-a',epochs=1)
    assert result['accepted'] and result['train']==12 and result['held']==4
    again=PriceVersions(tmp_path)
    assert again.version==1
    assert again.refresh(rows,round_number=20,policy_digest='policy-a',epochs=1)==result
    rows2=[dict(row,policy_digest='policy-b') for row in rows]
    result2=again.refresh(rows2,round_number=40,policy_digest='policy-b',epochs=1)
    assert result2['accepted'] and again.version==2
    assert (tmp_path/'version-0001'/'prices.json').exists()
    assert again.refresh([],round_number=60,policy_digest='policy-b')['accepted'] is False
    assert PriceVersions(tmp_path).version==2


def test_opportunity_prices_apply_direct_prediction_with_version_fallback():
    import torch
    from main.learn.potion_model import FORMAT_V1, MLPPrices, PotionMLP

    potion = "POTION.FIRE_POTION"
    other = "POTION.SWIFT_POTION"
    first = PotionMLP([potion, other], signed=True)
    second = PotionMLP([potion, other], signed=True)
    with torch.no_grad():
        for layer in first.layers:
            if hasattr(layer, "weight"):
                layer.weight.zero_()
                layer.bias.zero_()
        for layer in second.layers:
            if hasattr(layer, "weight"):
                layer.weight.zero_()
                layer.bias.zero_()
        # Base tier prior is 7.0: residual +2 -> 9.0, residual -9 -> clamped to 0.0.
        first.layers[-1].bias.fill_(2.0)
        second.layers[-1].bias.fill_(-9.0)
    previous = MLPPrices(first, {potion: 4, other: 1}, 1, {})
    fitted = MLPPrices(second, {potion: 1, other: 1}, 2, {}, previous)
    restored = from_json(json.loads(json.dumps(fitted.to_json())))
    # `potion` had >= 4 samples in `previous`, so `fitted` falls back to `previous` (7 + 2 = 9).
    assert restored.price(potion, fight()) == pytest.approx(9.0)
    assert restored.price(potion, fight(act=3, kind="boss")) == 0.0
    # `other` (high tier prior = 11.0) had < 4 samples in both, so v2 uses current shared context curve (11 - 9 = 2).
    assert restored.price(other, fight()) == pytest.approx(2.0)
    restored.counts[potion] = 4
    assert restored.price(potion, fight()) == 0.0

    # Legacy v1 format continues to load and evaluate identically.
    legacy_model = PotionMLP([potion], signed=True, residual=False)
    with torch.no_grad():
        legacy_model.layers[-1].weight.zero_()
        legacy_model.layers[-1].bias.fill_(3.5)
    legacy = MLPPrices(legacy_model, {potion: 4}, 1, {})
    assert legacy.to_json()["kind"] == FORMAT_V1
    assert from_json(json.loads(json.dumps(legacy.to_json()))).price(potion, fight()) == pytest.approx(3.5)


def test_opportunity_training_resumes_after_held_rejection(tmp_path):
    import hashlib
    import math
    import torch
    from main.env.seeds import split_group
    from main.learn.potion_model import PriceVersions

    seeds = [f"opportunity-{i}" for i in range(16)]
    ordered = sorted(seeds, key=lambda s: hashlib.sha256(("potion-held:" + split_group(s)).encode()).hexdigest())
    potion = "POTION.FIRE_POTION"
    fixed = costs.OPPORTUNITY_FIXED.tiers[costs.tier(potion)]
    rows = [dict(seed=s, potion=potion, features=features(state(), "Defect", 9),
                 target=fixed if i < 4 else fixed + 10, policy_digest="a")
            for i, s in enumerate(ordered)]
    first = PriceVersions(tmp_path, opportunity=True)
    report = first.refresh(rows, round_number=0, policy_digest="a", epochs=1)
    assert not report["accepted"] and first.version == 0
    assert report["optimizer_steps"] == 1 and report["continued_from_round"] is None

    again = PriceVersions(tmp_path, opportunity=True)
    rows = [dict(row, policy_digest="b") for row in rows]
    second = again.refresh(rows, round_number=1, policy_digest="b", epochs=1)
    assert second["continued_from_round"] == 0 and second["optimizer_steps"] == 2
    assert math.isfinite(second["held_huber"])
    state2 = torch.load(tmp_path / "fit-state-0001.pt", weights_only=True)
    assert any(v["exp_avg"].abs().max() > 0 for v in state2["optimizer"]["state"].values())
    assert again.refresh(rows, round_number=1, policy_digest="b", epochs=1) == second


def test_cross_act_potion_prefix_and_derived_branch_refresh(tmp_path):
    from pathlib import Path
    from main.env.protocol import ProtocolError, execution_command
    from main.play.groups import read_save
    from main.play.potion_points import PointEngine, branch_saves, read_point, write_gz

    class Engine:
        def frame(self):
            act = min(2, self.index + 1)
            player = dict(entity_type="player", act=act, floor=0)
            potion = dict(entity_type="potion", content_id="POTION.FIRE_POTION",
                          ref="belt", owner_ref="player", slot=0)
            events = {1: [dict(type="encounter_started", encounter="one", kind="normal", act=2)],
                      2: [dict(type="encounter_completed", result="victory")]}
            return dict(boundary="decision", routing=dict(decision_id=str(self.index), state_version=self.index),
                        public=dict(phase="combat" if self.index == 1 else "map",
                                    entities=[player, potion] if self.index < 4 else [player]),
                        legal=dict(candidates=[dict(candidate_ref="next", verb="PROCEED"),
                                               dict(candidate_ref="discard", verb="DISCARD_POTION",
                                                    source_refs=["belt"])]), events=events.get(self.index, []))

        def reset(self, *_):
            self.index = 0
            return self.frame()

        def send(self, command):
            assert command["cmd"] == "execute_candidate"
            self.index += 1
            return self.frame()

    engine = PointEngine(Engine(), tmp_path, None)
    frame = engine.reset("Defect", "abc", 9)
    for _ in range(3):
        frame = engine.send(execution_command(frame, "next"))
    path = next(tmp_path.glob("*.json.gz"))
    point = read_point(path, with_replay=True)
    assert point["anchor"] == "start" and point["refs"] == ["next"] * 2
    saved = branch_saves([point], tmp_path / "branches")
    keep = saved[0]["path"]
    write_gz(Path(keep), {"at": "act", "save": {"stale": True}})
    branch_saves([point], tmp_path / "branches")
    kept = engine.resume(read_save(keep)["save"])
    assert kept["public"]["entities"][1]["content_id"] == "POTION.FIRE_POTION"
    assert engine.inner.index == 2
    engine.resume(read_save(saved[1]["path"])["save"])
    assert engine.inner.index == 3
    damaged = read_save(keep)["save"]
    damaged["potion_point_replay"]["key"] = "another decision"
    with pytest.raises(ProtocolError, match="another decision"):
        engine.resume(damaged)
