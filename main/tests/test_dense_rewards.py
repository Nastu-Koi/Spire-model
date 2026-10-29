"""Dense rewards of the act groups (`main.learn.dense`, ticket 38): what a step earns,
each decision's discounted return, passed back up the chain, and the advantages of a
round priced under them."""

import pytest

from main.env.protocol import CHARACTERS
from main.learn.dense import ARMS, DenseRewards
from main.learn.features import NAMES
from main.learn.groups import advantages, elite_wins, wave_advantages
from main.learn.segments import Decision, Segment, dense_returns, read_waves, returns
from main.play.groups import sample_groups
from main.play.sampling import Samplers
from main.tests.journeys import learner
from main.tests.test_groups import BOUNDARIES, engine

NONE = DenseRewards(hp=0.0, max_hp=0.0, elite=0.0, act_boss=0.0, floor=0.0, gold=(0.0, 0.0, 0.0), relic=0.0,
                    discount=1.0)


def f(x):
    return (x + 1 - (1 - x) ** 4) / 2


def state(act=1, floor=1, hp=80, max_hp=80, gold=99, relics=1):
    return (act, floor, hp, max_hp, gold, relics)


def decision(index, key, action, state_):
    return Decision(index, key, (action,), [0.0] * len(NAMES), state=state_)


def test_hp_is_a_potential_steeper_the_lower_it_is():
    rewards = ARMS["fight"]
    full, half, low = rewards.potential(state(hp=80)), rewards.potential(state(hp=40)), rewards.potential(state(hp=8))
    assert full == pytest.approx(0.3) and half == pytest.approx(0.3 * f(0.5))
    # Ten HP lost cost more near death than near full.
    assert rewards.step(state(hp=18), state(hp=8)) < rewards.step(state(hp=80), state(hp=70)) < 0
    assert rewards.step(state(hp=80), state(hp=40)) == pytest.approx(half - full)
    # Losing maximum HP at full HP never pays: the potential scales with it.
    assert rewards.step(state(hp=80, max_hp=80), state(hp=70, max_hp=70)) < 0
    assert rewards.potential(state(hp=None)) is None and rewards.step(state(hp=None), state(hp=10)) == 0.0


def test_each_term_of_a_step():
    rewards = ARMS["full"]
    same = state(floor=3)
    assert rewards.step(same, same) == 0.0
    assert rewards.step(same, state(floor=4)) == pytest.approx(0.005)
    assert rewards.step(same, state(floor=3, gold=199)) == pytest.approx(0.02)
    assert rewards.step(state(act=3, floor=3), state(act=3, floor=3, gold=199)) == pytest.approx(0.01)
    assert rewards.step(state(floor=3, gold=199), same) == 0.0  # spent gold is not counted
    assert rewards.step(same, state(floor=3, relics=3)) == pytest.approx(0.04)
    grown = rewards.step(same, state(floor=3, hp=85, max_hp=85))
    assert grown == pytest.approx(0.3 * 85 / 80 - 0.3 + 0.005 * 5)
    # A boss of the first or second act won: the act changes, a floor gone up.
    assert rewards.step(state(act=1, floor=17), state(act=2, floor=1)) == pytest.approx(0.05 + 0.005)
    # The fights' arm counts nothing outside fights.
    fights = ARMS["fight"]
    assert fights.step(same, state(floor=4, gold=500, relics=5)) == 0.0
    assert fights.step(state(act=2, floor=17), state(act=3, floor=1)) == pytest.approx(0.05)


def test_a_decisions_return_is_discounted_by_floors_and_an_elite_pays_the_path_to_it():
    rewards = DenseRewards(hp=0.0, max_hp=0.0, elite=0.02, act_boss=0.0, floor=0.0, gold=(0.001, 0.0, 0.0),
                           relic=0.0, discount=0.5)
    states = [state(floor=1), state(floor=1, gold=199), state(floor=3), state(floor=3)]
    found = rewards.returns(states, elites=[(1, 3)])
    # Decision 3 ends the run: no step after it, nothing dense (the outcome is added apart).
    assert found[3] == 0.0 and found[2] == 0.0
    # The elite on floor 3 is paid on the step out of decision 1, the last before its floor.
    assert found[1] == pytest.approx(0.25 * 0.02)
    assert found[0] == pytest.approx(0.1 + found[1])
    # What the group played on from the save earned is discounted from the cut.
    assert rewards.returns(states, state(floor=4), later=1.0)[3] == pytest.approx(0.5)
    assert NONE.returns(states) == [0.0] * 4


def test_a_reached_segment_ends_on_the_group_played_from_its_save():
    rewards = DenseRewards(hp=0.0, max_hp=0.0, elite=0.0, act_boss=0.05, floor=0.0, gold=(0.0, 0.0, 0.0),
                           relic=0.0, discount=0.9)
    start = state(act=2, floor=1)
    last = [Segment("f0:act2-0", "f0:act2", "Ironclad", "win", [decision(0, "k", "a", start)]),
            Segment("f0:act2-1", "f0:act2", "Ironclad", "loss", [decision(0, "k", "b", start)])]
    first = [Segment("f0", "g", "Ironclad", "reached", [decision(0, "j", "a", state(act=1, floor=16))]),
             Segment("f1", "g", "Ironclad", "loss", [decision(0, "j", "b", state(act=1, floor=16))])]
    table, steps = dense_returns([("act1", first), ("act2", last)], rewards, wins={"f0:act2-0": 0.1})
    assert table["f0:act2-0"] == pytest.approx(1.1) and table["f0:act2-1"] == -1.0
    # Two floors to the next act's first decision: the act boss is discounted by 0.9², the
    # outcome the group came to (mean 0.05) is not.
    assert table["f0"] == pytest.approx(0.81 * 0.05 + 0.05) and steps["f0"] == [table["f0"]]
    assert table["f1"] == -1.0
    # A later wave's dense rewards are discounted back up the chain; its outcome is not.
    gold = DenseRewards(hp=0.0, max_hp=0.0, elite=0.0, act_boss=0.0, floor=0.0, gold=(0.0, 0.001, 0.0),
                        relic=0.0, discount=0.9)
    rich = [Segment("f0:act2-0", "f0:act2", "Ironclad", "win",
                    [decision(0, "k", "a", start), decision(1, "l", "a", state(act=2, floor=1, gold=199))])]
    table, _ = dense_returns([("act1", first[:1]), ("act2", rich)], gold)
    assert table["f0:act2-0"] == pytest.approx(1.1) and table["f0"] == pytest.approx(0.81 * 0.1 + 1.0)
    # Without rewards the returns are the segments' own.
    plain, plain_steps = dense_returns([("act1", first), ("act2", last)], NONE)
    assert plain == returns([("act1", first), ("act2", last)])
    assert all(values == [plain[run_id]] * len(values) for run_id, values in plain_steps.items())


def test_after_parting_a_decision_is_measured_by_its_own_return():
    # Two segments part at once; the later decision of the first has a lower return.
    first = Segment("s0", "g", "Ironclad", "win", [decision(0, "k0", "a", None), decision(1, "k1", "b", None)])
    second = Segment("s1", "g", "Ironclad", "loss", [decision(0, "k0", "x", None), decision(1, "k2", "y", None)])
    table = {"s0": 1.0, "s1": -1.0}
    steps = {"s0": [1.0, 0.6], "s1": [-1.0, -1.0]}
    runs, _ = wave_advantages([first, second], table, ridge=1e9, steps=steps)
    mean = (1.0 + 0.6 - 1.0 - 1.0) / 4
    assert runs["s0"][0][2] == pytest.approx(1.0) and runs["s1"][0][2] == pytest.approx(-1.0)  # the tree, from k0 on
    assert runs["s0"][1][2] == pytest.approx(0.6 - mean) and runs["s1"][1][2] == pytest.approx(-1.0 - mean)
    # The same without steps is the segments' returns.
    plain, _ = wave_advantages([first, second], table, ridge=1e9)
    assert plain["s0"][1][2] == pytest.approx(1.0) and plain["s1"][1][2] == pytest.approx(-1.0)


def test_a_round_is_priced_under_dense_rewards_and_again_when_they_change(tmp_path):
    from main.tests.test_groups import greedy

    policy = learner()
    seeds = {character: [f"{character}-seed", f"{character}-other"] for character in CHARACTERS}
    directory = tmp_path / "groups"
    with Samplers(engine, policy.model, policy.vocabulary, engines=4, processes=2) as pool:
        sample_groups(pool, greedy(policy), seeds, directory, n=2, m=2, boundaries=BOUNDARIES, fight_entries=True)
    waves = ["act1", "act2", "act3"]
    segments = read_waves(directory, waves, processes=1)
    assert all(len(d.state) == 6 and type(d.state[0]) is int and type(d.state[1]) is int
               for wave in waves for s in segments[wave] for d in s.decisions)
    plain = advantages(directory, processes=1)
    full = advantages(directory, processes=1, dense="full")
    assert "rewards" not in plain["act1"]
    assert full["act1"]["rewards"] == dict(ARMS["full"].identity(), arm="full")
    assert full["act1"]["rewards"]["version"] == "dense-v2"
    assert advantages(directory, processes=1, dense="full") == full
    fights = advantages(directory, processes=1, dense="fight")
    assert fights["act1"]["rewards"]["arm"] == "fight"
    assert "rewards" not in advantages(directory, processes=1)["act1"]
    # The elites each segment lived through, from the fights' records.
    assert all(isinstance(place, tuple) and len(place) == 2
               for places in elite_wins(directory, waves).values() for place in places)
    with pytest.raises(ValueError, match="one of"):
        advantages(directory, processes=1, dense="dense")


def test_dense_rewards_need_the_fights_records(tmp_path):
    from main.tests.test_groups import greedy

    policy = learner()
    seeds = {character: [f"{character}-seed"] for character in CHARACTERS}
    directory = tmp_path / "groups"
    with Samplers(engine, policy.model, policy.vocabulary, engines=2) as pool:
        sample_groups(pool, greedy(policy), seeds, directory, n=1, m=1, boundaries=BOUNDARIES)
    with pytest.raises(ValueError, match="fight entries"):
        advantages(directory, processes=1, dense="full")
