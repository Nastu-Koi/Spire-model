"""The training's rounds: their turns, the advantages and the death's price, and whole runs of
pretraining, outside and fight rounds, or of joint rounds, on synthetic engines that go on from
where they stopped."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import main.iterate
from main.env.protocol import CHARACTERS
from main.env.seeds import round_seeds
from main.iterate import (
    FIGHT_KL, FIGHTS, JOINT, OUTSIDE, PRETRAIN, PRICES, Driver, Settings, bias_budget, prices_digest)
from main.learn import costs, potion_prices
from main.learn.value import gae, run_pretrain
from main.network.config import ModelConfig
from main.play.groups import groups_summary
from main.tests import journeys
from main.tests.journeys import Journey


def test_rounds_take_turns_after_the_pretraining():
    settings = Settings(checkpoint="none", warmup=2, outside_rounds=3, fight_rounds=2)
    assert [settings.turn(i) for i in range(9)] == [PRETRAIN] * 2 + [OUTSIDE] * 3 + [FIGHTS] * 2 + [OUTSIDE] * 2
    # The last outside round of a turn records the entries its turn of fights picks from.
    assert [settings.entries_round(i) for i in range(12)] == [None] * 5 + [4, 4] + [None] * 3 + [9, 9]
    assert [i for i in range(12) if settings.records_entries(i)] == [4, 9]
    settings = Settings(checkpoint="none", warmup=20, outside_rounds=15, fight_rounds=5)
    assert [settings.entries_round(i) for i in (174, 175, 179, 180)] == [None, 174, 174, None]
    assert settings.records_entries(174) and not settings.records_entries(173) and not settings.records_entries(179)
    # A turn's last round keeps its archive, the others' go.
    settings = Settings(checkpoint="none", warmup=2, outside_rounds=3, fight_rounds=2)
    assert [i for i in range(2, 12) if settings.keeps_archive(i)] == [4, 6, 9, 11]
    assert settings.fight_coefficient(FIGHTS) == FIGHT_KL == 0.0


def test_joint_rounds_follow_the_pretraining_each_its_own_fights():
    settings = Settings(checkpoint="none", warmup=2, outside_rounds=3, fight_rounds=2, joint=True, archive_every=3)
    assert [settings.turn(i) for i in range(7)] == [PRETRAIN] * 2 + [JOINT] * 5
    assert [settings.entries_round(i) for i in range(5)] == [None, None, 2, 3, 4]
    assert [i for i in range(7) if settings.records_entries(i)] == [2, 3, 4, 5, 6]
    assert [i for i in range(2, 12) if settings.keeps_archive(i)] == [4, 7, 10]
    # The fight decisions' KL is the outside's unless given.
    assert settings.fight_coefficient(JOINT) == settings.kl == 0.1
    assert Settings(checkpoint="none", joint=True, kl=0.2).fight_coefficient(JOINT) == 0.2
    given = Settings(checkpoint="none", joint=True, fight_kl=0.05)
    assert given.fight_coefficient(JOINT) == given.fight_coefficient(FIGHTS) == 0.05


def test_settings_refuse_what_cannot_be_run():
    for wrong in (dict(characters=[]), dict(characters=["Defect", "Defect"]), dict(warmup=0), dict(lam=1.5),
                  dict(fight_groups=0), dict(fight_group_shares={"normal": 1}), dict(fight_group_kind_size={"boss": 1}),
                  dict(clip=1.0), dict(ascensions=[9]), dict(joint=True, fight_rounds=0, fight_groups=0),
                  dict(fight_kl=-0.1), dict(archive_every=0),
                  # Fight decisions without their gradient are held by a KL, in joint rounds only.
                  dict(fight_gradient=False), dict(joint=True, fight_gradient=False, fight_kl=0.0),
                  dict(joint=True, fight_gradient=False, kl=0.0), dict(phase_weights="uniform")):
        with pytest.raises(ValueError):
            Settings(checkpoint="none", **wrong)
    assert Settings(checkpoint="none", joint=True, fight_gradient=False, kl=0.0, fight_kl=1.0).fight_kl == 1.0
    assert Settings(checkpoint="none", fight_rounds=0, fight_groups=0).fight_rounds == 0


def test_gae_runs_back_from_the_outcome():
    assert gae([0.5], 1.0, 0.9) == [0.5]
    # λ = 1: the return less the value, whatever the values after it.
    assert gae([0.2, -0.3, 0.7], -1.0, 1.0) == pytest.approx([-1.2, -0.7, -1.7])
    # λ = 0: one step's temporal difference.
    assert gae([0.2, -0.3, 0.7], -1.0, 0.0) == pytest.approx([-0.5, 1.0, -1.7])
    assert gae([0.2, -0.3, 0.7], -1.0, 0.5) == pytest.approx([-0.5 + 0.5 * 0.15, 1.0 - 0.85, -1.7])


def test_a_death_is_priced_by_the_enemies_hp_left():
    record = dict(kind="elite", act=1, second_boss=False, ascension=9, entry_hp=40, entry_max_hp=70, exit_hp=0,
                  exit_max_hp=70, last_hp=5, last_max_hp=70, potions_used=[], died=True, growth={},
                  relic_counters=None, enemy_hp=0, enemy_peak=100)
    assert costs.cost(record, PRICES).total == 40 + costs.DEATH_NEAR
    assert costs.cost(dict(record, enemy_hp=100), PRICES).total == 40 + costs.DEATH_FAR
    assert costs.cost(dict(record, enemy_hp=32), PRICES).total == 40 + 100
    # A record that does not know its enemies, and the fixed prices, keep the flat price.
    assert costs.cost(dict(record, enemy_peak=None), PRICES).total == 40 + costs.DEATH
    assert costs.cost(record, costs.FIXED).total == 40 + costs.DEATH
    # A fight lived through costs its HP and potions alike either way.
    alive = dict(record, died=False, exit_hp=30, potions_used=["POTION.BLOCK_POTION"])
    assert costs.cost(alive, PRICES) == costs.cost(alive, costs.FIXED)


def test_a_larger_network_samples_in_smaller_passes():
    assert bias_budget(ModelConfig(layers=24, num_heads=4)) == pytest.approx(1.2e8)
    assert bias_budget(ModelConfig(layers=32, num_heads=16, hidden_size=1024)) == pytest.approx(1.2e8 * 96 / 512)


@pytest.fixture
def world(tmp_path, monkeypatch):
    # The synthetic rounds' groups are so small that leaving the uniform ones out would leave nothing.
    monkeypatch.setattr(main.iterate, "DROP_UNIFORM", False)
    return SimpleNamespace(root=tmp_path, output=tmp_path / "runs/train", checkpoints=tmp_path / "checkpoints/train",
                           checkpoint=journeys.checkpoint(tmp_path / "policy"))


def chain():
    """Runs of two acts of six rooms, each with fights."""
    return Journey(4, 2, rooms=6, acts=2)


def settings(world, **changes):
    return Settings(**{**dict(checkpoint=str(world.checkpoint), runs_per_character=1, seed_root="test", workers=2,
                              warmup=2, outside_rounds=1, fight_rounds=1, fight_groups=3, fight_group_size=2,
                              fight_group_kind_size={}), **changes})


def driver(world, **changes):
    return Driver(world.output, settings(world, **changes), checkpoints=world.checkpoints, engine=chain,
                  say=lambda _: None)


def read(path):
    return json.loads(Path(path).read_text())


def run_pretrain_rounds(world, **changes):
    """The two pretraining rounds and the value network's pretraining on them."""
    driver(world, **changes).run(2)
    report = run_pretrain(world.output, world.checkpoints, str(world.checkpoint), None, rounds=2, wave="run",
                          held_out=1, check_every=1, passes=1, patience=1, gate=-9, margin=-9, say=lambda _: None)
    assert report["passed"]


def test_pretraining_outside_and_fight_rounds_run_and_go_on_from_where_they_stopped(world):
    # The pretraining's rounds: whole runs of the start policy, nothing learned.
    state = driver(world).run(2)
    assert [state["iterations"][str(i)]["settings"]["turn"] for i in range(2)] == [PRETRAIN] * 2
    assert not (world.checkpoints / "current").exists()
    first = state["iterations"]["0"]["sample"]
    assert first["games"] == len(CHARACTERS) and set(first["channels"]) == {"policy"}
    # Without the value network the outside rounds do not start.
    with pytest.raises(Exception, match="value-pretrain"):
        driver(world).run(3)
    report = run_pretrain(world.output, world.checkpoints, str(world.checkpoint), None, rounds=2, wave="run",
                          held_out=1, check_every=1, passes=1, patience=1, gate=-9, margin=-9, say=lambda _: None)
    assert report["passed"] and (world.checkpoints / "value/current.pt").is_file()
    assert (world.checkpoints / "value/pretrained.pt").is_file() and (world.output / "value-pretrain.json").is_file()

    # Round 2 is outside and records its fights' entries; round 3 plays fight groups from them.
    state = driver(world).run(4)
    outside, fights = state["iterations"]["2"], state["iterations"]["3"]
    assert outside["settings"]["turn"] == OUTSIDE and outside["sample"]["fight_entries"]
    assert outside["advantages"]["decisions"] > 0 and outside["update"]["reference_recorded"]
    assert outside["value"]["steps"] > 0 and outside["complete"]
    assert fights["settings"]["turn"] == FIGHTS and fights["sample"]["entries_from"] == "round-2"
    assert fights["sample"]["fight_groups"]["segments"] > 0 and fights["fight_update"]["decisions"] > 0
    assert fights["fight_advantages"]["reward_to_go"]
    # The policy is the fight round's, archived under fights/; the outside round's archive stays as
    # its turn's last: an evaluation reads a turn's last policy.
    assert read(world.checkpoints / "current/manifest.json")["progress"]["iteration"] == 3
    assert (world.checkpoints / "fights/iteration-0003").is_dir()
    assert (world.checkpoints / "iteration-0002").is_dir()
    # The cleanup leaves the summaries, not the shards.
    for number in (2, 3):
        assert groups_summary(world.output / f"groups/round-{number}") is not None
    assert not (world.output / "groups/round-2/run/accepted").exists()
    history = [json.loads(line) for line in (world.output / "history.jsonl").read_text().splitlines()]
    assert [entry["metrics"]["turn"] for entry in history] == [PRETRAIN, PRETRAIN, OUTSIDE, FIGHTS]

    # Done rounds are not played again.
    sampled = (world.output / "groups/round-2/summary.json").stat().st_mtime_ns
    again = driver(world).run(4)
    assert again["iterations"]["3"] == state["iterations"]["3"]
    assert (world.output / "groups/round-2/summary.json").stat().st_mtime_ns == sampled


def test_a_round_avoids_the_seeds_kept_apart(world, tmp_path):
    kept = round_seeds("test", 0, 1)["Ironclad"][0]
    apart = tmp_path / "apart.json"
    apart.write_text(json.dumps({"Ironclad": [kept]}))
    state = driver(world, exclude_seeds=[str(apart)]).run(1)
    played = read(world.output / "seeds/iteration-0000.json")
    assert kept not in played["Ironclad"] and state["iterations"]["0"]["complete"]


def test_joint_rounds_learn_the_outside_and_the_fights_in_one_update_and_go_on_from_where_they_stopped(
        world, monkeypatch):
    run_pretrain_rounds(world, joint=True)
    # Rounds 2 and 3: whole runs, fight groups of their own fights, one update of both waves.
    state = driver(world, joint=True, archive_every=2).run(4)
    for number in (2, 3):
        joint = state["iterations"][str(number)]
        assert joint["settings"]["turn"] == JOINT and joint["sample"]["fight_entries"]
        assert joint["fight_sample"]["segments"] > 0 and joint["fight_advantages"]["decisions"] > 0
        assert joint["advantages"]["decisions"] > 0 and joint["value"]["steps"] > 0 and joint["complete"]
        update = joint["update"]
        assert set(update["waves"]) == {"run", "fight-groups"} and update["reference_recorded"]
        assert all(wave["samples"] > 0 for wave in update["waves"].values())
        assert update["kl"] == {"run": 0.1, "fight-groups": 0.1} and update["unrun"] == 0
        assert set(update["seen"]["sources"]) == {"run", "fight-groups"}
        assert update["decisions"] == joint["advantages"]["decisions"] + joint["fight_advantages"]["decisions"]
        assert not (world.output / f"groups/round-{number}/fight-groups/accepted").exists()
    assert groups_summary(world.output / "groups/round-2")["fight_groups"]["written"] > 0
    # Every second joint round's archive stays (round 3), the latest until the next cleanup; none under fights/.
    assert not (world.checkpoints / "iteration-0002").exists() and (world.checkpoints / "iteration-0003").is_dir()
    assert not (world.checkpoints / "fights").exists()
    history = [json.loads(line) for line in (world.output / "history.jsonl").read_text().splitlines()]
    assert [entry["metrics"]["turn"] for entry in history] == [PRETRAIN, PRETRAIN, JOINT, JOINT]
    assert {"fight_kl", "fight_clip_fraction", "fight_between_share", "kl"} <= set(history[-1]["metrics"])

    # Cut off after round 4's update was recorded: it goes on with the value network's pass.
    def cut(*_):
        raise RuntimeError("cut")
    with monkeypatch.context() as patched:
        patched.setattr(Driver, "fit_value", cut)
        with pytest.raises(RuntimeError, match="cut"):
            driver(world, joint=True, archive_every=2).run(5)
    begun = read(world.output / "state.json")["iterations"]["4"]
    assert "update" in begun and "value" not in begun
    # A round begun as joint is finished as one.
    with pytest.raises(ValueError, match="begun as a joint round"):
        driver(world).run(5)
    state = driver(world, joint=True, archive_every=2).run(5)
    assert state["iterations"]["4"]["update"] == begun["update"] and state["iterations"]["4"]["complete"]
    assert read(world.checkpoints / "current/manifest.json")["progress"]["iteration"] == 4

    # The rounds after it cost their fights at a price table: the round's fights' digest says which.
    table = world.output.parent / "prices.json"
    cheaper = costs.Prices(tiers=(1.0, 1.0, 1.0))
    table.write_text(json.dumps(potion_prices.to_json(potion_prices.Smoothed(costs.FIXED, cheaper))))
    driver(world, joint=True, archive_every=2, potion_prices=str(table)).run(6)
    history = [json.loads(line) for line in (world.output / "history.jsonl").read_text().splitlines()]
    assert [entry["round"] for entry in history[-2:]] == [4, 5]
    priced = prices_digest(costs.ByEnemies(potion_prices.load(table)))
    assert history[-1]["metrics"]["fight_prices"] == priced != history[-2]["metrics"]["fight_prices"]
    assert history[-2]["metrics"]["fight_prices"] == prices_digest(PRICES)


def test_a_round_of_another_kind_starts_without_the_last_kinds_momentum(world, monkeypatch):
    """Muon's momentum outlives the round that made it: carried into a round of another kind it
    moves the decisions that round does not train. An update that follows one of another kind,
    and a run's first, starts with the buffers cleared; one that follows its own kind keeps them."""
    # A start policy trained with Muon, its buffers holding the gradients of whatever trained it.
    policy = journeys.learner(optimizer="muon_adamw")
    for parameter in policy.model.parameters():
        parameter.grad = torch.randn_like(parameter)
    policy.optimizer.step()
    policy.optimizer.zero_grad()
    random.seed(0)
    world.checkpoint = world.root / "muon"
    policy.save(world.checkpoint)
    changes = dict(outside_rounds=2, fight_rounds=1)
    run_pretrain_rounds(world, **changes)
    carried, update = [], main.iterate.grpo.group_update

    def watched(learner, *arguments, **options):
        buffers = [state["momentum_buffer"] for state in learner.optimizer.optimizer.muon.state.values()]
        carried.append(max(float(buffer.abs().max()) for buffer in buffers))
        return update(learner, *arguments, **options)

    monkeypatch.setattr(main.iterate.grpo, "group_update", watched)
    # Every round by a driver of its own: what a round carries is what the policy was saved with.
    for rounds in range(3, 8):
        state = driver(world, **changes).run(rounds)
    turns = [state["iterations"][str(i)]["settings"]["turn"] for i in range(2, 7)]
    assert turns == [OUTSIDE, OUTSIDE, FIGHTS, OUTSIDE, OUTSIDE]
    assert [value > 0 for value in carried] == [False, True, False, False, True]
    updates = [state["iterations"][str(i)].get("update") or state["iterations"][str(i)]["fight_update"]
               for i in range(2, 7)]
    cleared = [found["momentum_cleared"] for found in updates]
    assert cleared[1] == cleared[4] == 0 and cleared[0] == cleared[2] == cleared[3] > 0


def test_a_joint_round_can_hold_its_fight_decisions_without_learning_from_them(world, monkeypatch):
    """Without the fight decisions' gradient a joint round's fight groups are frames to hold: every
    decision of every group, the uniform ones' too, at an advantage of 0, and the update runs them
    all for their KL to the distributions they were drawn from."""
    monkeypatch.setattr(main.iterate, "DROP_UNIFORM", True)
    changes = dict(joint=True, fight_gradient=False, fight_kl=0.5)
    run_pretrain_rounds(world, **changes)
    joint = driver(world, **changes).run(3)["iterations"]["2"]
    priced, update = joint["fight_advantages"], joint["update"]
    assert priced["held"] is True and priced["dropped"] is None and "reward_to_go" not in priced
    assert priced["decisions"] == joint["fight_sample"]["decisions"] > 0
    assert priced["advantage"]["min"] == priced["advantage"]["max"] == 0 and priced["return_mean"] is not None
    fights = update["waves"]["fight-groups"]
    assert fights["samples"] > 0 and fights["zero_share"] == 1 and fights["advantage_abs"] == 0
    assert update["kl"] == {"run": 0.1, "fight-groups": 0.5} and update["unrun"] == 0
    # Their loss is the KL's alone: not negative, and nothing clipped.
    seen = update["seen"]["sources"]["fight-groups"]
    assert update["losses"]["fight-groups"] >= 0 and seen["clip_fraction"] == 0 and seen["samples"] == fights["samples"]
    assert update["waves"]["run"]["zero_share"] < 1


def test_the_rounds_updates_weigh_every_decision_alike_when_told(world):
    """`phase_weights` reaches the outside round's update and the fight round's, and their records."""
    assert Settings(checkpoint="none").phase_weights == "group"
    changes = dict(phase_weights="even")
    run_pretrain_rounds(world, **changes)
    state = driver(world, **changes).run(4)
    assert state["iterations"]["2"]["update"]["phase_weights"] == "even"
    assert state["iterations"]["3"]["fight_update"]["phase_weights"] == "even"

