"""Joint v6 scheduling, natural macro shares, and current-policy value gate."""

from types import SimpleNamespace
from pathlib import Path
import pytest
from main.iterate import Settings, JOINT, DROP_UNIFORM, Driver
from main.learn.coverage import counts
from main.learn.value import gae, explained
from main.env.protocol import ProtocolError


def test_joint_defaults_have_both_reward_channels_and_no_pretraining():
    s = Settings(checkpoint="none")
    assert s.joint and s.warmup == 0 and s.fight_gradient and s.lam == 1
    assert s.phase_weights == "even" and not DROP_UNIFORM
    assert s.characters == ["Defect"] and s.runs_per_character == 960
    assert [s.turn(i) for i in range(25)] == [JOINT] * 25
    assert s.fight_group_shares == {"normal": 2, "elite": 4, "boss": 5}
    assert s.fight_group_sizes() == {"normal": 8, "elite": 8, "boss": 16}
    with pytest.raises(ValueError):
        Settings(checkpoint="none", joint=False)


def test_real_counts_include_frameless_fights_and_macro_credit():
    segments = [
        SimpleNamespace(
            decisions=[SimpleNamespace(fight=False), SimpleNamespace(fight=True)],
            frameless=7,
        ),
        SimpleNamespace(decisions=[SimpleNamespace(fight=False)], frameless=2),
    ]
    assert counts(segments) == {"outside": 2, "fights": 10}
    assert gae([0.1, -0.2, 0.3], 1, 1) == pytest.approx([0.9, 1.2, 0.7])
    import math

    assert math.isnan(explained([1, 1], [0, 0]))


def test_rl_gate_is_checked_before_any_engine_is_created(tmp_path):
    from main.tests.journeys import learner
    from main.network.checkpoint import save_checkpoint

    source = learner()
    checkpoint = tmp_path / "source"
    source.save(checkpoint)
    calls = []

    def forbidden():
        calls.append(True)
        raise AssertionError("engine should not start")

    driver = Driver(
        tmp_path / "run",
        Settings(checkpoint=str(checkpoint), workers=1),
        "cpu",
        checkpoints=tmp_path / "policies",
        engine=forbidden,
        say=lambda _: None,
    )
    with pytest.raises(ProtocolError, match="student held-out"):
        driver.run(1)
    assert not calls


def test_joint_round_and_restart_publish_value_state_once(tmp_path):
    from main.tests.journeys import learner, Journey
    from main.play.rollout import policy_digest
    from main.learn.trainer import Learner

    source = learner(ascension=9)
    source.checkpoint_metadata["value_gate"] = dict(
        student=True,
        passed=True,
        explained=0.2,
        ascension=9,
        policy_digest=policy_digest(source.model),
    )
    checkpoint = tmp_path / "source"
    source.save(checkpoint)
    settings = Settings(
        checkpoint=str(checkpoint),
        runs_per_character=2,
        characters=["Defect"],
        workers=1,
        processes=1,
        fight_groups=1,
        ascensions=[9, 9],
        archive_every=1,
    )

    def build():
        return Driver(
            tmp_path / "run",
            settings,
            "cpu",
            checkpoints=tmp_path / "policies",
            engine=Journey,
            say=lambda _: None,
        )

    state = build().run(1)
    assert state["iterations"]["0"]["complete"]
    current, manifest = Learner.load(tmp_path / "policies/current", "cpu")
    assert (
        manifest["progress"]["completed_value_iteration"] == 0
        and current.model.value_steps > 0
    )
    before = policy_digest(current.model)
    steps = current.model.value_steps
    assert build().run(1)["iterations"]["0"]["complete"]
    after, _ = Learner.load(tmp_path / "policies/current", "cpu")
    assert policy_digest(after.model) == before and after.model.value_steps == steps
