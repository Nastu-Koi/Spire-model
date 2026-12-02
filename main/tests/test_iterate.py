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


def test_explicitly_accept_low_calibrated_ev_and_restore_head(tmp_path, monkeypatch):
    import json
    import torch
    import main.iterate as module
    from main.tests.journeys import learner

    checkpoint = tmp_path / "source"
    learner(ascension=9).save(checkpoint)
    held = tmp_path / "held"
    (held / "metadata").mkdir(parents=True)
    (held / "metadata/seeds.json").write_text(json.dumps({"Defect": ["held"]}))
    shards = SimpleNamespace(
        rows=[dict(run_id="win", outcome="win"), dict(run_id="loss", outcome="loss")],
        seeds={"train-1", "train-2"},
    )
    monkeypatch.setattr(module, "RunShards", lambda _: shards)

    def build(allow=False):
        driver = Driver(
            tmp_path / "run", Settings(checkpoint=str(checkpoint), ranked_combat=True),
            "cpu", checkpoints=tmp_path / "policies", say=lambda _: None,
            allow_low_value_ev=allow,
        )
        driver.learner = driver.load()
        driver.open_values()
        return driver

    def mock_calibration(driver, ev):
        def fit(*_):
            head = driver.values.net
            parameter = next(head.parameters())
            parameter.sum().backward()
            driver.values.head.step()
            driver.learner.model.value_steps = 1
            return {"steps": 1}

        monkeypatch.setattr(driver, "preparation_wave", lambda *_: held)
        monkeypatch.setattr(driver, "value_report", lambda *_: {"explained": ev})
        monkeypatch.setattr(driver.values, "fit", fit)

    strict = build()
    mock_calibration(strict, 0.0938)
    with pytest.raises(ProtocolError, match="EV must reach"):
        strict.prepare_value()
    assert not (strict.policy / "initial").exists()

    continued = build(allow=True)
    mock_calibration(continued, None)
    with pytest.raises(ProtocolError, match="EV must reach"):
        continued.prepare_value()
    mock_calibration(continued, 0.0938)
    gate = continued.prepare_value()
    assert not gate["passed"] and gate["continued_with_low_ev"]
    assert gate["explained"] == 0.0938

    resumed = build()
    assert resumed.prepare_value() == gate
    assert resumed.values.steps == 1 and resumed.values.head.state
    for before, after in zip(continued.values.net.parameters(), resumed.values.net.parameters(), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("ranked", [False, True])
def test_joint_round_and_restart_publish_value_state_once(tmp_path, ranked):
    import json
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
        seeds={"Defect": ["held"]},
    )
    checkpoint = tmp_path / "source"
    source.save(checkpoint)
    dev = tmp_path / "dev.json"
    dev.write_text(json.dumps({"Defect": ["dev-1", "dev-2"]}))
    settings = Settings(
        checkpoint=str(checkpoint),
        runs_per_character=2,
        characters=["Defect"],
        workers=1,
        processes=1,
        fight_groups=1,
        ascensions=[9, 9],
        archive_every=1,
        ranked_combat=ranked,
        dev_seeds=str(dev) if ranked else None,
        price_pairs=4,
        eval_every=1 if ranked else 20,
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
    if ranked:
        assert set(state["preflight"]) == {"value", "baseline", "prices"}
        row = state["iterations"]["0"]
        assert row["fight_advantages"]["objective"] == "rank-midrank-v2"
        assert "gae_mean_by_character" in row["advantages"]
        for wave, count in row["update"]["collected_macros"].items():
            assert row["update"]["waves"][wave]["samples"] == count
        paired = json.loads((tmp_path / "run/eval/round-0000/paired.json").read_text())
        assert paired["paired"]["by_character"]["Defect"]["win"]["pairs"] == 2
    current, manifest = Learner.load(tmp_path / "policies/current", "cpu")
    if ranked:
        assert current.model.config.split_phase_heads is True
    assert (
        manifest["progress"]["completed_value_iteration"] == 0
        and current.model.value_steps > 0
    )
    before = policy_digest(current.model)
    steps = current.model.value_steps
    assert build().run(1)["iterations"]["0"]["complete"]
    after, _ = Learner.load(tmp_path / "policies/current", "cpu")
    assert policy_digest(after.model) == before and after.model.value_steps == steps


def test_split_phase_heads_clones_with_zero_drift_and_routes_gradients():
    import copy
    import torch
    from main.tests.journeys import Journey, learner
    from main.play.rollout import RolloutRunner
    from main.network.policy import prepare_replay
    from main.data.shards import samples

    source = learner()
    runner = RolloutRunner(source.model, source.vocabulary, ascension=source.config.ascension)
    run = runner.run(Journey(), "Defect", "phase-split", sample=False)
    items = samples([run])
    assert any(item.fight for item in items) and any(not item.fight for item in items)

    base = source.model.eval()
    cloned = copy.deepcopy(base).enable_phase_heads().eval()

    prepared = prepare_replay(source.vocabulary, [item.macro["steps"] for item in items])
    with torch.no_grad():
        lp_base, ent_base = base.replay(prepared)
        lp_cloned, ent_cloned = cloned.replay(prepared)
    torch.testing.assert_close(lp_cloned, lp_base, rtol=0, atol=0)
    torch.testing.assert_close(ent_cloned, ent_base, rtol=0, atol=0)

    # Outside-only batch runs only outside_query/outside_key (combat head untouched, grad is None).
    outside_steps = [item.macro["steps"] for item in items if not item.fight]
    outside_prep = prepare_replay(source.vocabulary, outside_steps)
    assert outside_prep.batch.phase_mode == "outside"
    cloned.zero_grad(set_to_none=True)
    cloned.replay(outside_prep)[0].sum().backward()
    assert cloned.outside_query.weight.grad is not None and cloned.outside_query.weight.grad.abs().max() > 0
    assert cloned.query.weight.grad is None

    # Combat-only batch runs only combat query/key (outside head untouched, grad is None).
    combat_steps = [item.macro["steps"] for item in items if item.fight]
    combat_prep = prepare_replay(source.vocabulary, combat_steps)
    assert combat_prep.batch.phase_mode == "combat"
    cloned.zero_grad(set_to_none=True)
    cloned.replay(combat_prep)[0].sum().backward()
    assert cloned.query.weight.grad is not None and cloned.query.weight.grad.abs().max() > 0
    assert cloned.outside_query.weight.grad is None

    # Wire pack/unpack preserves mixed in_combat routing identically to eager choose.
    from main.network.policy import prepare_decisions
    from main.play import wire

    frames = [outside_steps[0][0]["frame"], combat_steps[0][0]["frame"]]
    obs_eager, dec_eager = prepare_decisions(source.vocabulary, frames, tensors=True)
    obs_wire, dec_wire = prepare_decisions(source.vocabulary, frames, tensors=False)
    sent = wire.Sent(0)
    tables = wire.tables(cloned, 1)
    unpacked, _ = wire.unpack([wire.pack(dec_wire, obs_wire, sent)], tables)
    assert unpacked.batch.phase_mode == "mixed"
    # Mutate outside head so combat vs outside divergence is tested end-to-end across wire.
    with torch.no_grad():
        cloned.outside_query.weight.mul_(-1.0)
        eager_out = cloned.choose(dec_eager, sample=False, distributions=True)
        wire_out = cloned.choose(unpacked, sample=False, distributions=True)
    torch.testing.assert_close(wire_out[3], eager_out[3], rtol=1e-5, atol=1e-5)

    # The host keeps the combat flags, so a pass's values need not ask the device whether
    # any of their rows is in combat; told so, the critic gives the same values.
    assert unpacked.batch.host_in_combat.tolist() == [False, True]
    rows = torch.tensor([0, 1])
    with torch.no_grad():
        asked = cloned.choose(unpacked, sample=False, value_rows=rows)[-1]
        told = cloned.choose(unpacked, sample=False, value_rows=rows, value_any_combat=True)[-1]
        outside = cloned.choose(unpacked, sample=False, value_rows=rows[:1], value_any_combat=False)[-1]
    assert torch.equal(told, asked)
    torch.testing.assert_close(outside, asked[:1])
