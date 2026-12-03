import threading
import time

import pytest
import torch

from main.async_ppo import (
    AsyncBus,
    _build_child_command,
    _reload_actor_weights,
    parse_gpu_list,
    required_done_round,
)
from main.cli import main as cli_main
from main.env.dist import SINGLE


def test_parse_gpu_list_and_required_done_round():
    assert parse_gpu_list("4, 5,6") == ["4", "5", "6"]
    assert parse_gpu_list("0") == ["0"]
    with pytest.raises(ValueError):
        parse_gpu_list(" , ")

    # Fresh run (last=0), max_lag=1:
    # R1 and R2 can run immediately; R3 waits for R1; R4 waits for R2.
    assert required_done_round(1, 0, 1) is None
    assert required_done_round(2, 0, 1) is None
    assert required_done_round(3, 0, 1) == 1
    assert required_done_round(4, 0, 1) == 2

    # Resumed run (last=51), max_lag=1:
    assert required_done_round(52, 51, 1) is None
    assert required_done_round(53, 51, 1) is None
    assert required_done_round(54, 51, 1) == 52

    # max_lag=2:
    assert required_done_round(3, 0, 2) is None
    assert required_done_round(4, 0, 2) == 1


def test_async_bus_weights_publish_retention_and_inplace_reload(tmp_path):
    bus = AsyncBus(tmp_path / "ipc")
    learner_model = torch.nn.Linear(4, 2)
    actor_model = torch.nn.Linear(4, 2)
    orig_ptr = actor_model.weight.data_ptr()

    # Publish 3 versions; only latest 2 snapshots are retained.
    for v in (1, 2, 3):
        with torch.no_grad():
            learner_model.weight.fill_(float(v))
            learner_model.bias.fill_(float(v) * 0.5)
        bus.publish_weights(learner_model, policy_version=v * 11, round_num=v, keep=2)
        time.sleep(0.01)

    snaps = list(bus.weights_dir.glob("v*.pt"))
    assert len(snaps) == 2
    latest = bus.latest_weights()
    assert latest["policy_version"] == 33 and latest["round"] == 3

    new_ver, new_round = _reload_actor_weights(actor_model, current_version=0, bus=bus, device="cpu", dist_ctx=SINGLE)
    assert new_ver == 33 and new_round == 3
    assert actor_model.weight.data_ptr() == orig_ptr  # In-place copy preserves CUDA Graph tensor pointers.
    assert torch.allclose(actor_model.weight, torch.full_like(actor_model.weight, 3.0))
    assert torch.allclose(actor_model.bias, torch.full_like(actor_model.bias, 1.5))

    # Re-checking at same version is a no-op.
    same_ver, same_round = _reload_actor_weights(actor_model, current_version=33, bus=bus, device="cpu", dist_ctx=SINGLE)
    assert same_ver == 33 and same_round == -1


def test_async_bus_bounded_lag_and_stop_propagation(tmp_path):
    bus = AsyncBus(tmp_path / "ipc")
    bus.write_bootstrap({"last_round": 0})
    assert bus.wait_bootstrap()["last_round"] == 0

    events = []

    def fake_actor():
        for r in (1, 2, 3):
            req = required_done_round(r, 0, max_lag=1)
            if req is not None:
                bus.wait_done(req, poll=0.01)
            events.append(("actor_start", r))
            time.sleep(0.02)
            bus.publish_ready(r, {"round": r})
            events.append(("actor_ready", r))

    def fake_learner():
        for r in (1, 2, 3):
            info, _ = bus.wait_ready(r, poll=0.01)
            assert info["round"] == r
            events.append(("learner_start", r))
            time.sleep(0.05)
            bus.publish_done(r, {"round": r})
            events.append(("learner_done", r))

    ta = threading.Thread(target=fake_actor)
    tl = threading.Thread(target=fake_learner)
    ta.start()
    tl.start()
    ta.join(timeout=5)
    tl.join(timeout=5)
    assert not ta.is_alive() and not tl.is_alive()

    # R2 starts before R1 finishes training (overlap!), while R3 cannot start until R1 is done (strict lag=1!).
    assert events.index(("actor_start", 2)) < events.index(("learner_done", 1))
    assert events.index(("learner_done", 1)) < events.index(("actor_start", 3))

    # Stop signal unblocks waiters cleanly.
    bus2 = AsyncBus(tmp_path / "ipc2")
    bus2.request_stop("boom")
    with pytest.raises(RuntimeError, match="Async training stopped"):
        bus2.wait_ready(1, poll=0.01)


def test_build_child_command_and_cli_validation():
    cmd1 = _build_child_command(["7"], ["--device", "cuda", "iterate"], 29500)
    assert "torch.distributed.run" not in cmd1
    assert cmd1[-3:] == ["--device", "cuda", "iterate"]

    cmd3 = _build_child_command(["4", "5", "6"], ["--device", "cuda", "iterate"], 29501)
    assert "torch.distributed.run" in cmd3
    assert "--nproc_per_node=3" in cmd3
    assert "--master_port=29501" in cmd3

    rc = cli_main([
        "iterate",
        "--output", "/tmp/unused",
        "--checkpoint", "/tmp/unused",
        "--seed-root", "x",
        "--iterations", "1",
        "--async-actor-gpus", "0",
    ])
    assert rc == 1
