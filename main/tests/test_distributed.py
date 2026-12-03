import copy
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from main.data.shards import Sample
from main.env.dist import DistContext, destroy_distributed
from main.learn.clipped import Clipped
from main.learn.trainer import Learner
from main.network.config import ModelConfig, TrainConfig
from main.network.model import PolicyNetwork
from main.network.policy import prepare_replay
from main.tests.test_encoding import build, duel, map_frame


def _make_sample(run_id, index, frame, *, fight, advantage, value_target, aux_target, weight):
    frame = {**frame, "routing": {"episode_id": run_id, "decision_id": index}}
    cand = frame["legal"]["candidates"][0]["candidate_ref"]
    macro = {"steps": [{"frame": frame, "candidate_ref": cand}]}
    return Sample(
        run_id=run_id,
        index=index,
        character="Ironclad",
        phase=frame["public"]["phase"],
        branches=1,
        ascension=9,
        macro=macro,
        source="two_chain",
        weight=weight,
        fight=fight,
        temperature=1.0,
        old_log_prob=-0.7,
        advantage=advantage,
        value_target=value_target,
        aux_target=aux_target,
    )


def _build_fixture(asymmetric=False):
    torch.manual_seed(17)
    combat_a = duel("enemy:0")
    combat_b = duel("enemy:1")
    outside_a = map_frame()
    outside_b = map_frame()
    model_base, vocab = build([combat_a, combat_b, outside_a, outside_b])
    # Ensure v7 asymmetric value + split_phase_heads so combat/outside/aux paths are all exercised.
    mcfg = replace(model_base.config, asymmetric_value=True, split_phase_heads=True)
    torch.manual_seed(23)
    model = PolicyNetwork(mcfg)
    if asymmetric:
        # Rank 0: combat only (with aux_target); Rank 1: outside only (no aux_target).
        batch0 = [
            _make_sample("r0", 0, combat_a, fight=True, advantage=0.6, value_target=0.8, aux_target=(1.0, 0.2), weight=0.25),
            _make_sample("r0", 1, combat_b, fight=True, advantage=-0.4, value_target=0.2, aux_target=(0.0, -0.3), weight=0.25),
        ]
        batch1 = [
            _make_sample("r1", 0, outside_a, fight=False, advantage=0.5, value_target=1.1, aux_target=None, weight=0.25),
            _make_sample("r1", 1, outside_b, fight=False, advantage=-0.7, value_target=0.4, aux_target=None, weight=0.25),
        ]
    else:
        batch0 = [
            _make_sample("r0", 0, combat_a, fight=True, advantage=0.8, value_target=0.9, aux_target=(1.0, 0.1), weight=0.25),
            _make_sample("r0", 1, outside_a, fight=False, advantage=-0.3, value_target=0.5, aux_target=None, weight=0.25),
        ]
        batch1 = [
            _make_sample("r1", 0, combat_b, fight=True, advantage=-0.5, value_target=0.3, aux_target=(0.0, -0.2), weight=0.25),
            _make_sample("r1", 1, outside_b, fight=False, advantage=0.4, value_target=0.7, aux_target=None, weight=0.25),
        ]
    prepared0 = [(batch0, prepare_replay(vocab, [s.macro["steps"] for s in batch0]))]
    prepared1 = [(batch1, prepare_replay(vocab, [s.macro["steps"] for s in batch1]))]
    return model.state_dict(), mcfg, vocab, [prepared0, prepared1]


def _dist_worker(rank, world_size, store_path, out_dir, state_dict, mcfg, vocab, batches, optimizer_name):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29501")
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        ctx = DistContext(rank=rank, world_size=world_size, local_rank=rank, device=torch.device("cpu"))
        model = PolicyNetwork(mcfg)
        model.load_state_dict(copy.deepcopy(state_dict))
        tcfg = TrainConfig(
            optimizer=optimizer_name,
            precision="no",
            logical_batch_size=2,
            microbatch_size=2,
            compile_model=False,
            max_grad_norm=2.5,
            ema_decay=0.9,
        )
        learner = Learner(model, vocab, tcfg, dist_ctx=ctx)
        objective = Clipped(None, clip=0.2, kl=0.0, joint=True)
        report = learner.fit(iter([batches[rank]]), total=4, objective=objective, accumulate=1)
        summary = objective.summary()
        payload = {
            "state": {k: v.detach().cpu() for k, v in learner.model.state_dict().items()},
            "ema": {k: v.detach().cpu() for k, v in learner.model.ema.items()},
            "report": report,
            "summary": summary,
            "updates": learner.updates,
        }
        torch.save(payload, Path(out_dir) / f"rank_{rank}.pt")
    finally:
        destroy_distributed()


@pytest.mark.parametrize("optimizer_name", ["adamw", "muon_adamw"])
def test_distributed_fit_matches_single_process(optimizer_name, tmp_path):
    state_dict, mcfg, vocab, batches = _build_fixture(asymmetric=False)

    # Single-process reference: accumulate=2 over both batches (total=4).
    ref_model = PolicyNetwork(mcfg)
    ref_model.load_state_dict(copy.deepcopy(state_dict))
    ref_cfg = TrainConfig(
        optimizer=optimizer_name,
        precision="no",
        logical_batch_size=2,
        microbatch_size=2,
        compile_model=False,
        max_grad_norm=2.5,
        ema_decay=0.9,
    )
    ref_learner = Learner(ref_model, vocab, ref_cfg)
    ref_obj = Clipped(None, clip=0.2, kl=0.0, joint=True)
    ref_report = ref_learner.fit(iter(batches), total=4, objective=ref_obj, accumulate=2)
    ref_summary = ref_obj.summary()

    store_path = str(tmp_path / "filestore")
    mp.spawn(
        _dist_worker,
        args=(2, store_path, str(tmp_path), state_dict, mcfg, vocab, batches, optimizer_name),
        nprocs=2,
        join=True,
    )
    r0 = torch.load(tmp_path / "rank_0.pt", weights_only=False)
    r1 = torch.load(tmp_path / "rank_1.pt", weights_only=False)

    assert r0["updates"] == r1["updates"] == ref_learner.updates == 1
    assert r0["report"]["samples"] == ref_report["samples"] == 4
    assert r0["report"]["loss"] == pytest.approx(ref_report["loss"], abs=1e-5)

    for k, ref_v in ref_learner.model.state_dict().items():
        assert torch.equal(r0["state"][k], r1["state"][k]), f"rank drift on {k}"
        torch.testing.assert_close(r0["state"][k], ref_v, rtol=1e-5, atol=1e-5)
    for k, ref_v in ref_learner.model.ema.items():
        assert torch.equal(r0["ema"][k], r1["ema"][k]), f"EMA rank drift on {k}"
        torch.testing.assert_close(r0["ema"][k], ref_v, rtol=1e-5, atol=1e-5)

    for key in ("approx_kl", "clip_fraction", "ratio_mean", "ratio_max_positive", "ratio_max_negative"):
        assert r0["summary"][key] == pytest.approx(ref_summary[key], abs=1e-5)
    for phase in ("combat", "outside"):
        assert r0["summary"]["entropy_by_phase"][phase] == pytest.approx(ref_summary["entropy_by_phase"][phase], abs=1e-5)
        assert r0["summary"]["online_ev_by_phase"][phase] == pytest.approx(ref_summary["online_ev_by_phase"][phase], abs=1e-4)
    assert r0["summary"]["aux_combat"] == pytest.approx(ref_summary["aux_combat"], abs=1e-5)


def test_distributed_asymmetric_phases_no_deadlock(tmp_path):
    state_dict, mcfg, vocab, batches = _build_fixture(asymmetric=True)

    ref_model = PolicyNetwork(mcfg)
    ref_model.load_state_dict(copy.deepcopy(state_dict))
    ref_cfg = TrainConfig(
        optimizer="muon_adamw",
        precision="no",
        logical_batch_size=2,
        microbatch_size=2,
        compile_model=False,
        max_grad_norm=2.5,
        ema_decay=0.9,
    )
    ref_learner = Learner(ref_model, vocab, ref_cfg)
    ref_obj = Clipped(None, clip=0.2, kl=0.0, joint=True)
    ref_learner.fit(iter(batches), total=4, objective=ref_obj, accumulate=2)
    ref_summary = ref_obj.summary()

    store_path = str(tmp_path / "filestore_asym")
    mp.spawn(
        _dist_worker,
        args=(2, store_path, str(tmp_path), state_dict, mcfg, vocab, batches, "muon_adamw"),
        nprocs=2,
        join=True,
    )
    r0 = torch.load(tmp_path / "rank_0.pt", weights_only=False)
    r1 = torch.load(tmp_path / "rank_1.pt", weights_only=False)

    for k, ref_v in ref_learner.model.state_dict().items():
        assert torch.equal(r0["state"][k], r1["state"][k]), f"rank drift on {k}"
        torch.testing.assert_close(r0["state"][k], ref_v, rtol=1e-5, atol=1e-5)
    assert r0["summary"]["aux_combat"] == pytest.approx(ref_summary["aux_combat"], abs=1e-5)
    for phase in ("combat", "outside"):
        assert r0["summary"]["entropy_by_phase"][phase] == pytest.approx(ref_summary["entropy_by_phase"][phase], abs=1e-5)
