from types import SimpleNamespace

import pytest
import torch

from main.learn.clipped import Clipped
from main.learn.practice import choose_starts
from main.network.config import TrainConfig


def test_rtxpro6000_a9_profile_loads_with_outside_pg_scale():
    cfg = TrainConfig.from_profile("configs/rtxpro6000-a9.json")
    assert cfg.ascension == 9
    assert cfg.outside_pg_scale == pytest.approx(3.0)
    assert cfg.muon_lr == pytest.approx(6e-5)
    assert cfg.other_temperature == pytest.approx(0.75)
    assert cfg.outside_entropy == pytest.approx(0.001)
    with pytest.raises(ValueError):
        TrainConfig(outside_pg_scale=0.0)


def test_clipped_joint_scales_only_outside_policy_gradient():
    class FakeModel:
        device = torch.device("cpu")
        config = SimpleNamespace(asymmetric_value=True)

        def replay(self, prepared, **kwargs):
            lp = torch.tensor([-0.5, -0.5], dtype=torch.float32)
            ent = torch.tensor([0.2, 0.2], dtype=torch.float32)
            acc = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
            val = torch.tensor([0.5, 0.5], dtype=torch.float32)
            return lp, ent, acc, val

    micro = [
        SimpleNamespace(source="two_chain", fight=True, temperature=1.0, old_log_prob=-0.5, advantage=1.0, value_target=0.5, aux_target=None),
        SimpleNamespace(source="two_chain", fight=False, temperature=1.0, old_log_prob=-0.5, advantage=1.0, value_target=0.5, aux_target=None),
    ]
    learner = SimpleNamespace(
        model=FakeModel(),
        config=TrainConfig(precision="no", combat_entropy=0.0, outside_entropy=0.0, outside_pg_scale=3.0),
    )
    obj = Clipped(reference=None, clip=0.2, kl=0.0, joint=True)
    loss, _, _ = obj(learner, SimpleNamespace(to=lambda device: None), micro)
    assert loss.tolist() == pytest.approx([-1.0, -3.0])


def test_practice_choose_starts_prioritizes_boss_and_elite_over_normal_at_equal_p_win():
    rows = []
    for kind in ("normal", "elite", "boss"):
        for i in range(60):
            rows.append(dict(
                run_id=f"{kind}-{i}", fight=i, character="Ironclad", seed=f"s-{kind}-{i}",
                act=2, kind=kind, second_boss=False, encounter=f"enc-{kind}",
                died=(i % 2 == 0), public_value=0.0, path=f"p-{kind}-{i}",
            ))
    chosen = choose_starts(rows, 300, "a9-boss-elite-boost")
    counts = {k: sum(r["kind"] == k for r in chosen) for k in ("normal", "elite", "boss")}
    assert counts["boss"] > counts["elite"] > counts["normal"]


def test_phase2_practice_stratified_calibration_focuses_on_hard_bosses():
    # 200 easy normals (1% death) + 40 A3 bosses (50% death) sharing identical public_value.
    # Old pooled calibration would drag boss p_win up to ~0.90; stratified calibration keeps boss p_win ~0.50.
    rows = [
        dict(run_id=f"norm-{i}", fight=i, character="Defect", seed=f"n-{i}", act=1, kind="normal",
             second_boss=False, encounter="easy", died=(i == 0), public_value=0.2, path=f"pn-{i}")
        for i in range(200)
    ] + [
        dict(run_id=f"boss-{i}", fight=i, character="Defect", seed=f"b-{i}", act=3, kind="boss",
             second_boss=False, encounter="boss", died=(i % 2 == 0), public_value=0.2, path=f"pb-{i}")
        for i in range(40)
    ]
    chosen = choose_starts(rows, 200, "phase2-stratified-test", dense_mode=False)
    boss_hits = sum(r["kind"] == "boss" for r in chosen)
    assert boss_hits > 170
    boss_ps = [r["p_win"] for r in chosen if r["kind"] == "boss"]
    assert 0.40 <= sum(boss_ps) / len(boss_ps) <= 0.60


def test_rtxpro6000_a9_v4_profile_and_critic_backbone_grad_scale():
    cfg = TrainConfig.from_profile("configs/rtxpro6000-a9-v4.json")
    assert cfg.ascension == 9
    assert cfg.ppo_batch_size == 65536
    assert cfg.ppo_step_size == 8192
    assert cfg.critic_lr == pytest.approx(5e-5)
    assert cfg.max_grad_norm == pytest.approx(2.5)
    assert cfg.outside_pg_scale == pytest.approx(2.0)
    assert cfg.critic_backbone_grad_scale == pytest.approx(0.0)
    with pytest.raises(ValueError):
        TrainConfig(critic_backbone_grad_scale=-0.1)
    with pytest.raises(ValueError):
        TrainConfig(critic_backbone_grad_scale=1.5)


def test_rtxpro6000_a9_v5_profile_loads():
    cfg = TrainConfig.from_profile("configs/rtxpro6000-a9-v5.json")
    assert cfg.ascension == 9
    assert cfg.combat_temperature == pytest.approx(1.0)
    assert cfg.other_temperature == pytest.approx(1.0)
    assert cfg.combat_entropy == pytest.approx(0.0003)
    assert cfg.outside_entropy == pytest.approx(0.001)
    assert cfg.outside_pg_scale == pytest.approx(1.0)
    assert cfg.ema_decay == pytest.approx(0.999)
    assert cfg.muon_lr == pytest.approx(7.5e-5)
    assert cfg.head_lr == pytest.approx(3.75e-5)
    assert cfg.backbone_lr == pytest.approx(3.75e-5)
    assert cfg.ppo_step_size == 16384
    assert cfg.critic_backbone_grad_scale == pytest.approx(1.0)


def test_rtxpro6000_a9_v6_profile_loads():
    cfg = TrainConfig.from_profile("configs/rtxpro6000-a9-v6.json")
    assert cfg.ascension == 9
    assert cfg.ppo_batch_size == 65536
    assert cfg.ppo_step_size == 8192
    assert cfg.muon_lr == pytest.approx(1e-4)
    assert cfg.head_lr == pytest.approx(6e-5)
    assert cfg.backbone_lr == pytest.approx(4e-5)
    assert cfg.critic_lr == pytest.approx(6e-5)
    assert cfg.ema_decay == pytest.approx(0.999)
    assert cfg.combat_temperature == pytest.approx(0.45)
    assert cfg.other_temperature == pytest.approx(0.75)
    assert cfg.combat_entropy == pytest.approx(0.0003)
    assert cfg.outside_entropy == pytest.approx(0.001)
    assert cfg.outside_pg_scale == pytest.approx(1.0)
    assert cfg.critic_backbone_grad_scale == pytest.approx(1.0)


def test_rtxpro6000_a9_v7_packing_and_async_collection():
    import json
    from pathlib import Path

    root = Path("configs")
    baseline = json.loads((root / "rtxpro6000-a9-v6.json").read_text())
    assert TrainConfig.from_profile(root / "rtxpro6000-a9-v6.json").async_collection is False
    assert TrainConfig().async_collection is False
    with pytest.raises(ValueError, match="async_collection"):
        TrainConfig(async_collection=1)
    baseline["training"].update(async_collection=False, logical_batch_size=2048, microbatch_size=2048,
                                token_budget=491520, pair_budget=251658240, loader_feeders=4, loader_workers=8)
    profile = root / "rtxpro6000-a9-v7.json"
    assert json.loads(profile.read_text()) == baseline
    cfg = TrainConfig.from_profile(profile)
    assert cfg.async_collection is False
    assert cfg.ppo_step_size == 4 * cfg.logical_batch_size
