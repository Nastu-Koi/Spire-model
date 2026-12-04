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


def test_rtxpro6000_a9_v8_profile_and_new_knobs():
    cfg = TrainConfig.from_profile("configs/rtxpro6000-a9-v8.json")
    assert cfg.optimizer == "adamw"
    assert cfg.ppo_step_size == 16384
    assert cfg.outside_pg_scale == pytest.approx(2.5)
    assert cfg.other_temperature == pytest.approx(1.0)
    assert cfg.critic_backbone_grad_scale == pytest.approx(1.0)
    assert cfg.outside_value_backbone_grad_scale == pytest.approx(0.0)
    assert cfg.advantage_clip == pytest.approx(3.0)
    assert cfg.ema_decay == pytest.approx(0.995)
    with pytest.raises(ValueError):
        TrainConfig(outside_value_backbone_grad_scale=-0.1)
    with pytest.raises(ValueError):
        TrainConfig(advantage_clip=0.0)


def test_outside_value_backbone_detach_keeps_combat_and_aux_backbone_grads():
    from main.network.config import ModelConfig
    from main.network.model import PolicyNetwork
    from main.network.policy import prepare_replay
    from main.tests.test_encoding import build, duel, map_frame

    f_c = {**duel("enemy:0"), "routing": {"episode_id": "c", "decision_id": 1}}
    f_m = {**map_frame(), "routing": {"episode_id": "m", "decision_id": 2}}
    _, vocab = build([f_c, f_m])
    mcfg = ModelConfig(
        architecture_version=7,
        hidden_size=32,
        num_heads=4,
        layers=2,
        ffn_size=64,
        local_size=16,
        local_heads=2,
        local_layers=1,
        vocabulary_size=vocab.capacity,
        field_size=vocab.fields.capacity,
        relation_size=vocab.relations.capacity,
        backend="reference",
        asymmetric_value=True,
        outside_win_probability=True,
        split_phase_heads=True,
    )
    model = PolicyNetwork(mcfg)
    # ValueHead and aux_combat zero-initialize their output linear layer; fill non-zero so
    # gradient flow (or detachment) to the shared backbone is genuinely exercised.
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for head in (model.value_head.outside, model.value_head.combat, model.value_head.aux_combat):
            for module in head.modules():
                if isinstance(module, torch.nn.Linear):
                    module.weight.normal_(0.0, 0.1, generator=gen)
    s_c = [{"frame": f_c, "candidate_ref": f_c["legal"]["candidates"][0]["candidate_ref"]}]
    s_m = [{"frame": f_m, "candidate_ref": f_m["legal"]["candidates"][0]["candidate_ref"]}]

    # Control: with outside_backbone_grad_scale=1.0, outside value DOES flow gradients into backbone.
    rep_out = prepare_replay(vocab, [s_m])
    model.zero_grad(set_to_none=True)
    _, _, val_out_ctrl = model.replay(rep_out, with_values=True, critic_backbone_grad_scale=1.0, outside_backbone_grad_scale=1.0)
    ((val_out_ctrl - 0.5).square().sum()).backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.blocks.parameters())

    # Outside-only replay with outside_backbone_grad_scale=0.0: value_head.outside gets grads, backbone gets ZERO!
    model.zero_grad(set_to_none=True)
    _, _, val_out = model.replay(rep_out, with_values=True, critic_backbone_grad_scale=1.0, outside_backbone_grad_scale=0.0)
    ((val_out - 0.5).square().sum()).backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.value_head.outside.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0 for p in model.blocks.parameters())

    # Combat replay with outside_backbone_grad_scale=0.0: backbone STILL gets non-zero grads from combat value + aux!
    rep_cbt = prepare_replay(vocab, [s_c])
    model.zero_grad(set_to_none=True)
    _, _, val_cbt, aux_cbt = model.replay(
        rep_cbt, with_values=True, with_aux=True, critic_backbone_grad_scale=1.0, outside_backbone_grad_scale=0.0,
    )
    ((val_cbt - 0.5).square().sum() + (aux_cbt - 0.5).square().sum()).backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.blocks.parameters())


def test_clipped_advantage_clip_clamps_extremes():
    class FakeModel:
        device = torch.device("cpu")
        config = SimpleNamespace(asymmetric_value=True)

        def replay(self, prepared, **kwargs):
            lp = torch.tensor([-0.5, -0.5], dtype=torch.float32)
            ent = torch.tensor([0.0, 0.0], dtype=torch.float32)
            acc = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
            val = torch.tensor([0.5, 0.5], dtype=torch.float32)
            return lp, ent, acc, val

    micro = [
        SimpleNamespace(source="two_chain", fight=True, temperature=1.0, old_log_prob=-0.5, advantage=-6.0, value_target=0.5, aux_target=None),
        SimpleNamespace(source="two_chain", fight=True, temperature=1.0, old_log_prob=-0.5, advantage=5.0, value_target=0.5, aux_target=None),
    ]
    learner = SimpleNamespace(
        model=FakeModel(),
        config=TrainConfig(precision="no", combat_entropy=0.0, outside_entropy=0.0, advantage_clip=3.0),
    )
    obj = Clipped(reference=None, clip=0.2, kl=0.0, joint=True)
    loss, _, _ = obj(learner, SimpleNamespace(to=lambda device: None), micro)
    assert loss.tolist() == pytest.approx([3.0, -3.0])


def test_practice_choose_starts_balances_characters_when_pool_is_skewed():
    # Skewed pool: Regent has 160 rows, Necrobinder only has 20 rows -> both must get balanced quota!
    rows = [
        dict(run_id=f"reg-{i}", fight=i, character="Regent", seed=f"sr-{i}", act=2, kind="boss",
             second_boss=False, encounter="boss", died=(i % 2 == 0), public_value=0.0, path=f"pr-{i}")
        for i in range(160)
    ] + [
        dict(run_id=f"nec-{i}", fight=i, character="Necrobinder", seed=f"sn-{i}", act=2, kind="boss",
             second_boss=False, encounter="boss", died=(i % 2 == 0), public_value=0.0, path=f"pn-{i}")
        for i in range(20)
    ]
    chosen = choose_starts(rows, 100, "char-balance-test", dense_mode=False)
    nec_hits = sum(r["character"] == "Necrobinder" for r in chosen)
    reg_hits = sum(r["character"] == "Regent" for r in chosen)
    assert nec_hits == 50 and reg_hits == 50


def test_practice_calibrate_stratifies_by_character_act_kind():
    from main.learn.practice import calibrate

    # Same public_value distribution, but Ironclad wins 90% and Necrobinder wins 50%:
    # character-stratified calibration must keep their calibrated p_win distinct.
    rows = [
        dict(character="Ironclad", act=2, kind="boss", public_value=float(i) / 20.0, died=(i < 2))
        for i in range(20)
    ] + [
        dict(character="Necrobinder", act=2, kind="boss", public_value=float(i) / 20.0, died=(i < 10))
        for i in range(20)
    ]
    calibrate(rows)
    iro_mean = sum(r["p_win"] for r in rows if r["character"] == "Ironclad") / 20.0
    nec_mean = sum(r["p_win"] for r in rows if r["character"] == "Necrobinder") / 20.0
    assert iro_mean > 0.80
    assert 0.40 < nec_mean < 0.60


def test_phase_critic_v2_ignores_rooms_uses_public_query_and_outside_cross_attn():
    from main.network.config import ModelConfig
    from main.network.critic import pack_private
    from main.network.model import PolicyNetwork
    from main.network.policy import prepare_replay
    from main.tests.test_encoding import build, duel, map_frame

    f_c = {**duel("enemy:0"), "routing": {"episode_id": "c", "decision_id": 1}}
    f_m = {**map_frame(), "routing": {"episode_id": "m", "decision_id": 2}}
    _, vocab = build([f_c, f_m])
    mcfg = ModelConfig(
        architecture_version=7,
        hidden_size=32,
        num_heads=4,
        layers=2,
        ffn_size=64,
        local_size=16,
        local_heads=2,
        local_layers=1,
        vocabulary_size=vocab.capacity,
        field_size=vocab.fields.capacity,
        relation_size=vocab.relations.capacity,
        backend="reference",
        asymmetric_value=True,
        outside_win_probability=True,
        split_phase_heads=True,
        critic_version=2,
    )
    model = PolicyNetwork(mcfg)
    model.eval()
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for module in model.value_head.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.normal_(0.0, 0.1, generator=gen)

    # 1. Combat v2: changing future room tokens must change V_combat by EXACTLY 0.0,
    #    while changing draw/selected_move tokens DOES change V_combat.
    state = torch.randn(2, 32, generator=gen)
    pub = torch.randn(2, 6, 32, generator=gen)
    pub_valid = torch.ones(2, 6, dtype=torch.bool)
    in_cbt = torch.tensor([True, True])
    priv_a = pack_private([
        {"privileged": [
            {"kind": "draw", "symbol": "CARD.STRIKE_IRONCLAD", "order": 0, "act": 0},
            {"kind": "boss", "symbol": "ENCOUNTER.A", "order": 0, "act": 1},
            {"kind": "normal", "symbol": "ENCOUNTER.B", "order": 0, "act": 2},
        ]},
        {"privileged": [
            {"kind": "draw", "symbol": "CARD.STRIKE_IRONCLAD", "order": 0, "act": 0},
            {"kind": "boss", "symbol": "ENCOUNTER.C", "order": 0, "act": 1},
            {"kind": "event", "symbol": "EVENT.D", "order": 1, "act": 2},
        ]},
    ])
    priv_draw_diff = pack_private([
        {"privileged": [{"kind": "draw", "symbol": "CARD.BASH", "order": 0, "act": 0}]},
        {"privileged": [{"kind": "draw", "symbol": "CARD.DEFEND_IRONCLAD", "order": 0, "act": 0}]},
    ])
    v_rooms = model.value_from_state(state[:1].expand(2, -1), in_cbt, priv_a, public=pub[:1].expand(2, -1, -1), public_valid=pub_valid)
    torch.testing.assert_close(v_rooms[0], v_rooms[1], atol=1e-6, rtol=0)
    v_draw = model.value_from_state(state[:1].expand(2, -1), in_cbt, priv_draw_diff, public=pub[:1].expand(2, -1, -1), public_valid=pub_valid)
    assert not torch.allclose(v_draw[0], v_draw[1], atol=1e-5)

    # 2. private=None on combat STILL cross-attends to public tokens (combat_queries active).
    pub_mod = pub.clone()
    pub_mod[:, 1:, :] += 2.0
    v_np1, aux_np1 = model.value_from_state(state, in_cbt, None, public=pub, public_valid=pub_valid, with_aux=True)
    v_np2, aux_np2 = model.value_from_state(state, in_cbt, None, public=pub_mod, public_valid=pub_valid, with_aux=True)
    assert not torch.allclose(v_np1, v_np2, atol=1e-5)
    assert not torch.allclose(aux_np1, aux_np2, atol=1e-5)

    # 3. Outside v2: cross-attends to public tokens, completely ignores private tokens.
    in_out = torch.tensor([False, False])
    vo1 = model.value_from_state(state, in_out, priv_a, public=pub, public_valid=pub_valid, any_combat=False)
    vo2 = model.value_from_state(state, in_out, priv_draw_diff, public=pub, public_valid=pub_valid, any_combat=False)
    vo3 = model.value_from_state(state, in_out, None, public=pub_mod, public_valid=pub_valid, any_combat=False)
    torch.testing.assert_close(vo1, vo2, atol=1e-6, rtol=0)
    assert not torch.allclose(vo1, vo3, atol=1e-5)

    # 4. outside_backbone_grad_scale=0.0 blocks ALL backbone grads from outside_readout + outside head.
    model.train()
    s_m = [{"frame": f_m, "candidate_ref": f_m["legal"]["candidates"][0]["candidate_ref"]}]
    rep_out = prepare_replay(vocab, [s_m])
    model.zero_grad(set_to_none=True)
    _, _, val_out = model.replay(rep_out, with_values=True, critic_backbone_grad_scale=1.0, outside_backbone_grad_scale=0.0)
    ((val_out - 0.5).square().sum()).backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.value_head.outside_readout.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0 for p in model.blocks.parameters())


def test_gae_normalize_act_stratified_equalizes_act_scales():
    from statistics import fmean, pstdev
    from main.learn.gae import Target, normalize

    # Act 1 has small advantage scale (~0.2), Act 3 has 10x larger scale (~2.0) and negative mean.
    act1_rows = [Target(0.0, 0.2 * (1 if i % 2 == 0 else -1) + 0.1, 0.0, False, 1, character="Silent") for i in range(24)]
    act3_rows = [Target(0.0, 2.0 * (1 if i % 2 == 0 else -1) - 0.5, 0.0, False, 3, character="Silent") for i in range(24)]
    runs = {"r1": act1_rows, "r3": act3_rows}
    stats = normalize(runs, act_stratified=True, min_act_group=16)
    a1 = [r.advantage for r in act1_rows]
    a3 = [r.advantage for r in act3_rows]
    assert fmean(a1) == pytest.approx(0.0, abs=1e-6)
    assert fmean(a3) == pytest.approx(0.0, abs=1e-6)
    assert pstdev(a1) == pytest.approx(1.0, rel=1e-5)
    assert pstdev(a3) == pytest.approx(1.0, rel=1e-5)
    assert "run:act1" in stats["phases"]["outside"]["act_stds"]
    assert "run:act3" in stats["phases"]["outside"]["act_stds"]


def test_v9_profiles_and_practice_v2_aux_calibration():
    import json
    from pathlib import Path
    from main.network.config import ModelConfig

    for path, batch, step in (
        ("configs/rtxpro6000-a9-v9.json", 131072, 32768),
        ("configs/zhangchi-4xa100-a9-v9.json", 262144, 65536),
    ):
        raw = json.loads(Path(path).read_text())
        mcfg = ModelConfig(**raw["model"])
        tcfg = TrainConfig(**raw["training"])
        assert mcfg.critic_version == 2
        assert tcfg.optimizer == "adamw"
        assert tcfg.act_stratified_gae is True
        assert tcfg.ppo_batch_size == batch
        assert tcfg.ppo_step_size == step

    # aux_p_win calibration path lifts elite share compared to legacy public_value power-3.
    rows = [
        dict(run_id=f"b-{i}", fight=i, character="Ironclad", seed=f"sb-{i}", act=2, kind="boss",
             second_boss=False, encounter="boss", died=(i < 10), public_value=0.0, aux_p_win=float(i) / 30.0, path=f"pb-{i}")
        for i in range(30)
    ] + [
        dict(run_id=f"e-{i}", fight=i, character="Ironclad", seed=f"se-{i}", act=2, kind="elite",
             second_boss=False, encounter="elite", died=(i < 6), public_value=0.0, aux_p_win=float(i) / 40.0, path=f"pe-{i}")
        for i in range(40)
    ]
    chosen_v2 = choose_starts(rows, 200, "elite-v2-test", dense_mode=False)
    elite_v2 = sum(r["kind"] == "elite" for r in chosen_v2)
    assert elite_v2 >= 50
