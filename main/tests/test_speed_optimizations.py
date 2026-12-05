"""Tests for GAE compact scalar summaries, fast encoding paths, and padding compaction."""

from pathlib import Path

from main.data.shards import RunShards, sample_pad_size
from main.learn import gae
from main.network.config import TrainConfig
from main.play import digests
from main.play.groups import WaveWriter
from main.play.rollout import RolloutRunner, SEGMENTS
from main.play.sampling import _handed
from main.tests.journeys import engine, learner


def test_wave_writer_writes_gae_scalars_matching_shard_decode(tmp_path):
    agent = learner(
        ppo_batch_size=4,
        ppo_step_size=4,
        ppo_epochs=1,
        logical_batch_size=4,
        microbatch_size=2,
        ema_decay=0.5,
        head_lr=1e-3,
    )
    runner = RolloutRunner(
        agent.model,
        agent.vocabulary,
        precision="no",
        version=agent.policy_version,
        max_steps=64,
        ascension=0,
        temperatures={"combat": 0.5, "other": 0.5},
        two_chain=True,
        value_boundaries=True,
        iteration=1,
    )
    wave_dir = tmp_path / "runs-000"
    writer = WaveWriter(wave_dir, async_io=False)
    try:
        for seed in ("gae-fast-1", "gae-fast-2"):
            with engine() as eng:
                run = runner.run(
                    eng,
                    "Ironclad",
                    seed=seed,
                    run_id=f"Ironclad:{seed}:runs-000-0",
                    group=f"Ironclad:{seed}:runs-000",
                    until_act=4,
                    sample=True,
                    combat_frames=True,
                    packed=True,
                )
            handed = _handed(run, SEGMENTS)
            assert writer.add(handed)
    finally:
        writer.close("runs-000", None, [], 0.1)

    scalar_file = wave_dir / digests.GAE_FILE
    assert scalar_file.is_file() and scalar_file.stat().st_size > 0
    shards = RunShards(wave_dir)
    expected_ids = [row["run_id"] for row in shards.rows]
    rv = agent.model.config.reward_version
    slow = []
    for names in shards.window_names(shards=1):
        slow.extend(gae._read_wave_shard((wave_dir, names, rv)))
    fast = gae._read_wave_scalars(wave_dir, expected_ids, rv)
    assert fast == slow

    # Removing the scalar file cleanly falls back to shard decoding (returns None).
    scalar_file.unlink()
    assert gae._read_wave_scalars(wave_dir, expected_ids, rv) is None


def test_sample_pad_size_uses_token_buckets_without_action_inflation():
    from types import SimpleNamespace

    cfg = TrainConfig(token_buckets=[64, 96, 128, 192], action_buckets=[16, 32, 64])
    # 58 tokens with 17 actions should fit in 64 (not inflated by action_pad 32 -> 73 -> 96).
    item = SimpleNamespace(_lengths=((58, 17),))
    assert sample_pad_size(item, cfg) == 64


def test_clean_frame_copy_metadata_false_and_entity_fields_share_row():
    from copy import deepcopy
    from main.encoding.fields import entity_fields, forget as forget_fields
    from main.encoding.frames import clean_frame

    with engine() as eng:
        raw = eng.reset("Ironclad", "speed-opt-clean", 0)
    c_copy = clean_frame(deepcopy(raw), copy_metadata=True)
    c_nocopy = clean_frame(deepcopy(raw), copy_metadata=False)
    assert c_nocopy == c_copy

    forget_fields()
    card_a = {"entity_type": "card", "ref": "card:1", "content_id": "CARD.STRIKE_IRONCLAD", "cost": 1, "zone": "draw_pile"}
    card_b = {"entity_type": "card", "ref": "card:2", "content_id": "CARD.STRIKE_IRONCLAD", "cost": 1, "zone": "draw_pile"}
    card_masked = dict(card_b, known_masks={"cost": False})
    row_a = entity_fields(card_a)
    row_b = entity_fields(card_b)
    row_m = entity_fields(card_masked)
    assert row_a is row_b
    assert row_m is not row_a


def test_shared_bank_harvest_and_wire_parity():
    import torch
    from main.data.obs_cache import encode_run_cache
    from main.encoding.representation import observation
    from main.network.policy import prepare_decisions
    from main.play.wire import Sent, SharedBank, pack, tables, unpack

    agent = learner(
        ppo_batch_size=4,
        ppo_step_size=4,
        ppo_epochs=1,
        logical_batch_size=4,
        microbatch_size=2,
        ema_decay=0.5,
        head_lr=1e-3,
    )
    model, vocab = agent.model, agent.vocabulary
    model.eval()
    runner = RolloutRunner(
        model, vocab, precision="no", version=agent.policy_version,
        max_steps=40, ascension=0, temperatures={"combat": 0.5, "other": 0.5},
        two_chain=True, iteration=1,
    )
    obs_by_dec = {}
    frames = []
    with engine() as eng:
        run = runner.run(
            eng, "Ironclad", seed="shared-bank-1",
            run_id="Ironclad:shared-bank-1:runs-000-0", group="g",
            until_act=2, sample=True, combat_frames=True, packed=True,
        )
    from main.env.control import is_policy_frame
    from main.play.rollout import _unpack
    for m in run["macros"]:
        for step in m.get("steps", ()):
            fr = _unpack(step["frame"])
            if is_policy_frame(fr):
                obs_by_dec[fr["routing"]["decision_id"]] = observation(fr, cleaned=True, **vocab.reading)
                if len(frames) < 4:
                    frames.append(fr)
    blob = encode_run_cache(run, obs_by_dec, vocab)
    assert blob is not None
    bank = SharedBank(max_tokens=4096, max_programs=1024, max_runs=4)
    assert bank.harvest_obs_cache(blob, vocab)
    assert len(bank.tokens) > 0

    obs_list, dec_cpu = prepare_decisions(vocab, frames, tensors=False)
    _, shared_tok, shared_prog = bank.payload()
    sent = Sent(0, shared_tokens=shared_tok, shared_programs=shared_prog)
    msg = pack(dec_cpu, obs_list, sent)
    tbl = tables(model, 1, shared_bank=bank)
    unpacked, _ = unpack([msg], tbl)
    assert len(unpacked.batch.new_token_rows) == 0

    with torch.inference_mode():
        _, dense = prepare_decisions(vocab, frames, tensors=True)
        ref = model.choose(dense, sample=False, distributions=True)
        got = model.choose(unpacked, sample=False, distributions=True)
        assert torch.equal(got[0], ref[0])
        torch.testing.assert_close(got[3], ref[3], rtol=0, atol=1e-4)


def test_cuda_mega_graph_choose_table_and_pinned_ring_safety():
    import numpy as np
    import pytest
    import torch
    from main.encoding.batch import on_device
    from main.env.protocol import execution_command
    from main.network.critic import encode_private
    from main.network.policy import prepare_decisions
    from main.play.wire import Sent, pack, tables, unpack

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Mega-Graph and pinned ring test")

    dev = torch.device("cuda")
    # 1. Verify _HostPinnedRing survives inference_mode -> no_grad -> grad transition.
    with torch.inference_mode():
        y1 = on_device(torch.arange(16), dev)
    y2 = on_device(torch.arange(16), dev)
    y3 = on_device(torch.randn(16, requires_grad=True), dev)
    assert y1.is_cuda and y2.is_cuda and y3.is_cuda and y3.requires_grad

    # 2. Verify Mega-Graph choose_table matches eager choose in FP32 and clears cleanly on train().
    agent = learner(
        ppo_batch_size=4, ppo_step_size=4, ppo_epochs=1,
        logical_batch_size=4, microbatch_size=2, ema_decay=0.5, head_lr=1e-3,
    )
    model, vocab = agent.model.to(dev), agent.vocabulary
    model.eval()
    frames = []
    with engine() as eng:
        f = eng.reset("Ironclad", "mega-graph-1", 0)
        for _ in range(12):
            frames.append(f)
            cands = f["legal"]["candidates"]
            if not cands:
                break
            f = eng.send(execution_command(f, cands[0]["candidate_ref"]))
            if f.get("terminal") or len(frames) >= 6:
                break
    obs_list, dec_cpu = prepare_decisions(vocab, frames, tensors=False)
    msg = pack(dec_cpu, obs_list, Sent(0))
    privs = [encode_private(f.get("privileged", ())) for f in frames]
    max_pr = max((len(p) for p in privs), default=0)
    priv_i32 = np.zeros((len(frames), max_pr, 4), dtype=np.int32) if max_pr else None
    if priv_i32 is not None:
        for i, p in enumerate(privs):
            if len(p):
                priv_i32[i, :len(p)] = p
    temps = np.full(len(frames), 0.85, dtype=np.float32)

    model.graphed(False)
    dec_ref, _ = unpack([msg], tables(model, 1))
    with torch.inference_mode():
        t_ref = torch.from_numpy(temps).to(dev)
        p_ref = torch.from_numpy(priv_i32).to(dev) if priv_i32 is not None else None
        vr_ref = torch.arange(len(frames), device=dev)
        c_ref = model.choose(dec_ref, sample=False, distributions=True, temperature=t_ref,
                             value_rows=vr_ref, value_private=p_ref)
        ref_tbl = torch.cat([
            c_ref[0].float().unsqueeze(1), c_ref[1].float().unsqueeze(1),
            c_ref[2].float().unsqueeze(1), c_ref[4].float().unsqueeze(1), c_ref[3].float(),
        ], dim=1)

    model.graphed(True)
    extra = {"temperatures": temps}
    if priv_i32 is not None:
        extra["private"] = priv_i32
    dec_g, _, moved = unpack([msg], tables(model, 1), extra=extra)
    with torch.inference_mode():
        for _ in range(3):
            g_tbl, sc = model.choose_table(
                dec_g, sample=False, distributions=True,
                temperature=moved["temperatures"], value_private=moved.get("private"),
                all_values=True,
            )
    assert sc == 4
    assert model._graphs.choose_replays == 2
    assert torch.equal(g_tbl[:, 0], ref_tbl[:, 0])
    torch.testing.assert_close(g_tbl[:, 1:4], ref_tbl[:, 1:4], rtol=0, atol=1e-4)
    mask_fin = torch.isfinite(ref_tbl[:, 4:])
    torch.testing.assert_close(g_tbl[:, 4:][mask_fin], ref_tbl[:, 4:][mask_fin], rtol=0, atol=1e-4)

    model.train()
    assert model._graphs is None
    assert model.encoder._graphs is None
    assert len(model._relation_weight_cache) == 0
