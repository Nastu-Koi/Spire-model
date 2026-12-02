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
