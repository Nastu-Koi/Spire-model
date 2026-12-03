import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from main.data.index import member, read_index
from main.data.shards import RunShards
from main.env.dist import DistContext, destroy_distributed
from main.env.rewards import DENSE_REWARD_VERSION
from main.env.value_boundaries import value_target_version
from main.learn.gae import GAE_SCALARS_FILE, _partition_table, _read_wave_scalars
from main.play import digests
from main.play.fights import FILE as FIGHT_FILE, SAVES
from main.play.groups import WaveWriter, merge_rank_waves


def _fake_handed(run_id, seed, character="Ironclad"):
    run = {
        "schema": "sts2-v1",
        "run_id": run_id,
        "seed": str(seed),
        "character": character,
        "ascension": 9,
        "source": "rollout",
        "sampling": "full_distribution",
        "status": "complete",
        "victory": False,
        "outcome": "loss",
        "group": f"{character}:{seed}:runs-000",
        "contract": {"game_assembly_sha256": "abc", "fixed_ascension": 9},
        "reward_version": DENSE_REWARD_VERSION,
        "value_target_version": value_target_version(DENSE_REWARD_VERSION),
        "policy_version": 1,
        "policy_digest": "deadbeef",
        "iteration": 1,
        "macros": [
            {"act": 1, "phase": "map", "fight": None, "reward": 0.1, "sampled_value": 0.2},
            {"act": 1, "phase": "combat", "fight": 0, "reward": 0.0, "sampled_value": 0.3},
        ],
        "value_boundaries": {
            "0": {"entry": {"current_hp": 70, "max_hp": 80}, "exit_hp": 60, "died": False}
        },
    }
    raw_member = member(run)
    gae_line = gzip.compress((json.dumps({
        "run_id": run_id,
        "character": character,
        "victory": False,
        "outcome": "loss",
        "reward_version": run["reward_version"],
        "value_target_version": run["value_target_version"],
        "macros": run["macros"],
        "value_boundaries": run["value_boundaries"],
    }) + "\n").encode("utf-8"))
    digest_line = gzip.compress((json.dumps({"run_id": run_id, "decisions": []}) + "\n").encode("utf-8"))
    fight_record = {
        "fight": 0,
        "kind": "normal",
        "act": 1,
        "floor": 1,
        "encounter": "CULTIST",
        "second_boss": False,
        "from_event": False,
        "entry_hp": 70,
        "entry_max_hp": 80,
        "exit_hp": 60,
        "exit_max_hp": 80,
        "last_hp": 60,
        "last_max_hp": 80,
        "potions_used": [],
        "opening_selection": False,
        "died": False,
        "decisions": 5,
        "entry_state": {},
        "enemy_hp": 0,
        "enemy_peak": 40,
        "run_id": run_id,
        "group": run["group"],
        "character": character,
        "seed": str(seed),
        "ascension": 9,
        "save": gzip.compress(b'{"save":"ok"}'),
    }
    return {
        "run_id": run_id,
        "seed": str(seed),
        "character": character,
        "ascension": 9,
        "source": "rollout",
        "status": "complete",
        "victory": False,
        "outcome": "loss",
        "group": run["group"],
        "contract": run["contract"],
        "policy_version": 1,
        "policy_digest": "deadbeef",
        "iteration": 1,
        "distributions": True,
        "phases": {"map": 1, "combat": 1},
        "stored_steps": 2,
        "member": raw_member,
        "digest": digest_line,
        "gae_scalars": gae_line,
        "fight_records": [fight_record],
        "map_points": (),
    }


def test_merge_rank_waves_fresh_and_resume_rewrites_fight_paths(tmp_path):
    wave = tmp_path / "runs-000"
    # Seed an existing resumed run in wave.
    base = WaveWriter(wave, shard_samples=2, resume=True, fight_entries=True, async_io=False)
    base.add(_fake_handed("run-resumed", 10))
    base.close_files()

    rank_dirs = []
    for r in range(2):
        rdir = wave / f".rank-{r}"
        w = WaveWriter(rdir, shard_samples=2, resume=False, fight_entries=True, async_io=False)
        w.add(_fake_handed(f"run-r{r}-a", 100 + r * 10))
        w.add(_fake_handed(f"run-r{r}-b", 101 + r * 10))
        w.close_files()
        rank_dirs.append(rdir)

    merge_rank_waves(wave, rank_dirs)

    for rdir in rank_dirs:
        assert not rdir.exists()

    rows = read_index(wave)
    assert [r["run_id"] for r in rows] == [
        "run-resumed", "run-r0-a", "run-r0-b", "run-r1-a", "run-r1-b"
    ]
    shards = RunShards(wave)
    assert shards.macros == 10
    loaded = []
    for shard_rel in sorted({r["shard"] for r in rows}):
        with gzip.open(wave / shard_rel, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    loaded.append(json.loads(line)["run_id"])
    assert sorted(loaded) == sorted(r["run_id"] for r in rows)

    # Verify gae-scalars.jsonl.gz reads cleanly for every merged run.
    scalars = _read_wave_scalars(wave, [r["run_id"] for r in rows], DENSE_REWARD_VERSION)
    assert scalars is not None and len(scalars) == 5

    # Verify fights.jsonl paths point to wave/fights/, NOT .rank-*/fights/, and files exist.
    fight_lines = [json.loads(line) for line in (wave / FIGHT_FILE).read_text().splitlines() if line]
    assert len(fight_lines) == 5
    for row in fight_lines:
        assert ".rank-" not in row["path"]
        assert Path(row["path"]).is_file()
        assert Path(row["path"]).parent == wave / SAVES


def test_partition_table_disjoint_and_shard_local():
    rows = [
        {"root": 0, "shard": f"accepted/{s:05d}.jsonl.gz", "line": i, "run_id": f"r{s}_{i}"}
        for s in range(4)
        for i in range(2)
    ]
    data = SimpleNamespace(rows=rows)
    table = {
        (row["run_id"], idx): (0.0, 0.1)
        for row in rows
        for idx in range(4)
    }
    # 32 total keys, world_size=4, pack_size=4 -> 8 keys per rank.
    parts = _partition_table(data, table, world_size=4, pack_size=4)
    assert len(parts) == 4
    assert all(len(p) == 8 for p in parts)
    assert set().union(*parts) == set(table)
    # Each rank should only touch 1 shard!
    run_to_shard = {r["run_id"]: r["shard"] for r in rows}
    for p in parts:
        shards_used = {run_to_shard[rid] for rid, _ in p}
        assert len(shards_used) == 1

    with pytest.raises(ValueError):
        _partition_table(data, table, world_size=3, pack_size=4)
