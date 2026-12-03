import numpy as np
import pytest
import torch

from main.data.obs_cache import (
    ObsCacheReader,
    ObsCacheWriter,
    decode_run_cache,
    encode_run_cache,
    merge_obs_cache,
    pack_cached_replay,
)
from main.encoding.representation import observation
from main.network.policy import prepare_replay
from main.tests.test_encoding import build, duel, map_frame


def _with_routing(frame, episode_id, decision_id, *, log_probs=None):
    from main.env.public_history import HISTORY_VERSION

    contract = {
        "fixed_ascension": 9,
        "training_ready": True,
        "adapter_version": "test-v1",
        "observation_schema": "test-obs-v1",
        "action_schema": "test-act-v1",
        "public_history_version": HISTORY_VERSION,
    }
    out = {
        **frame,
        "type": "decision_frame",
        "boundary": "decision",
        "contract": contract,
        "routing": {"episode_id": episode_id, "decision_id": decision_id, "state_version": decision_id},
    }
    cand = out["legal"]["candidates"][0]["candidate_ref"]
    step = {"frame": out, "candidate_ref": cand, "forced": len(out["legal"]["candidates"]) == 1}
    if log_probs is not None:
        step["log_probs"] = log_probs
    return step


def test_obs_cache_roundtrip_bit_exact_with_prepare_replay():
    f_c0 = duel("enemy:0")
    f_c1 = duel("enemy:1")
    f_m0 = map_frame()
    f_m1 = map_frame()
    model, vocab = build([f_c0, f_c1, f_m0, f_m1])

    s0 = _with_routing(f_c0, "r0", 1, log_probs=[-0.5] * len(f_c0["legal"]["candidates"]))
    s1 = _with_routing(f_c1, "r0", 2, log_probs=[-0.6] * len(f_c1["legal"]["candidates"]))
    s2 = _with_routing(f_m0, "r0", 3, log_probs=[-0.4] * len(f_m0["legal"]["candidates"]))
    run0 = {"run_id": "r0", "macros": [{"steps": [s0]}, {"steps": [s1]}, {"steps": [s2]}]}

    s3 = _with_routing(f_m1, "r1", 10, log_probs=[-0.3] * len(f_m1["legal"]["candidates"]))
    run1 = {"run_id": "r1", "macros": [{"steps": [s3]}]}

    obs0 = {s["frame"]["routing"]["decision_id"]: observation(s["frame"], **vocab.reading) for s in (s0, s1, s2)}
    obs1 = {s3["frame"]["routing"]["decision_id"]: observation(s3["frame"], **vocab.reading)}

    blob0 = encode_run_cache(run0, obs0, vocab)
    blob1 = encode_run_cache(run1, obs1, vocab)
    assert blob0 is not None and blob1 is not None

    c0 = decode_run_cache(blob0, vocab)
    c1 = decode_run_cache(blob1, vocab)
    assert c0 is not None and c1 is not None

    ref = prepare_replay(vocab, [run0["macros"][0]["steps"], run0["macros"][1]["steps"], run0["macros"][2]["steps"], run1["macros"][0]["steps"]], pad_to=64)
    got = pack_cached_replay([(c0, 0), (c0, 1), (c0, 2), (c1, 0)], vocab, pad_to=64)

    assert got.batch.pad == ref.batch.pad
    assert torch.equal(got.batch.lengths, ref.batch.lengths)
    assert torch.equal(got.batch.actions, ref.batch.actions)
    assert torch.equal(got.batch.relations, ref.batch.relations)
    assert torch.equal(got.batch.reference_targets, ref.batch.reference_targets)
    assert torch.equal(got.batch.reference_sources, ref.batch.reference_sources)
    assert torch.equal(got.batch.reference_roles, ref.batch.reference_roles)
    assert torch.equal(got.batch.in_combat, ref.batch.in_combat)
    assert got.batch.phase_mode == ref.batch.phase_mode
    assert torch.equal(got.masks, ref.masks)
    assert torch.equal(got.labels, ref.labels)
    assert torch.equal(got.owners, ref.owners)
    assert torch.equal(got.first, ref.first)
    assert torch.equal(got.reference, ref.reference)
    if ref.privileged is None:
        assert got.privileged is None
    else:
        assert torch.equal(got.privileged, ref.privileged)

    # End-to-end model replay parity (log_prob, entropy, accuracy, values).
    model.eval()
    with torch.no_grad():
        r_out = model.replay(ref, with_accuracy=True, with_values=True)
        g_out = model.replay(got, with_accuracy=True, with_values=True)
    for rt, gt in zip(r_out, g_out):
        torch.testing.assert_close(gt, rt, rtol=0, atol=1e-6)


def test_obs_cache_writer_reader_and_merge(tmp_path):
    f0 = duel("enemy:0")
    _, vocab = build([f0])
    step = _with_routing(f0, "r0", 1)
    run = {"run_id": "r0", "macros": [{"steps": [step]}]}
    obs = {1: observation(step["frame"], **vocab.reading)}
    blob = encode_run_cache(run, obs, vocab)

    r0_dir = tmp_path / ".rank-0"
    r1_dir = tmp_path / ".rank-1"
    w0 = ObsCacheWriter(r0_dir)
    w0.write("run-a", blob)
    w0.close()
    w1 = ObsCacheWriter(r1_dir)
    w1.write("run-b", blob)
    w1.close()

    stage = tmp_path / "merged"
    stage.mkdir()
    merge_obs_cache(stage, [r0_dir, r1_dir])

    reader = ObsCacheReader(stage)
    assert reader.has_all(["run-a", "run-b"])
    assert reader.read_run("run-a", vocab) is not None
    assert reader.read_run("run-b", vocab) is not None

    # Mismatched vocabulary digest falls back to None cleanly.
    other_vocab = type("V", (), {"digest": "wrong-digest", "single_stack": vocab.single_stack})()
    assert decode_run_cache(blob, other_vocab) is None


def _make_handed_run(run_id, character, steps, vocab):
    from main.data.index import member
    from main.env.protocol import SCHEMA
    from main.env.control import CONTROL_VERSION
    from main.env.rewards import REWARD_VERSION

    contract = steps[0]["frame"]["contract"]
    run = {
        "schema": SCHEMA,
        "status": "complete",
        "victory": False,
        "outcome": "loss",
        "character": character,
        "ascension": 9,
        "seed": run_id,
        "run_id": run_id,
        "group": f"{character}:{run_id}:runs",
        "source": "rollout",
        "sampling": "full_distribution",
        "control_version": CONTROL_VERSION,
        "reward_version": REWARD_VERSION,
        "ledger": {"version": REWARD_VERSION},
        "contract": contract,
        "macros": [{"phase": s["frame"]["public"]["phase"], "steps": [s], "old_log_prob": -0.5, "reward": 0.0} for s in steps],
    }
    obs_map = {s["frame"]["routing"]["decision_id"]: observation(s["frame"], **vocab.reading) for s in steps}
    blob = encode_run_cache(run, obs_map, vocab)
    assert blob is not None
    phases = {}
    for m in run["macros"]:
        phases[m["phase"]] = phases.get(m["phase"], 0) + 1
    handed = {
        "status": "complete",
        "run_id": run_id,
        "seed": run_id,
        "character": character,
        "ascension": 9,
        "group": run["group"],
        "source": "rollout",
        "outcome": "loss",
        "victory": False,
        "phases": phases,
        "stored_steps": len(steps),
        "contract": run["contract"],
        "member": member(run),
        "obs_cache": blob,
    }
    return handed


@pytest.mark.parametrize("loader_workers", [0, 2])
def test_wave_writer_merge_and_loader_stream_obs_cache(tmp_path, monkeypatch, loader_workers):
    from main.data.shards import RunShards
    from main.learn import loader
    from main.learn.trainer import TrainConfig
    from main.play.groups import WaveWriter, merge_rank_waves

    f_c0 = duel("enemy:0")
    f_c1 = duel("enemy:1")
    f_m0 = map_frame()
    model, vocab = build([f_c0, f_c1, f_m0])

    wave_dir = tmp_path / "runs-000"
    r0 = wave_dir / ".rank-0"
    r1 = wave_dir / ".rank-1"

    w0 = WaveWriter(r0, async_io=False)
    for i in range(3):
        s0 = _with_routing(f_c0, f"r0-{i}", 100 * i + 1, log_probs=[-0.5] * len(f_c0["legal"]["candidates"]))
        s1 = _with_routing(f_m0, f"r0-{i}", 100 * i + 2, log_probs=[-0.4] * len(f_m0["legal"]["candidates"]))
        assert w0.add(_make_handed_run(f"Ironclad:s0-{i}:runs-0", "Ironclad", [s0, s1], vocab))
    w0.close_files()

    w1 = WaveWriter(r1, async_io=False)
    for i in range(3):
        s0 = _with_routing(f_c1, f"r1-{i}", 200 * i + 1, log_probs=[-0.6] * len(f_c1["legal"]["candidates"]))
        s1 = _with_routing(f_m0, f"r1-{i}", 200 * i + 2, log_probs=[-0.3] * len(f_m0["legal"]["candidates"]))
        assert w1.add(_make_handed_run(f"Silent:s1-{i}:runs-0", "Silent", [s0, s1], vocab))
    w1.close_files()

    merge_rank_waves(wave_dir, [r0, r1])

    shards = RunShards(wave_dir)
    cfg = TrainConfig(logical_batch_size=4, loader_workers=loader_workers, loader_feeders=1)

    # First collect reference batches with obs-cache disabled by pointing shards.directories to an empty cache.
    orig_read = RunShards.read
    ref_batches = []
    # Run JSON path by temporarily hiding obs-cache dir.
    cache_path = wave_dir / "obs-cache"
    hidden_path = wave_dir / "obs-cache-hidden"
    cache_path.rename(hidden_path)
    try:
        for logical in loader.stream(shards, vocab, cfg, window_shards=4, shuffle=False):
            ref_batches.append(logical)
    finally:
        hidden_path.rename(cache_path)

    # Now forbid RunShards.read to prove obs-cache fast path is used exclusively.
    def _forbid_read(*args, **kwargs):
        raise AssertionError("RunShards.read should not be called when obs-cache is valid")

    monkeypatch.setattr(RunShards, "read", _forbid_read)
    cached_batches = list(loader.stream(shards, vocab, cfg, window_shards=4, shuffle=False))
    monkeypatch.setattr(RunShards, "read", orig_read)

    def _by_key(batches_list):
        out = {}
        model.eval()
        with torch.no_grad():
            for logical in batches_list:
                for part_samples, replay in logical:
                    lp, ent, val = model.replay(replay, with_values=True)
                    for i, s in enumerate(part_samples):
                        out[(s.run_id, s.index)] = (lp[i].item(), ent[i].item(), val[i].item())
        return out

    ref_map = _by_key(ref_batches)
    cached_map = _by_key(cached_batches)
    assert set(ref_map) == set(cached_map) and len(ref_map) == 12
    for key in ref_map:
        for a, b in zip(ref_map[key], cached_map[key]):
            assert abs(a - b) < 1e-5, f"Mismatch at {key}: {a} vs {b}"

    # Verify include + skip filtering matches JSON path on cached path.
    subset = {("Ironclad:s0-0:runs-0", 0), ("Ironclad:s0-0:runs-0", 1), ("Silent:s1-1:runs-0", 0)}
    skip = {("Ironclad:s0-0:runs-0", 1)}
    monkeypatch.setattr(RunShards, "read", _forbid_read)
    filtered = list(loader.stream(shards, vocab, cfg, window_shards=4, shuffle=False, include=subset, skip=skip))
    monkeypatch.setattr(RunShards, "read", orig_read)
    seen_kept = {(s.run_id, s.index) for lg in filtered for part, rep in lg if rep is not None for s in part}
    seen_skip = {(s.run_id, s.index) for lg in filtered for part, rep in lg if rep is None for s in part}
    assert seen_kept == (subset - skip)
    assert seen_skip == skip

    # Corrupt second run's cached blob -> feeder signals fallback to JSON shards cleanly.
    read_calls = []

    def _spy_read(self, *args, **kwargs):
        read_calls.append(True)
        return orig_read(self, *args, **kwargs)

    monkeypatch.setattr(RunShards, "read", _spy_read)
    bins = sorted((wave_dir / "obs-cache").glob("*.bin"))
    # Corrupt the last bin file (rank 1's blobs) while keeping rank 0's first blob valid so probe passes.
    bins[-1].write_bytes(b"corrupted" * 32)
    fallback_batches = list(loader.stream(shards, vocab, cfg, window_shards=4, shuffle=False))
    if loader_workers == 0:
        assert read_calls, "Expected inline fallback to RunShards.read on corrupt obs-cache blob"
    fb_map = _by_key(fallback_batches)
    assert set(fb_map) == set(ref_map) and len(fb_map) == 12
