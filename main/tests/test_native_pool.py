"""Unit and parity tests for the in-process Rust simulator + NativeSamplers pool."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import orjson
import pytest
import torch

from main.cli import parser
from main.data.obs_cache import decode_run_cache, encode_run_cache
from main.data.shards import validate_run
from main.encoding.frames import clean_frame
from main.encoding.representation import observation
from main.encoding.vocabulary import Vocabulary
from main.env.protocol import CHARACTERS, fingerprint
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.play.evaluation import evaluate_runs
from main.play.native_pool import (
    DEFAULT_LIB,
    NativeRustEngine,
    NativeSamplers,
    is_native_rust_engine,
)
from main.play.rollout import SEGMENTS, SUMMARY_RUNS, RolloutRunner, collect_round


def _require_native_lib():
    if not DEFAULT_LIB.is_file():
        pytest.skip(f"libspire_native.so not built at {DEFAULT_LIB}")


def _tiny_policy(*, asymmetric_value: bool = True, seed: int = 0):
    torch.manual_seed(seed)
    cfg = ModelConfig.tiny()
    if asymmetric_value:
        cfg = ModelConfig(
            **{
                **cfg.__dict__,
                "asymmetric_value": True,
                "outside_win_probability": False,
                "dense_progress_rewards": True,
            }
        )
    vocab = Vocabulary.from_frames([], cfg)
    model = PolicyNetwork(cfg)
    model.eval()
    return model, vocab


def test_is_native_rust_engine_and_cli_flag():
    assert is_native_rust_engine("native-rust")
    assert is_native_rust_engine(" NATIVE-RUST ")
    assert not is_native_rust_engine(None)
    assert not is_native_rust_engine("/tmp/engine")

    p = parser()
    for cmd in (
        ["iterate", "--output", "/tmp/o", "--checkpoint", "/tmp/c", "--iterations", "1", "--seed-root", "s", "--native-rust"],
        ["warmup-value", "--output", "/tmp/o", "--checkpoint", "/tmp/c", "--seed-root", "s", "--native-rust"],
        ["evaluate", "--output", "/tmp/o", "--checkpoint", "/tmp/c", "--seeds", "/tmp/s", "--native-rust"],
        ["fight-eval", "--output", "/tmp/o", "--checkpoint", "/tmp/c", "--fights", "/tmp/f", "--native-rust"],
    ):
        ns = p.parse_args(cmd)
        assert ns.native_rust is True


def test_native_rust_engine_reset_step_checkpoint_and_value_map():
    _require_native_lib()
    with NativeRustEngine(privileged=True) as eng:
        for char, asc in (("Ironclad", 9), ("Fool", 10)):
            frame = eng.reset(char, f"unit-{char}-1", ascension=asc)
            assert frame["type"] == "decision_frame"
            assert frame["public"]["phase"] in ("map", "event", "combat")
            assert len(frame["legal"]["candidates"]) >= 1
            # Advance a few steps until we reach a map frame to verify checkpoint + value_map.
            reached_map = frame["public"]["phase"] == "map"
            for _ in range(15):
                if reached_map:
                    break
                cands = frame["legal"]["candidates"]
                frame = eng.send({"cmd": "execute_candidate", "candidate_ref": cands[0]["candidate_ref"]})
                if frame["type"] != "decision_frame":
                    break
                reached_map = frame["public"]["phase"] == "map"
            assert reached_map
            save = eng.checkpoint()
            assert isinstance(save, dict) and save
            vm = eng.value_map(save)
            assert vm["type"] == "decision_frame"
            assert vm["public"]["phase"] == "map"


def test_native_samplers_a9_segments_parity_and_spoc1_obs_cache():
    _require_native_lib()
    model, vocab = _tiny_policy(asymmetric_value=True, seed=7)
    runner = RolloutRunner(
        model,
        vocab,
        precision="no",
        version=1,
        max_steps=80,
        ascension=9,
        temperatures={"combat": 0.45, "other": 0.85},
        two_chain=True,
        value_boundaries=True,
        reward_version=model.config.reward_version,
        iteration=1,
    )

    jobs = [
        (
            "Ironclad",
            {
                "seed": "unit-parity-ic-1",
                "run_id": "unit-parity-ic-1",
                "group": "unit-parity-ic-1",
                "until_act": 2,
            },
            None,
        ),
        (
            "Defect",
            {
                "seed": "unit-parity-df-1",
                "run_id": "unit-parity-df-1",
                "group": "unit-parity-df-1",
                "until_act": 2,
            },
            None,
        ),
    ]
    collected = {}

    def on_run(idx, run):
        collected[idx] = run

    layout = dict(SEGMENTS, fight_entries=True, entry_saves=True)
    with NativeSamplers(model, vocab, engines=2, threads=2, max_batch=8) as pool:
        summaries = pool.collect(runner, jobs, sample=False, on_run=on_run, layout=layout)

    assert len(summaries) == 2
    assert len(collected) == 2

    for idx in (0, 1):
        run = collected[idx]
        assert run["status"] == "complete"
        assert run.get("member")
        assert run.get("digest")
        assert run.get("gae_scalars")
        assert run.get("obs_cache")
        member = orjson.loads(gzip.decompress(run["member"]))
        validate_run(member)

        # Verify SPOC1 obs_cache is 100% bit-exact vs Python encode_run_cache() on every array.
        obs_by_dec = {}
        for m in member["macros"]:
            for st in m.get("steps", ()):
                if st.get("forced"):
                    continue
                fr = clean_frame(st["frame"])
                obs = observation(fr, **vocab.reading)
                obs_by_dec[fr["routing"]["decision_id"]] = obs
        py_blob = encode_run_cache(member, obs_by_dec, vocab)
        assert py_blob is not None
        dec_nat = decode_run_cache(run["obs_cache"], vocab)
        dec_py = decode_run_cache(py_blob, vocab)
        assert dec_nat.macro_pos == dec_py.macro_pos
        assert dec_nat.macro_phases == dec_py.macro_phases
        for key in (
            "macro_indices",
            "macro_step_offsets",
            "macro_fight",
            "step_n_tokens",
            "step_cap_tokens",
            "step_in_combat",
            "step_labels",
            "step_token_offsets",
            "step_binding_offsets",
            "step_edge_offsets",
            "step_action_offsets",
            "edges",
            "bindings",
            "actions",
            "masks",
        ):
            np.testing.assert_array_equal(dec_nat.arrays[key], dec_py.arrays[key], err_msg=f"mismatch on {key}")
        # Verify per-step token row digests & program digests match 100% (order-independent of unique-row table ID).
        nat_tok_digs = [dec_nat.row_digest_bytes[i] for i in dec_nat.arrays["token_row_ids"]]
        py_tok_digs = [dec_py.row_digest_bytes[i] for i in dec_py.arrays["token_row_ids"]]
        assert nat_tok_digs == py_tok_digs
        nat_prog_digs = [
            None if i < 0 else dec_nat.prog_digest_bytes[i] for i in dec_nat.arrays["token_prog_ids"]
        ]
        py_prog_digs = [
            None if i < 0 else dec_py.prog_digest_bytes[i] for i in dec_py.arrays["token_prog_ids"]
        ]
        assert nat_prog_digs == py_prog_digs

    # Verify single-engine greedy parity against NativeRustEngine + RolloutRunner.
    with NativeRustEngine(privileged=True) as eng:
        ref = runner.run(
            eng,
            "Ironclad",
            "unit-parity-ic-1",
            sample=False,
            until_act=2,
            run_id="unit-parity-ic-1",
            group="unit-parity-ic-1",
            fight_entries=True,
            entry_saves=True,
        )
    native_member = orjson.loads(gzip.decompress(collected[0]["member"]))
    assert native_member["status"] == ref["status"]
    assert native_member["outcome"] == ref["outcome"]
    assert len(native_member["macros"]) == len(ref["macros"])
    for m_nat, m_ref in zip(native_member["macros"], ref["macros"], strict=True):
        assert [s["candidate_ref"] for s in m_nat["steps"]] == [s["candidate_ref"] for s in m_ref["steps"]]


def test_native_samplers_a10_all_six_characters_and_summary_runs(tmp_path: Path):
    _require_native_lib()
    model, vocab = _tiny_policy(asymmetric_value=False, seed=11)
    runner = RolloutRunner(
        model,
        vocab,
        precision="no",
        version=1,
        max_steps=60,
        ascension=10,
        temperatures={"combat": 0.45, "other": 0.85},
        iteration=None,
    )
    seeds = {char: [f"unit-a10-{char}-0"] for char in CHARACTERS}
    assert "Fool" in seeds

    with NativeSamplers(model, vocab, engines=6, threads=4, max_batch=16) as pool:
        paths = collect_round(pool, runner, seeds, tmp_path / "eval-a10", sample=False, layout=SUMMARY_RUNS)

    assert len(paths) == len(CHARACTERS)
    loaded = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    for row in loaded:
        assert row["ascension"] == 10
        assert "macros" not in row
        assert "environment_actions" not in row
    report = evaluate_runs(loaded)
    assert set(report["characters"]) == set(CHARACTERS)

    # Also verify a Fool A10 segment passes full validate_run.
    seg_collected = {}
    fool_job = [
        (
            "Fool",
            {
                "seed": "unit-a10-fool-seg",
                "run_id": "unit-a10-fool-seg",
                "group": "unit-a10-fool-seg",
                "until_act": 2,
                "ascension": 10,
            },
            None,
        )
    ]
    with NativeSamplers(model, vocab, engines=1, threads=1, max_batch=4) as pool:
        pool.collect(runner, fool_job, sample=False, on_run=lambda i, r: seg_collected.__setitem__(i, r), layout=SEGMENTS)
    member = orjson.loads(gzip.decompress(seg_collected[0]["member"]))
    assert member["character"] == "Fool"
    assert member["ascension"] == 10
    validate_run(member)


def test_native_samplers_resume_fight_from_save_path(tmp_path: Path):
    _require_native_lib()
    model, vocab = _tiny_policy(asymmetric_value=True, seed=19)
    runner = RolloutRunner(
        model,
        vocab,
        precision="no",
        version=1,
        max_steps=120,
        ascension=9,
        temperatures={"combat": 0.45, "other": 0.85},
        two_chain=True,
        value_boundaries=True,
        reward_version=model.config.reward_version,
        iteration=1,
    )
    # First collect a short run with fight_entries=True to get a real fight entry save.
    first_runs = {}
    first_job = [
        (
            "Ironclad",
            {
                "seed": "unit-fight-resume-1",
                "run_id": "unit-fight-resume-1",
                "group": "unit-fight-resume-1",
                "until_act": 2,
            },
            None,
        )
    ]
    layout = dict(SEGMENTS, fight_entries=True, entry_saves=True)
    with NativeSamplers(model, vocab, engines=1, threads=1, max_batch=4) as pool:
        pool.collect(runner, first_job, sample=False, on_run=lambda i, r: first_runs.__setitem__(i, r), layout=layout)

    recs = first_runs[0].get("fight_records") or []
    saved_rec = next((r for r in recs if r.get("save")), None)
    assert saved_rec is not None, "Expected at least one fight entry save"

    save_path = tmp_path / "fight-entry.json.gz"
    save_path.write_bytes(saved_rec["save"])

    # Resume that fight from disk path with until_fight_end=True + fresh_seed (exact ppo.py practice path).
    resumed_runs = {}
    practice_jobs = [
        (
            "Ironclad",
            {
                "seed": "unit-fight-resume-1",
                "run_id": f"practice-1-{k}",
                "group": f"practice-1-{k}",
                "resume": str(save_path),
                "fresh_seed": 1000 + k,
                "until_fight_end": True,
            },
            None,
        )
        for k in range(3)
    ]
    with NativeSamplers(model, vocab, engines=3, threads=2, max_batch=8) as pool:
        pool.collect(
            runner,
            practice_jobs,
            sample=True,
            on_run=lambda i, r: resumed_runs.__setitem__(i, r),
            layout=SEGMENTS,
        )

    assert len(resumed_runs) == 3
    for k in range(3):
        r = resumed_runs[k]
        assert r["status"] == "complete"
        assert r["outcome"] in ("practice_win", "practice_loss", "death")
        assert r.get("member")
        assert r.get("obs_cache")
        member = orjson.loads(gzip.decompress(r["member"]))
        validate_run(member)


def test_native_rust_engine_cross_thread_pool_safety():
    _require_native_lib()
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as ex:
        engs = list(ex.map(lambda _: NativeRustEngine(privileged=True), range(4)))
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            phases = list(ex.map(lambda e: e.reset("Ironclad", "thread-safe-1", 9)["public"]["phase"], engs))
        assert len(phases) == 4
        assert all(p in ("map", "event", "combat") for p in phases)
    finally:
        for eng in engs:
            eng.close()


def test_cache_only_wave_no_json_shards_with_resume_and_replay(tmp_path: Path):
    _require_native_lib()
    from main.data.shards import RunShards
    from main.learn.loader import stream
    from main.network.config import TrainConfig
    from main.play.groups import WaveWriter, merge_rank_waves

    model, vocab = _tiny_policy(asymmetric_value=True, seed=23)
    runner = RolloutRunner(
        model,
        vocab,
        precision="no",
        version=1,
        max_steps=80,
        ascension=9,
        temperatures={"combat": 0.45, "other": 0.85},
        two_chain=True,
        value_boundaries=True,
        reward_version=model.config.reward_version,
        iteration=1,
    )
    wave_dir = tmp_path / "runs-000"
    jobs = [
        (
            "Ironclad",
            {"seed": f"cache-only-{i}", "run_id": f"cache-only-{i}", "group": f"cache-only-{i}", "until_act": 2},
            None,
        )
        for i in range(2)
    ]
    layout = dict(SEGMENTS, combat_frames=True, fight_entries=True, entry_saves=True, shard_frames=False)
    writer = WaveWriter(wave_dir, fight_entries=True, async_io=False)
    try:
        with NativeSamplers(model, vocab, engines=2, threads=2, max_batch=8) as pool:
            pool.collect(runner, jobs, sample=True, on_run=lambda _, r: writer.add(r), layout=layout)
    finally:
        writer.close_files()

    # No full JSON shards or digests written; obs-cache, gae-scalars, and contracts.json exist.
    assert list((wave_dir / "accepted").glob("*.jsonl.gz")) == []
    assert (wave_dir / "contracts.json").is_file()
    assert (wave_dir / "gae-scalars.jsonl.gz").stat().st_size > 0
    assert (wave_dir / "obs-cache" / "index.jsonl").stat().st_size > 0

    # WaveWriter(resume=True) recovers done + contracts without touching accepted/*.jsonl.gz.
    resumed = WaveWriter(wave_dir, resume=True, fight_entries=True, async_io=False)
    try:
        assert resumed.done == {"cache-only-0", "cache-only-1"}
        assert len(resumed.shards.contracts) == 1
    finally:
        resumed.close_files()

    # Stream from obs-cache and verify replay forward + backward runs with shared ProgramGroup.field_index.
    shards = RunShards(wave_dir)
    assert shards.macros > 0
    cfg = TrainConfig(precision="no", loader_workers=0, logical_batch_size=32, microbatch_size=32)
    model.train()
    seen_shared_prog = False
    for logical in stream(shards, vocab, cfg, window_shards=4, shuffle=False):
        for micro, prep in logical:
            assert prep is not None
            if prep.batch.programs:
                assert all(g.field_index is not None and g.fields is None for g in prep.batch.programs)
                seen_shared_prog = True
            lp, ent, acc, vals = model.replay(prep, with_accuracy=True, with_values=True)
            (lp.sum() + vals.sum()).backward()
    assert seen_shared_prog

    # Also verify merge_rank_waves handles shard=None rows cleanly.
    merged_dir = tmp_path / "merged"
    merge_rank_waves(merged_dir, [wave_dir])
    merged_shards = RunShards(merged_dir)
    assert merged_shards.macros == shards.macros
    assert (merged_dir / "contracts.json").is_file()


def test_inline_boundary_values_parity_and_gae_fast_path(tmp_path: Path):
    _require_native_lib()
    from contextlib import ExitStack
    from main.learn import advantage, gae
    from main.learn.combat_targets import FightTargets
    from main.play.groups import WaveWriter
    from main.play.rollout import policy_digest

    model, vocab = _tiny_policy(asymmetric_value=True, seed=31)
    model.eval()
    digest = policy_digest(model)
    runner = RolloutRunner(
        model,
        vocab,
        precision="no",
        version=1,
        max_steps=180,
        ascension=9,
        temperatures={"combat": 0.45, "other": 0.85},
        two_chain=True,
        value_boundaries=True,
        reward_version=model.config.reward_version,
        iteration=1,
    )
    wave_dir = tmp_path / "runs-000"
    jobs = [
        (
            char,
            {"seed": f"inline-bnd-{char}", "run_id": f"inline-bnd-{char}", "group": f"inline-bnd-{char}", "until_act": 2},
            None,
        )
        for char in ("Ironclad", "Silent")
    ]
    layout = dict(
        SEGMENTS,
        combat_frames=True,
        fight_entries=True,
        entry_saves=False,
        shard_frames=True,
        inline_boundary_values=True,
    )
    writer = WaveWriter(wave_dir, fight_entries=True, async_io=False)
    try:
        with NativeSamplers(model, vocab, engines=2, threads=2, max_batch=8) as pool:
            pool.collect(runner, jobs, sample=False, on_run=lambda _, r: writer.add(r), layout=layout)
    finally:
        writer.close_files()

    records = []
    inline_deltas = []
    with gzip.open(wave_dir / "gae-scalars.jsonl.gz", "rb") as f:
        for line in f:
            row = orjson.loads(line)
            for fk, rec in sorted(row["value_boundaries"].items(), key=lambda kv: int(kv[0])):
                assert rec["valued_policy_digest"] == digest
                delta = gae._precomputed_fight_target(
                    rec, expected_digest=digest, reward_version=model.config.reward_version
                )
                assert delta is not None
                records.append(rec)
                inline_deltas.append(delta)
    assert len(records) >= 2, "Expected completed fights to verify inline boundary parity"

    with ExitStack() as stack:
        scorer = FightTargets(model, vocab, stack, engine_factory=lambda: NativeRustEngine(privileged=True), workers=2)
        ref_deltas = scorer.score_many(records)
    for d_in, d_ref in zip(inline_deltas, ref_deltas, strict=True):
        assert abs(d_in - d_ref) < 1e-4, f"inline={d_in} vs ref={d_ref}"

    class FailScorer:
        def start(self):
            raise AssertionError("scorer.start() must not run when all fight boundaries are pre-valued")

        def score_parts(self, _):
            raise AssertionError("scorer.score_parts() must not run when all fight boundaries are pre-valued")

        def map_values(self, _):
            return [0.0]

    # Fast path: matching policy_digest skips FightTargets completely.
    gae.price({"runs-000": wave_dir}, size=None, seed="fast", model=model, vocabulary=vocab, scorer=FailScorer())
    assert len(advantage.read([wave_dir])) > 0

    # Safety fallback: different policy weights must NOT reuse stale inline values.
    other_model, _ = _tiny_policy(asymmetric_value=True, seed=99)
    other_model.eval()
    called = {"count": 0}

    class CountingScorer:
        def score_parts(self, parts):
            items = [rec for part in parts for rec in part]
            called["count"] += len(items)
            return [0.0] * len(items)

        def map_values(self, frames):
            return [0.0] * len(frames)

    gae.price({"runs-000": wave_dir}, size=None, seed="stale", model=other_model, vocabulary=vocab, scorer=CountingScorer())
    assert called["count"] == len(records)


def test_practice_entry_cache_parity_and_fallback(tmp_path, monkeypatch):
    """SPOC1 entry-cache matches legacy `.frame.json.gz` valuation (both plain and use_aux=True),
    skips `.frame.json.gz` when `shard_frames=False`, survives `merge_rank_waves`, and falls back
    gracefully on corrupt cache blobs."""
    from main.learn import practice
    from main.play.fights import fight_rows
    from main.play.groups import WaveWriter, merge_rank_waves
    from main.play.rollout import RolloutRunner, SEGMENTS

    model, vocab = _tiny_policy(asymmetric_value=True, seed=13)
    model.eval()
    runner = RolloutRunner(
        model,
        vocab,
        precision="fp32",
        ascension=9,
        max_steps=40,
        two_chain=True,
        value_boundaries=True,
        greedy_fights=False,
    )
    jobs = [
        (
            char,
            {"seed": f"ec-{char}", "run_id": f"ec-{char}", "group": f"ec-{char}", "until_act": 2},
            None,
        )
        for char in ("Ironclad", "Silent")
    ]

    # 1. shard_frames=True writes both entry-cache and `.frame.json.gz` so we can verify bit-level parity.
    both_dir = tmp_path / "both" / "runs-000"
    layout_both = dict(
        SEGMENTS,
        combat_frames=True,
        fight_entries=True,
        entry_saves=True,
        shard_frames=True,
        inline_boundary_values=True,
    )
    writer = WaveWriter(both_dir, fight_entries=True, async_io=False)
    try:
        with NativeSamplers(model, vocab, engines=2, threads=2, max_batch=8) as pool:
            pool.collect(runner, jobs, sample=False, on_run=lambda _, r: writer.add(r), layout=layout_both)
    finally:
        writer.close_files()

    rows = fight_rows(both_dir.parent, "runs-000")
    eligible = [r for r in rows if r.get("entry_cache") and r.get("public_entry")]
    assert len(eligible) >= 2, "Expected fight entries with both entry_cache and public_entry"
    assert (both_dir / "entry-cache" / "index.jsonl").stat().st_size > 0

    for use_aux in (False, True):
        fast_rows = [dict(r) for r in eligible]
        ref_rows = [{k: v for k, v in r.items() if k not in ("entry_cache", "entry_cache_step")} for r in eligible]
        practice.entry_values(model, vocab, fast_rows, precision="fp32", use_aux=use_aux)
        practice.entry_values(model, vocab, ref_rows, precision="fp32", use_aux=use_aux)
        for fr, rr in zip(fast_rows, ref_rows, strict=True):
            assert abs(fr["public_value"] - rr["public_value"]) < 1e-5, f"pub mismatch: {fr} vs {rr}"
            if use_aux:
                assert abs(fr["aux_p_win"] - rr["aux_p_win"]) < 1e-5, f"aux mismatch: {fr} vs {rr}"

    # 2. Corrupt entry-cache falls back to `.frame.json.gz`.
    for bin_file in (both_dir / "entry-cache").glob("*.bin"):
        bin_file.write_bytes(b"corrupt")
    fb_rows = [dict(r) for r in eligible]
    practice.entry_values(model, vocab, fb_rows, precision="fp32", use_aux=True)
    assert all("public_value" in r and "aux_p_win" in r for r in fb_rows)

    # 3. shard_frames=False skips `.frame.json.gz` completely while serving practice_plan from entry-cache.
    rank_dir = tmp_path / "round-0001" / ".rank-0"
    merged_dir = tmp_path / "round-0001" / "runs-000"
    layout_fast = dict(layout_both, shard_frames=False)
    writer2 = WaveWriter(rank_dir, fight_entries=True, async_io=False)
    try:
        with NativeSamplers(model, vocab, engines=2, threads=2, max_batch=8) as pool:
            pool.collect(runner, jobs, sample=False, on_run=lambda _, r: writer2.add(r), layout=layout_fast)
    finally:
        writer2.close_files()

    assert not list((rank_dir / "fights").glob("*.frame.json.gz"))
    merge_rank_waves(merged_dir, [rank_dir])
    assert (merged_dir / "entry-cache" / "index.jsonl").stat().st_size > 0
    monkeypatch.setattr(
        practice,
        "_load_entry_chunk",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("legacy JSON loader must not run")),
    )
    chosen = practice.planned_starts(tmp_path, 1, model, vocab, 2, "ec-seed", use_aux=True)
    assert len(chosen) == 2
    assert all("public_value" in c and "aux_p_win" in c for c in chosen)


def test_native_samplers_shard_frames_false_preserves_priv_rows(tmp_path):
    """Skipping JSON shards (`shard_frames=False`) must still write non-empty privileged rows
    into SPOC1 `obs-cache` identical to `shard_frames=True` so asymmetric combat critic replay
    does not lose its privileged cross-attention tower."""
    import numpy as np
    from main.data.obs_cache import ObsCacheReader
    from main.play.groups import WaveWriter
    from main.play.rollout import RolloutRunner, SEGMENTS

    model, vocab = _tiny_policy(asymmetric_value=True, seed=19)
    model.eval()
    runner = RolloutRunner(
        model,
        vocab,
        precision="fp32",
        ascension=9,
        max_steps=40,
        two_chain=True,
        value_boundaries=True,
        greedy_fights=False,
    )
    jobs = [
        ("Ironclad", {"seed": "priv-ic", "run_id": "priv-ic", "group": "priv-ic", "until_act": 2}, None),
    ]
    base_layout = dict(SEGMENTS, combat_frames=True, fight_entries=False, entry_saves=False)

    dirs = {}
    for sf in (True, False):
        d = tmp_path / f"sf-{sf}"
        writer = WaveWriter(d, fight_entries=False, async_io=False)
        try:
            with NativeSamplers(model, vocab, engines=1, threads=1, max_batch=4) as pool:
                pool.collect(
                    runner,
                    jobs,
                    sample=False,
                    on_run=lambda _, r: writer.add(r),
                    layout=dict(base_layout, shard_frames=sf),
                )
        finally:
            writer.close_files()
        dirs[sf] = d

    ref = ObsCacheReader([dirs[True]]).read_run("priv-ic", vocab)
    fast = ObsCacheReader([dirs[False]]).read_run("priv-ic", vocab)
    assert ref is not None and fast is not None
    assert ref.arrays["priv_rows"].shape[0] > 0
    assert fast.arrays["priv_rows"].shape == ref.arrays["priv_rows"].shape
    assert np.array_equal(fast.arrays["priv_offsets"], ref.arrays["priv_offsets"])
    assert np.array_equal(fast.arrays["priv_rows"], ref.arrays["priv_rows"])




