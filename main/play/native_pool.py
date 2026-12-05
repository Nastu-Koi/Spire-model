"""In-process multi-threaded Rust sampling pool (`NativeSamplers`) and Rust engine (`NativeRustEngine`).

Replaces the multi-process Python + JSON IPC + `wire.pack` / `wire.unpack` pipeline with
OS-thread-pinned Rust workers (`libspire_native.so`) that run the simulator, public-state
projection, full v7 representation + turn_preview encoding, SPOC1 obs-cache, digests,
gae-scalars, and shard packing off the GPU thread, writing flat `TableBatch` tensors
directly into pre-allocated pinned-host slabs for zero-copy H2D transfer into CUDA graphs.
"""

from __future__ import annotations

from collections import Counter, deque
from contextlib import nullcontext
import ctypes
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import orjson
import torch

from main.encoding import behavior, rules
from main.encoding.batch import Fields, ProgramGroup, TableBatch
from main.env import clock
from main.env.crystal_rule import RULE_VERSION as CRYSTAL_RULE, plan as crystal_plan
from main.network.critic import private_symbols
from main.network.model import EncoderTables, SamplingGraphs
from main.network.policy import Decisions
from main.play.rollout import FULL_RUNS, numeric_backend, precision_context, write_run
from main.play.sampling import POLICY, _Timing
from main.play.wire import SharedBank

DEFAULT_LIB = Path(__file__).resolve().parents[2] / "native_sim/target/campaign/release/libspire_native.so"
NATIVE_RUST_ENGINE = "native-rust"


def is_native_rust_engine(engine_root: str | Path | None) -> bool:
    return isinstance(engine_root, str) and engine_root.strip().lower() == NATIVE_RUST_ENGINE


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_LIB_LOCK = threading.Lock()


def _load_lib(path: str | Path | None = None) -> ctypes.CDLL:
    so = (Path(path) if path is not None else DEFAULT_LIB).resolve()
    cached = _LIB_CACHE.get(so)
    if cached is not None:
        return cached
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(so)
        if cached is not None:
            return cached
        if not so.is_file():
            raise FileNotFoundError(f"libspire_native.so not found at {so}")
        lib = ctypes.CDLL(str(so))
        _init_lib_signatures(lib)
        _LIB_CACHE[so] = lib
        return lib


def _init_lib_signatures(lib: ctypes.CDLL) -> None:

    # SimHandle FFI
    lib.sim_create.argtypes = [ctypes.c_int]
    lib.sim_create.restype = ctypes.c_void_p
    lib.sim_destroy.argtypes = [ctypes.c_void_p]
    lib.sim_destroy.restype = None
    lib.sim_enable_value_boundaries.argtypes = [ctypes.c_void_p]
    lib.sim_enable_value_boundaries.restype = ctypes.c_char_p
    lib.sim_reset.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.sim_reset.restype = ctypes.c_char_p
    lib.sim_step_index.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.sim_step_index.restype = ctypes.c_char_p
    lib.sim_map_checkpoint.argtypes = [ctypes.c_void_p]
    lib.sim_map_checkpoint.restype = ctypes.c_char_p
    lib.sim_fight_value_boundary.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.sim_fight_value_boundary.restype = ctypes.c_char_p
    lib.sim_reseed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.sim_reseed.restype = ctypes.c_char_p
    lib.sim_resume_packet.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.sim_resume_packet.restype = ctypes.c_char_p

    # PoolHandle FFI
    lib.pool_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.pool_create.restype = ctypes.c_void_p
    lib.pool_destroy.argtypes = [ctypes.c_void_p]
    lib.pool_destroy.restype = None
    lib.pool_table_capacities.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.pool_table_capacities.restype = None
    lib.pool_set_shared_bank.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.pool_set_shared_bank.restype = None
    lib.pool_reset_tables.argtypes = [ctypes.c_void_p]
    lib.pool_reset_tables.restype = None
    lib.pool_start_round.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.pool_start_round.restype = ctypes.c_int
    lib.pool_poll.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_double, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.pool_poll.restype = ctypes.c_char_p
    lib.pool_submit_choices.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.pool_submit_choices.restype = None
    lib.pool_submit_crystal.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
    ]
    lib.pool_submit_crystal.restype = None
    lib.pool_pop_completed.argtypes = [ctypes.c_void_p]
    lib.pool_pop_completed.restype = ctypes.c_int
    lib.pool_completed_blob.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.pool_completed_blob.restype = ctypes.c_size_t
    lib.pool_completed_vec_len.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.pool_completed_vec_len.restype = ctypes.c_size_t
    lib.pool_completed_vec_item.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.pool_completed_vec_item.restype = ctypes.c_int


def build_assets_init(vocabulary) -> dict:
    """Serialize frozen vocabulary + localization + reviewed mechanisms + monster/turn catalogs."""
    reading = vocabulary.reading
    enc_dir = Path(__file__).resolve().parents[1] / "encoding"
    loc_tables = rules._tables(True)
    mech_data = json.loads((enc_dir / "reviewed_mechanisms.json").read_text(encoding="utf-8"))
    monsters_cat = behavior.catalog(behavior.ALPHA_GAME)
    tp_data = json.loads((enc_dir / "turn_effects_v114.json").read_text(encoding="utf-8"))
    return {
        "symbols": {k: int(v) for k, v in vocabulary.lookup.items()},
        "fields": {k: int(v) for k, v in vocabulary.fields.lookup.items()},
        "field_count": len(vocabulary.fields.names),
        "field_spare": int(vocabulary.fields.spare),
        "relations": {k: int(v) for k, v in vocabulary.relations.lookup.items()},
        "relation_count": len(vocabulary.relations.names),
        "relation_spare": int(vocabulary.relations.spare),
        "private_symbols": {k: int(v) for k, v in private_symbols().items()},
        "single_stack": bool(vocabulary.single_stack),
        "merge_cards": bool(reading.get("merge_cards", False)),
        "monster_behavior": bool(reading.get("monster_behavior", False)),
        "combat_piles_only": bool(reading.get("combat_piles_only", False)),
        "shared_effects": int(reading.get("shared_effects", 0)),
        "complex_threshold": int(reading.get("complex_threshold", 0)),
        "complex_summaries": int(reading.get("complex_summaries", 0)),
        "loc_tables": {k: dict(v) for k, v in loc_tables.items()},
        "mechanisms": mech_data,
        "monsters": dict(monsters_cat),
        "turn_effects": tp_data,
        "vocab_digest": str(vocabulary.digest),
    }


class _PinnedSlabs:
    """Reusable pinned-host flat slabs that Rust writes directly into (zero Python copies)."""

    def __init__(self, device: torch.device):
        self.pin = device.type == "cuda"
        self.i64 = self._alloc(262144, torch.int64)
        self.i32 = self._alloc(65536, torch.int32)
        self.f32 = self._alloc(524288, torch.float32)
        self.u8 = self._alloc(262144, torch.bool)
        self.event = torch.cuda.Event() if self.pin else None

    def _alloc(self, cap: int, dtype: torch.dtype) -> torch.Tensor:
        with torch.inference_mode(False):
            return torch.empty((cap,), dtype=dtype, device="cpu", pin_memory=self.pin)

    def ensure(self, need_i64: int, need_i32: int, need_f32: int, need_u8: int):
        if need_i64 > self.i64.numel():
            cap = 1 << (max(need_i64, 65536) - 1).bit_length()
            self.i64 = self._alloc(cap, torch.int64)
        if need_i32 > self.i32.numel():
            cap = 1 << (max(need_i32, 16384) - 1).bit_length()
            self.i32 = self._alloc(cap, torch.int32)
        if need_f32 > self.f32.numel():
            cap = 1 << (max(need_f32, 131072) - 1).bit_length()
            self.f32 = self._alloc(cap, torch.float32)
        if need_u8 > self.u8.numel():
            cap = 1 << (max(need_u8, 65536) - 1).bit_length()
            self.u8 = self._alloc(cap, torch.bool)

    def wait_ready(self):
        if self.event is not None:
            self.event.synchronize()


class _InFlightPass:
    __slots__ = ("batch_id", "rows", "decision_rows", "host", "event", "scalar_cols", "total_cols", "has_drawn", "backing")

    def __init__(self, batch_id, rows, decision_rows, host, event, scalar_cols, total_cols, has_drawn, backing):
        self.batch_id = batch_id
        self.rows = rows
        self.decision_rows = decision_rows
        self.host = host
        self.event = event
        self.scalar_cols = scalar_cols
        self.total_cols = total_cols
        self.has_drawn = has_drawn
        self.backing = backing

    def done(self) -> bool:
        return self.event is None or self.event.query()


class NativeSamplers:
    """Drop-in replacement for `main.play.sampling.Samplers` backed by `libspire_native.so`."""

    def __init__(
        self,
        model,
        vocabulary,
        *,
        engines: int = 128,
        threads: int | None = None,
        processes: int | None = None,
        bias_budget: float | None = None,
        max_batch: int | None = None,
        target_batch: int | None = None,
        wait_us: int = 2000,
        lib_path: str | Path | None = None,
    ):
        self.model = model
        self.vocabulary = vocabulary
        self.engines = int(engines)
        cpu_count = os.cpu_count() or 16
        if threads is None:
            threads = processes if processes is not None else min(self.engines, cpu_count)
        self.threads = max(1, int(threads))
        self.slots_per_thread = max(1, (self.engines + self.threads - 1) // self.threads)
        self.engines = self.threads * self.slots_per_thread
        self.bias_budget = bias_budget
        self.max_batch = min(
            SamplingGraphs.MAX_ROWS,
            self.engines if max_batch is None else int(max_batch),
        )
        self.target_batch = min(
            self.max_batch,
            max(64, min(192, self.engines)) if target_batch is None else int(target_batch),
        )
        self.wait_us = int(wait_us)

        self.channels = Counter()
        self.split = Counter()
        self._timing = _Timing()
        self._tables = None
        self._tables_key = None
        self._tables_epoch = 0
        self._shared_bank = SharedBank()
        self._sent_shared_epoch = 0
        self._shared_bank_harvested = 0
        self._readback_pool = deque()

        self._lib = _load_lib(lib_path)
        assets_bytes = orjson.dumps(build_assets_init(vocabulary))
        self._pool = self._lib.pool_create(assets_bytes, self.threads, self.slots_per_thread)
        if not self._pool:
            raise RuntimeError("pool_create failed in libspire_native.so")

        # Three pinned slab sets for stall-free triple-buffered CPU/GPU overlap
        self._slabs = [_PinnedSlabs(model.device) for _ in range(3)]
        self._slab_idx = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def rest(self):
        self._tables = self._tables_key = None
        self._sent_shared_epoch = 0
        if self._pool:
            self._lib.pool_reset_tables(self._pool)

    def clear_tables(self):
        self._tables = self._tables_key = None
        self._tables_epoch += 1
        if self._pool:
            self._lib.pool_reset_tables(self._pool)

    def close(self):
        self._tables = self._tables_key = None
        self._sent_shared_epoch = 0
        if self._pool:
            self._lib.pool_destroy(self._pool)
            self._pool = None

    @property
    def timing(self):
        return self._timing.report()

    def _sync_tables(self, runner):
        shared_epoch = self._shared_bank.epoch
        key = (runner.digest, runner.precision, self._tables_epoch, shared_epoch)
        if self._tables is not None and self._tables_key == key:
            return
        if shared_epoch != self._sent_shared_epoch:
            sb = self._shared_bank
            n_tok = len(sb.tokens)
            n_prog = len(sb.programs)
            tok_digs = b"".join(sb.token_map.keys()) if n_tok else b""
            # Ensure digest order matches row indices 0..n_tok-1
            if n_tok:
                ordered_tok = [None] * n_tok
                for dig, idx in sb.token_map.items():
                    ordered_tok[idx] = dig
                tok_digs = b"".join(ordered_tok)
                tok_rslots = np.fromiter((r[3] for r in sb.tokens), dtype=np.int64, count=n_tok)
            else:
                tok_rslots = np.empty(0, dtype=np.int64)
            if n_prog:
                ordered_prog = [None] * n_prog
                for dig, idx in sb.program_map.items():
                    ordered_prog[idx] = dig
                prog_digs = b"".join(ordered_prog)
            else:
                prog_digs = b""
            self._lib.pool_set_shared_bank(
                self._pool,
                ctypes.c_char_p(tok_digs) if n_tok else None,
                tok_rslots.ctypes.data if n_tok else None,
                n_tok,
                ctypes.c_char_p(prog_digs) if n_prog else None,
                n_prog,
            )
            self._sent_shared_epoch = shared_epoch
        else:
            self._lib.pool_reset_tables(self._pool)

        tok_cap = ctypes.c_size_t()
        prog_cap = ctypes.c_size_t()
        self._lib.pool_table_capacities(self._pool, ctypes.byref(tok_cap), ctypes.byref(prog_cap))
        tbl = EncoderTables(self.model, int(tok_cap.value), int(prog_cap.value))
        if shared_epoch:
            self._shared_bank.encode_into(self.model, tbl)
        self._tables = tbl
        self._tables_key = key

    def _build_decisions_from_meta(self, meta: dict, slab: _PinnedSlabs):
        dev = self.model.device
        i64_end = meta["i64_gpu_end"]
        i32_end = meta["i32_gpu_end"]
        f32_end = meta["f32_gpu_end"]
        u8_end = meta["u8_gpu_end"]

        g_i64 = slab.i64[:i64_end].to(dev, non_blocking=True) if i64_end else torch.empty(0, dtype=torch.int64, device=dev)
        g_i32 = slab.i32[:i32_end].to(dev, non_blocking=True) if i32_end else torch.empty(0, dtype=torch.int32, device=dev)
        g_f32 = slab.f32[:f32_end].to(dev, non_blocking=True) if f32_end else torch.empty(0, dtype=torch.float32, device=dev)
        g_u8 = slab.u8[:u8_end].to(dev, non_blocking=True) if u8_end else torch.empty(0, dtype=torch.bool, device=dev)
        if slab.event is not None:
            slab.event.record(torch.cuda.current_stream(dev))

        def sl(buf, desc):
            s, e, shape = desc
            return buf[s:e].view(shape)

        # Zero-copy host views straight from pinned host slab
        h_len_s, h_len_e, _ = meta["lengths"]
        host_lengths = slab.i64[h_len_s:h_len_e].numpy().copy()
        h_ic_s, h_ic_e, _ = meta["in_combat"]
        host_in_combat = slab.u8[h_ic_s:h_ic_e].numpy().copy()
        h_rs_s, h_rs_e, _ = meta["host_route_slots"]
        h_tp_s, h_tp_e, _ = meta["tok_progs"]
        host_rules = (
            slab.i64[h_rs_s:h_rs_e].numpy().copy(),
            slab.i64[h_tp_s:h_tp_e].numpy().copy(),
        )

        groups = []
        for g in meta["groups"]:
            groups.append(
                ProgramGroup(
                    Fields(
                        sl(g_i64, g["ids"]),
                        sl(g_i64, g["kinds"]),
                        sl(g_f32, g["nums"]),
                        sl(g_u8, g["mask"]),
                    ),
                    int(g["length"]),
                    sl(g_i64, g["lengths"]),
                    sl(g_i64, g["edges"]),
                    sl(g_i64, g["bt"]),
                    sl(g_i64, g["bs"]),
                    sl(g_i64, g["br"]),
                    sl(g_i64, g["slots"]),
                    sl(g_i64, g["nodes"]),
                    tuple((int(a), int(b)) for a, b in g["route_pairs"]),
                )
            )

        batch = TableBatch(
            Fields(
                sl(g_i64, meta["tok_ids"]),
                sl(g_i64, meta["tok_kinds"]),
                sl(g_f32, meta["tok_nums"]),
                sl(g_u8, meta["tok_mask"]),
            ),
            sl(g_i64, meta["lengths"]),
            int(meta["pad"]),
            sl(g_i64, meta["ref_t"]),
            sl(g_i64, meta["ref_s"]),
            sl(g_i64, meta["ref_r"]),
            groups,
            0,
            sl(g_i64, meta["tok_progs"]),
            sl(g_i64, meta["rels"]),
            sl(g_i64, meta["actions"]),
            [],
            sl(g_i64, meta["tok_rows"]),
            sl(g_i64, meta["new_rows"]),
            self._tables,
            host_lengths=host_lengths,
            host_rules=host_rules,
            in_combat=sl(g_u8, meta["in_combat"]),
            phase_mode=meta["phase_mode"],
            host_in_combat=host_in_combat,
            host_route_referenced=bool(meta["host_route_referenced"]),
        )
        decisions = Decisions(batch, sl(g_u8, meta["legal"]))
        temperatures = 1.0 if meta["unit_temp"] else sl(g_f32, meta["temps"])
        private = sl(g_i32, meta["private"]) if meta["private"] is not None else None
        all_values = bool(meta["any_value"])
        value_any_combat = meta["value_any_combat"]
        return decisions, temperatures, all_values, private, value_any_combat

    def _drain_completed(self, on_run, summaries, layout, job_paths=None):
        ptr = ctypes.c_void_p()
        length = ctypes.c_size_t()
        traj = layout.get("trajectory", True)
        while self._lib.pool_pop_completed(self._pool):
            job_idx = int(self._lib.pool_completed_blob(self._pool, 0, ctypes.byref(ptr), ctypes.byref(length)))
            summary_bytes = ctypes.string_at(ptr.value, length.value)
            run = orjson.loads(summary_bytes)

            def get_opt_blob(kind):
                self._lib.pool_completed_blob(self._pool, kind, ctypes.byref(ptr), ctypes.byref(length))
                return ctypes.string_at(ptr.value, length.value) if ptr.value and length.value else None

            member_gz = get_opt_blob(1)
            digest_gz = get_opt_blob(2)
            gae_gz = get_opt_blob(3)
            obs_cache = get_opt_blob(4)
            entry_cache = get_opt_blob(5)

            if member_gz is not None:
                run["member"] = member_gz
            if digest_gz is not None:
                run["digest"] = digest_gz
            if gae_gz is not None:
                run["gae_scalars"] = gae_gz
            if obs_cache is not None:
                run["obs_cache"] = obs_cache
            if entry_cache is not None:
                run["entry_cache"] = entry_cache

            # Attach binary fight saves + public_entry frames onto fight_records
            if "fight_records" in run and run["fight_records"] is not None:
                recs = run["fight_records"]
                n_saves = self._lib.pool_completed_vec_len(self._pool, 0)
                n_entries = self._lib.pool_completed_vec_len(self._pool, 1)
                for i, rec in enumerate(recs):
                    if i < n_saves and self._lib.pool_completed_vec_item(self._pool, 0, i, ctypes.byref(ptr), ctypes.byref(length)):
                        rec["save"] = ctypes.string_at(ptr.value, length.value)
                    else:
                        rec["save"] = None
                    if i < n_entries and self._lib.pool_completed_vec_item(self._pool, 1, i, ctypes.byref(ptr), ctypes.byref(length)):
                        rec["public_entry"] = ctypes.string_at(ptr.value, length.value)

            n_maps = self._lib.pool_completed_vec_len(self._pool, 2)
            if n_maps:
                mps = []
                for i in range(n_maps):
                    if self._lib.pool_completed_vec_item(self._pool, 2, i, ctypes.byref(ptr), ctypes.byref(length)):
                        mps.append(ctypes.string_at(ptr.value, length.value))
                if mps:
                    run["map_points"] = mps

            if job_paths is not None and job_paths[job_idx] is not None and traj:
                out_path = job_paths[job_idx]
                if traj is True:
                    write_run(out_path, run)
                else:
                    write_run(
                        out_path,
                        {
                            k: v
                            for k, v in run.items()
                            if k not in ("macros", "environment_actions", "distributions")
                        },
                    )

            if (
                self._shared_bank_harvested < 30
                and self._shared_bank.needs_more()
                and run.get("obs_cache")
            ):
                self._shared_bank.harvest_obs_cache(run["obs_cache"], self.vocabulary)
                self._shared_bank_harvested += 1
            if on_run:
                on_run(job_idx, run)
            summaries[job_idx] = {
                k: v for k, v in run.items()
                if k not in ("member", "fight_records", "obs_cache", "entry_cache")
            }

    def _finish_pass(self, launched: _InFlightPass, combat_frames: bool):
        timing = self._timing
        waited = time.monotonic()
        with clock.timed("readback"):
            if launched.event is not None:
                launched.event.synchronize()
            arr = launched.host.numpy()
        chose = time.monotonic()
        timing.choosing += chose - waited
        self._lib.pool_submit_choices(
            self._pool,
            launched.batch_id,
            arr.ctypes.data,
            launched.rows,
            launched.scalar_cols,
            launched.total_cols,
            1 if launched.has_drawn else 0,
            1 if combat_frames else 0,
        )
        if launched.backing is not None and len(self._readback_pool) < 8:
            self._readback_pool.append(launched.backing)
        timing.passes += 1
        timing.decisions += launched.decision_rows
        timing.sending += time.monotonic() - chose

    def collect(self, runner, jobs, *, sample=True, on_run=None, layout=None):
        if runner.model is not self.model or runner.vocabulary is not self.vocabulary:
            raise ValueError("The round's model and vocabulary differ from the sampling pool's")
        if not self._pool:
            raise RuntimeError("NativeSamplers has been closed")
        prev_threads = torch.get_num_threads()
        if prev_threads > 1:
            torch.set_num_threads(1)
        try:
            scope = nullcontext()
            if (
                runner.precision == "bf16"
                and self.model.device.type == "cuda"
                and not torch.is_autocast_enabled("cuda")
            ):
                scope = torch.autocast("cuda", enabled=False)
            with scope:
                return self._collect(runner, jobs, sample, on_run, FULL_RUNS if layout is None else dict(layout))
        finally:
            if prev_threads > 1:
                torch.set_num_threads(prev_threads)

    def _collect(self, runner, jobs, sample, on_run, layout):
        self.model.eval()
        if hasattr(self.model, "graphed"):
            self.model.graphed(self.max_batch <= SamplingGraphs.MAX_ROWS)
        self.channels.clear()
        self.split.clear()
        self._sync_tables(runner)

        traj = layout.get("trajectory", True)
        trajectory_mode = "none" if traj is False else ("summary" if traj == "summary" else "full")
        combat_frames = bool(layout.get("combat_frames", True))
        shard_frames = bool(layout.get("shard_frames", True))
        inline_boundary_values = bool(
            layout.get("inline_boundary_values", runner.two_chain and runner.value_boundaries)
        )
        fight_entries_default = bool(layout.get("fight_entries", False))
        entry_saves_default = bool(layout.get("entry_saves", True))

        cfg_dict = {
            "precision": runner.precision,
            "version": int(runner.version),
            "policy_digest": runner.digest,
            "vocabulary_hash": self.vocabulary.digest,
            "numeric_backend": numeric_backend(self.model),
            "max_steps": int(runner.max_steps),
            "max_fight_steps": int(runner.max_fight_steps),
            "ascension": int(runner.ascension),
            "temperatures": {k: float(v) for k, v in runner.temperatures.items()},
            "greedy_fights": bool(runner.greedy_fights),
            "record_outside_values": bool(runner.record_outside_values),
            "two_chain": bool(runner.two_chain),
            "value_boundaries": bool(runner.value_boundaries),
            "reward_version": str(runner.reward_version),
            "iteration": runner.iteration,
            "sample": bool(sample),
            "trajectory_mode": trajectory_mode,
            "combat_frames": combat_frames,
            "keep_obs_cache": (trajectory_mode == "none"),
            "keep_shard_frames": shard_frames,
            "inline_boundary_values": inline_boundary_values,
            "fight_entries_default": fight_entries_default,
            "entry_saves_default": entry_saves_default,
        }

        job_specs = []
        job_paths = [None] * len(jobs)
        save_cache = {}
        read_save_fn = None
        for idx, (character, spec, path) in enumerate(jobs):
            job_paths[idx] = Path(path) if path is not None else None
            if isinstance(spec, dict):
                kw = spec
            else:
                kw = {"seed": str(spec)}
            res = kw.get("resume")
            if isinstance(res, (str, Path)):
                key = str(res)
                if key not in save_cache:
                    if read_save_fn is None:
                        from main.play.groups import read_save as read_save_fn
                    save_cache[key] = read_save_fn(res)
                res = save_cache[key]
            job_specs.append({
                "job_index": idx,
                "character": character,
                "seed": str(kw["seed"]),
                "run_id": kw.get("run_id"),
                "group": kw.get("group"),
                "ascension": kw.get("ascension"),
                "until_act": kw.get("until_act"),
                "until_fight_end": bool(kw.get("until_fight_end", False)),
                "fresh_seed": kw.get("fresh_seed"),
                "resume": res,
                "fight_entries": kw.get("fight_entries"),
                "entry_saves": kw.get("entry_saves"),
                "combat_frames": kw.get("combat_frames"),
            })

        rc = self._lib.pool_start_round(self._pool, orjson.dumps(cfg_dict), orjson.dumps(job_specs))
        if rc != 0:
            raise RuntimeError(f"pool_start_round failed with code {rc}")

        summaries = [None] * len(jobs)
        timing = self._timing = _Timing()
        began = clock.totals()
        pending: deque[_InFlightPass] = deque()
        budget_f = float(self.bias_budget) if self.bias_budget is not None else 0.0
        network = self.model

        while True:
            # Settle any completed GPU pass immediately
            while pending and pending[0].done():
                self._finish_pass(pending.popleft(), combat_frames)
            # Stream completed runs to on_run / WaveWriter
            self._drain_completed(on_run, summaries, layout, job_paths)

            slab = self._slabs[self._slab_idx]
            slab.wait_ready()

            t_wait = time.monotonic()
            raw = self._lib.pool_poll(
                self._pool,
                self.max_batch,
                self.target_batch,
                self.wait_us,
                budget_f,
                1 if pending else 0,
                slab.i64.data_ptr(), slab.i64.numel(),
                slab.i32.data_ptr(), slab.i32.numel(),
                slab.f32.data_ptr(), slab.f32.numel(),
                slab.u8.data_ptr(), slab.u8.numel(),
            )
            meta = orjson.loads(raw)
            kind = meta["kind"]

            if kind == "idle":
                timing.waiting += time.monotonic() - t_wait
                continue
            if kind == "resize":
                slab.ensure(meta["need_i64"], meta["need_i32"], meta["need_f32"], meta["need_u8"])
                continue
            if kind == "crystal":
                frame = orjson.loads(meta["frame_json"])
                result = crystal_plan(frame)
                self._lib.pool_submit_crystal(
                    self._pool,
                    int(meta["ticket"]),
                    result.candidate["candidate_ref"].encode("utf-8"),
                    CRYSTAL_RULE.encode("utf-8"),
                    orjson.dumps(result.diagnostics()),
                )
                continue
            if kind == "error":
                raise RuntimeError("Native Rust sampling worker failed: " + str(meta.get("message")))
            if kind == "done":
                while pending:
                    self._finish_pass(pending.popleft(), combat_frames)
                self._drain_completed(on_run, summaries, layout, job_paths)
                break

            # kind == "batch"
            t_packed = time.monotonic()
            timing.waiting += t_packed - t_wait

            # While previous pass runs, build H2D views from pinned slab
            decisions, temperatures, all_values, private, value_any_combat = self._build_decisions_from_meta(meta, slab)
            self._slab_idx = (self._slab_idx + 1) % len(self._slabs)
            t_unpacked = time.monotonic()
            timing.unpacking += t_unpacked - t_packed

            # Settle older passes if >1 pending
            while len(pending) > 1 or (pending and pending[0].done()):
                self._finish_pass(pending.popleft(), combat_frames)

            t_choose = time.monotonic()
            rows = int(meta["rows"])
            decision_rows = int(meta.get("decision_rows", rows))
            self.channels[POLICY] += decision_rows
            with torch.inference_mode(), precision_context(network, runner.precision):
                table, scalar_cols = network.choose_table(
                    decisions,
                    sample=sample,
                    distributions=sample,
                    temperature=temperatures,
                    value_rows=None,
                    value_private=private,
                    value_any_combat=value_any_combat,
                    all_values=all_values,
                )
                backing = None
                if table.is_cuda:
                    r_rows, r_cols = table.shape
                    numel = r_rows * r_cols
                    table_c = table.contiguous()
                    host_buf = event = None
                    for i in range(len(self._readback_pool)):
                        cand, cand_ev = self._readback_pool[i]
                        if cand.numel() >= numel and cand.dtype == table_c.dtype:
                            del self._readback_pool[i]
                            host_buf, event = cand, cand_ev
                            break
                    if host_buf is None:
                        cap = max(8192, 1 << (numel - 1).bit_length())
                        with torch.inference_mode(False):
                            host_buf = torch.empty((cap,), dtype=table_c.dtype, pin_memory=True)
                        event = torch.cuda.Event()
                    host = host_buf[:numel].view(r_rows, r_cols)
                    host.copy_(table_c, non_blocking=True)
                    event.record(torch.cuda.current_stream(table_c.device))
                    backing = (host_buf, event)
                else:
                    host, event = table.contiguous(), None
                    r_cols = int(host.shape[1])
            timing.choosing += time.monotonic() - t_choose
            pending.append(
                _InFlightPass(
                    int(meta["batch_id"]),
                    rows,
                    decision_rows,
                    host,
                    event,
                    int(scalar_cols),
                    int(r_cols),
                    bool(sample),
                    backing,
                )
            )
            while len(pending) > 1:
                self._finish_pass(pending.popleft(), combat_frames)

        timing.seconds = time.monotonic() - timing.started
        timing.collecting = clock.since(began)
        return summaries


class NativeRustEngine:
    """In-process Rust engine implementing the `TrainingEngine` interface (for GAE `value_map` etc.)."""

    def __init__(self, *, privileged: bool = True, lib_path: str | Path | None = None):
        self._lib = _load_lib(lib_path)
        self._h = self._lib.sim_create(1 if privileged else 0)
        self.frame = None

    def _parse(self, raw: bytes) -> dict:
        out = orjson.loads(raw)
        if isinstance(out, dict) and "error" in out and out.get("type") != "decision_frame":
            raise RuntimeError(out["error"])
        return out

    def reset(self, character: str, seed, ascension: int = 10, **_options) -> dict:
        self.frame = self._parse(
            self._lib.sim_reset(self._h, character.encode("utf-8"), str(seed).encode("utf-8"), int(ascension))
        )
        return self.frame

    def checkpoint(self) -> dict:
        return self._parse(self._lib.sim_map_checkpoint(self._h))

    def resume(self, save: dict) -> dict:
        self.frame = self._parse(
            self._lib.sim_resume_packet(self._h, b"resume_map", orjson.dumps(save), None, 0, 0)
        )
        return self.frame

    def resume_fight(self, row: dict) -> dict:
        enc = row["encounter"].encode("utf-8") if row.get("encounter") else None
        has_fs = 1 if "fresh_seed" in row and row["fresh_seed"] is not None else 0
        fs = int(row["fresh_seed"]) if has_fs else 0
        self.frame = self._parse(
            self._lib.sim_resume_packet(self._h, b"resume_fight", orjson.dumps(row["save"]), enc, has_fs, fs)
        )
        return self.frame

    def value_map(self, save: dict) -> dict:
        self.frame = self._parse(
            self._lib.sim_resume_packet(self._h, b"value_map", orjson.dumps(save), None, 0, 0)
        )
        return self.frame

    def reseed(self, seed: int) -> dict:
        return self._parse(self._lib.sim_reseed(self._h, int(seed)))

    def send(self, command: dict) -> dict:
        cmd = command["cmd"]
        if cmd == "enable_value_boundaries":
            return self._parse(self._lib.sim_enable_value_boundaries(self._h))
        if cmd == "fight_value_boundary":
            return self._parse(self._lib.sim_fight_value_boundary(self._h, 1 if command.get("died") else 0))
        if cmd == "checkpoint":
            return {"type": "map_checkpoint", "save": self.checkpoint()}
        if cmd == "read_value_map":
            save = command["save"]
            if "public_history" in command:
                save = {**save, "spire_public_history": command["public_history"]}
            return self.value_map(save)
        if cmd == "resume_save":
            save = command["save"]
            if "public_history" in command:
                save = {**save, "spire_public_history": command["public_history"]}
            self.resume(save)
            return {"type": "resume_installed", "initialization": "act-resume-v1"}
        if cmd == "resume_fight":
            save = command["save"]
            if "public_history" in command:
                save = {**save, "spire_public_history": command["public_history"]}
            return self.resume_fight({**command, "save": save})
        if cmd == "execute_candidate":
            cands = self.frame["legal"]["candidates"]
            idx = next(i for i, c in enumerate(cands) if c["candidate_ref"] == command["candidate_ref"])
            self.frame = self._parse(self._lib.sim_step_index(self._h, idx))
            return self.frame
        if cmd == "reseed":
            return self.reseed(command["seed"])
        if cmd == "start_run":
            return self.reset(command["character"], command["seed"], command["ascension"])
        raise ValueError(f"Unsupported NativeRustEngine command: {cmd}")

    def close(self):
        if self._h:
            self._lib.sim_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# Ensure mimalloc process init inside libspire_native.so binds to the main thread
# rather than a short-lived ThreadPoolExecutor worker (e.g. FightTargets._start_hosts).
if DEFAULT_LIB.is_file() and threading.current_thread() is threading.main_thread():
    _warm_lib = _load_lib(DEFAULT_LIB)
    _warm_h = _warm_lib.sim_create(0)
    if _warm_h:
        _warm_lib.sim_destroy(_warm_h)
    del _warm_lib, _warm_h

