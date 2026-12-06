"""A10 practice rewards and selection from real, independently reseeded map entries."""
from collections import defaultdict
import gzip
import json
import math
import random
from pathlib import Path


def _wave_ruleset(wave_dir, rows):
    """Return `(has_save, ruleset)` from the first readable fight checkpoint in a wave.

    Standalone Rust saves carry `save.spire_standalone.ruleset`; `.NET` saves do not
    (`ruleset is None`). When no checkpoint file is present on disk (e.g. unit tests
    with synthetic paths), returns `(False, None)` so no filtering is applied.
    """
    for row in rows:
        raw = row.get("path")
        if not raw:
            continue
        path = Path(raw)
        if not path.is_file():
            candidate = Path(wave_dir) / raw
            if not candidate.is_file():
                continue
            path = candidate
        try:
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                data = json.load(stream)
        except (OSError, ValueError):
            return False, None
        standalone = (data.get("save") or {}).get("spire_standalone")
        return True, standalone.get("ruleset") if isinstance(standalone, dict) else None
    return False, None


def recent_entries(output, round_number):
    from main.play.fights import fight_rows

    waves_by_round = []
    results = []
    for number in range(max(1, round_number - 2), round_number + 1):
        directory = Path(output) / f"round-{number:04d}"
        for wave in sorted(directory.glob("runs-*/fights.jsonl")):
            waves_by_round.append((number, wave.parent, fight_rows(directory, wave.parent.name)))
        if number < round_number and (directory / "practice/fights.jsonl").is_file():
            results.extend(fight_rows(directory, "practice"))
    current_has_save, current_ruleset = False, None
    for number, wave_dir, rows in waves_by_round:
        if number == round_number:
            has_save, ruleset = _wave_ruleset(wave_dir, rows)
            if has_save:
                current_has_save, current_ruleset = True, ruleset
                break
    starts = []
    for number, wave_dir, rows in waves_by_round:
        if current_has_save and number < round_number:
            has_save, ruleset = _wave_ruleset(wave_dir, rows)
            if has_save and ruleset != current_ruleset:
                continue
        starts.extend(rows)
    starts.sort(key=lambda r: (r["run_id"], r["fight"]))
    return starts, results


def planned_starts(output, number, model, vocabulary, count, seed, *, use_aux=False):
    import json
    from main.play.rollout import write_run

    plan = Path(output) / f"round-{number:04d}" / "practice-starts.json"
    if plan.exists():
        saved = json.loads(plan.read_text())
        if (saved["round"], saved["seed"], saved["requested"]) != (number, seed, count):
            raise ValueError("Practice plan disagrees with the resumed round")
        return saved["starts"]
    rows, previous = recent_entries(output, number)
    values = entry_values(model, vocabulary, rows, **({"use_aux": True} if use_aux else {}))
    dense_mode = bool(getattr(getattr(model, "config", None), "dense_progress_rewards", False))
    chosen = choose_starts(values, count, seed, previous=previous, dense_mode=dense_mode)
    keys = ("path", "seed", "character", "run_id", "fight", "act", "kind", "encounter", "second_boss",
            "p_win", "public_value", "fresh_seed")
    starts = [
        {key: row[key] for key in keys} | ({"aux_p_win": row["aux_p_win"]} if "aux_p_win" in row else {})
        for row in chosen
    ]
    write_run(plan, dict(round=number, seed=seed, requested=count, eligible=len(values), starts=starts))
    return starts


def _calibrate_group(rows, *, score_key="public_value"):
    ordered = sorted(rows, key=lambda r: r[score_key])
    bins = []
    size = max(12, math.ceil(len(ordered) / 16))
    start = 0
    while start < len(ordered):
        end = min(start + size, len(ordered))
        while end < len(ordered) and ordered[end][score_key] == ordered[end - 1][score_key]:
            end += 1
        group = ordered[start:end]
        start = end
        bins.append([group, 1 + sum(not r["died"] for r in group), 2 + len(group)])
        while len(bins) > 1 and bins[-2][1] / bins[-2][2] >= bins[-1][1] / bins[-1][2]:
            right, win, count = bins.pop()
            bins[-1][0].extend(right)
            bins[-1][1] += win
            bins[-1][2] += count
    for group, wins, total in bins:
        for row in group:
            row["p_win"] = wins / total


def calibrate(rows, *, score_key="public_value"):
    """Monotone empirical win rate by entry score (`public_value` or `aux_p_win`),
    stratified by (character, act, kind) with (act, kind) and kind fallbacks (< 12 fights)."""
    if not rows:
        return
    by_char_act_kind = defaultdict(list)
    for row in rows:
        by_char_act_kind[(row.get("character"), row.get("act"), row.get("kind"))].append(row)
    small_by_act_kind = defaultdict(list)
    for (_, act, kind), group in by_char_act_kind.items():
        if len(group) >= 12:
            _calibrate_group(group, score_key=score_key)
        else:
            small_by_act_kind[(act, kind)].extend(group)
    small_by_kind = defaultdict(list)
    for (_, kind), group in small_by_act_kind.items():
        if len(group) >= 12:
            _calibrate_group(group, score_key=score_key)
        else:
            small_by_kind[kind].extend(group)
    leftover = []
    for group in small_by_kind.values():
        if len(group) >= 12:
            _calibrate_group(group, score_key=score_key)
        else:
            leftover.extend(group)
    if leftover:
        _calibrate_group(leftover, score_key=score_key)


def choose_starts(rows, count, seed, *, second_share=.1, previous=(), dense_mode=False):
    rng = random.Random(seed)
    recent = defaultdict(list)
    for row in previous:
        if row.get("act") == 3 and row.get("second_boss"):
            recent[row["encounter"]].append(int(row["died"]))
    choices = [dict(row) for row in rows if row.get("path") and row.get("public_value") is not None]
    if not choices or count <= 0:
        return []
    use_aux_calib = (not dense_mode) and all("aux_p_win" in r for r in choices)
    calibrate(choices, score_key="aux_p_win" if use_aux_calib else "public_value")
    ordinary = [row for row in choices if not row["second_boss"]]
    if ordinary:
        cutoff = min(0.05, sorted(row["p_win"] for row in ordinary)[int(.15 * len(ordinary))])
        filtered = [row for row in ordinary if row["p_win"] >= cutoff]
        if filtered:
            ordinary = filtered
    second = defaultdict(list)
    for row in choices:
        if row["act"] == 3 and row["second_boss"]:
            second[row["encounter"]].append(row)
    if not ordinary:
        ordinary = choices
    def _weights(subset):
        if dense_mode and all("aux_p_win" in r for r in subset):
            raw = [(r["aux_p_win"] * (1.0 - r["aux_p_win"])) ** 2 for r in subset]
            floor_share = 0.2
        elif use_aux_calib:
            # Tower-anchored PhaseCritic produces in-distribution aux_p_win (AUC > 0.91 on Boss/Elite).
            # Power 2 + elite boost keeps elite share aligned with its ~23% run-death share.
            kind_boost = {"boss": 2.0, "elite": 2.5}
            raw = [
                ((r["p_win"] * (1 - r["p_win"])) ** 2) * kind_boost.get(r.get("kind"), 1.0)
                for r in subset
            ]
            floor_share = 0.05
        else:
            kind_boost = {"boss": 2.0, "elite": 1.5}
            raw = [
                ((r["p_win"] * (1 - r["p_win"])) ** 3) * kind_boost.get(r.get("kind"), 1.0)
                for r in subset
            ]
            floor_share = 0.05
        total = sum(raw)
        if total > 0:
            return [floor_share / len(raw) + (1.0 - floor_share) * w / total for w in raw]
        return [1.0 / len(raw)] * len(raw)

    encounters = sorted(second)
    rates = [((1 + sum(recent[name][-100:])) / (2 + len(recent[name][-100:]))) ** 2 for name in encounters]
    second_count = math.floor(count * second_share + .5) if second else 0
    ordinary_count = count - second_count

    output = []
    for _ in range(second_count):
        encounter = rng.choices(encounters, rates)[0]
        row = rng.choice(second[encounter])
        output.append(dict(row, fresh_seed=rng.getrandbits(64)))

    by_char = defaultdict(list)
    for row in ordinary:
        by_char[row.get("character")].append(row)
    chars = sorted(by_char, key=lambda c: "" if c is None else str(c))
    if len(chars) > 1 and ordinary_count > 0:
        base, rem = divmod(ordinary_count, len(chars))
        extra = set(rng.sample(chars, rem)) if rem else set()
        for char in chars:
            subset = by_char[char]
            quota = base + (1 if char in extra else 0)
            if quota <= 0:
                continue
            w = _weights(subset)
            for row in rng.choices(subset, w, k=quota):
                output.append(dict(row, fresh_seed=rng.getrandbits(64)))
    elif ordinary_count > 0:
        w = _weights(ordinary)
        for row in rng.choices(ordinary, w, k=ordinary_count):
            output.append(dict(row, fresh_seed=rng.getrandbits(64)))
    return output


ENTRY_VALUE_BATCH = 256
# The entries are cut into chunks as if for this many workers (at most ENTRY_VALUE_BATCH
# each): a chunk is one forward pass, so the cut stays fixed whatever the number of
# processes that load the chunks.
ENTRY_VALUE_WORKERS = 8
# Processes that load the chunks, one for each if there are not more than this: reading,
# observing and collating a chunk takes a process about two seconds, and a round values
# about 17 chunks, all of which then arrive together.
ENTRY_LOAD_WORKERS = 24


def _load_entry_chunk(args):
    import gzip
    import orjson
    from main.encoding.batch import collate
    from main.network.policy import observer

    paths, vocabulary = args
    observe = observer(vocabulary)
    observations = []
    for path in paths:
        with gzip.open(path, "rb") as f:
            frame = orjson.loads(f.read())
        if "privileged" in frame:
            raise ValueError("Practice start evaluation requires a public frame")
        frame["episode_mode"] = "practice"
        observations.append(observe(frame))
    return collate(observations, vocabulary)


def _load_cached_entry_chunk(args):
    from main.data.obs_cache import ENTRY_CACHE_DIR, ObsCacheReader, pack_cached_batch

    wave_dirs, entries, vocabulary = args
    reader = ObsCacheReader(wave_dirs, subdir=ENTRY_CACHE_DIR)
    decoded = {}
    items = []
    ok_positions = []
    for pos, (ec_dir, rid, step) in enumerate(entries):
        key = (ec_dir, rid)
        if key not in decoded:
            try:
                decoded[key] = reader.read_run(rid, vocabulary, cache_dir=ec_dir)
            except Exception:
                decoded[key] = None
        run_obj = decoded[key]
        if run_obj is not None and step in run_obj.macro_pos:
            items.append((run_obj, step))
            ok_positions.append(pos)
    batch = pack_cached_batch(items, vocabulary) if items else None
    return batch, ok_positions


def entry_values(model, vocabulary, rows, *, precision=None, use_aux=False):
    from contextlib import ExitStack
    import os
    import torch
    from main.learn.loader import process_pool
    from main.play.rollout import precision_context

    waiting = [
        r for r in rows
        if (r.get("entry_cache") and r.get("entry_cache_step") is not None) or r.get("public_entry")
    ]
    if not waiting:
        return waiting
    if precision is None:
        precision = "bf16" if model.device.type == "cuda" else "fp32"

    model.eval()
    dense_mode = bool(getattr(model.config, "dense_progress_rewards", False))
    want_aux = bool(getattr(model.config, "asymmetric_value", False) and (dense_mode or use_aux))
    use_tower_anchor = bool(use_aux and not dense_mode and getattr(model.config, "asymmetric_value", False))

    def _score_batch(batch, target_rows):
        count = len(batch.lengths)
        batch = batch.to(model.device)
        with precision_context(model, precision):
            hidden = model.hidden(batch)
            states = hidden[:, 0]
        public_valid = model._public_valid(hidden, batch.lengths) if hasattr(model, "_public_valid") else None
        if want_aux:
            # In Phase 2, PhaseCritic._fused returns `state` raw when `private=None`, bypassing its
            # 2-layer cross-attention over `public`. A single constant anchor engages `self.tower`
            # over `public` without leaking any hidden information (Boss/Elite aux_p_win AUC > 0.91).
            anchor = (
                torch.tensor([[[258, 1, 1, 1]]] * count, dtype=torch.long, device=model.device)
                if use_tower_anchor
                else None
            )
            scores_t, aux_t = model.value_from_state(
                states.float(), batch.in_combat, anchor, public=hidden.float(), public_valid=public_valid, with_aux=True
            )
            scores = scores_t.tolist()
            aux_probs = torch.sigmoid(aux_t[:, 0].float()).tolist()
            for row, value, p_fight in zip(target_rows, scores, aux_probs):
                row["public_value"] = value
                row["aux_p_win"] = p_fight
        else:
            scores = model.value_from_state(
                states.float(), batch.in_combat, public=hidden.float(), public_valid=public_valid
            ).tolist()
            for row, value in zip(target_rows, scores):
                row["public_value"] = value

    # Partition into compact SPOC1 entry-cache rows vs legacy `.frame.json.gz` rows.
    cache_candidates = []
    json_rows = []
    for r in waiting:
        ec = r.get("entry_cache")
        step = r.get("entry_cache_step")
        if ec and step is not None and r.get("run_id"):
            cache_candidates.append((r, str(Path(ec).resolve()), r["run_id"], int(step)))
        elif r.get("public_entry"):
            json_rows.append(r)

    with torch.inference_mode():
        if cache_candidates:
            # Chunk into ENTRY_VALUE_BATCH slices; rows from the same run stay contiguous so
            # each worker decodes each run's SPOC1 blob only once with zero GIL contention.
            cached_chunks = []
            chunk_row_lists = []
            for start in range(0, len(cache_candidates), ENTRY_VALUE_BATCH):
                sl = cache_candidates[start : start + ENTRY_VALUE_BATCH]
                chunk_wdirs = sorted({str(Path(ec_dir).parent) for _, ec_dir, _, _ in sl})
                entries = [(ec_dir, rid, step) for _, ec_dir, rid, step in sl]
                cached_chunks.append((chunk_wdirs, entries, vocabulary))
                chunk_row_lists.append([it[0] for it in sl])

            workers = min(8, os.cpu_count() or 1, len(cached_chunks))
            with ExitStack() as loading:
                if workers > 1 and len(cache_candidates) > ENTRY_VALUE_BATCH:
                    pool = loading.enter_context(process_pool(workers))
                    loaded = pool.map(_load_cached_entry_chunk, cached_chunks)
                else:
                    loaded = map(_load_cached_entry_chunk, cached_chunks)
                for chunk_rows, (batch, ok_positions) in zip(chunk_row_lists, loaded):
                    if batch is not None:
                        _score_batch(batch, [chunk_rows[p] for p in ok_positions])
                    if len(ok_positions) < len(chunk_rows):
                        ok_set = set(ok_positions)
                        for idx, row in enumerate(chunk_rows):
                            if idx not in ok_set and row.get("public_entry"):
                                json_rows.append(row)

        if json_rows:
            paths = [r["public_entry"] for r in json_rows]
            chunk_size = min(
                ENTRY_VALUE_BATCH,
                max(16, math.ceil(len(paths) / max(1, min(ENTRY_VALUE_WORKERS, os.cpu_count() or 1)))),
            )
            chunks = [(paths[i : i + chunk_size], vocabulary) for i in range(0, len(paths), chunk_size)]
            workers = min(ENTRY_LOAD_WORKERS, os.cpu_count() or 1, len(chunks))
            offset = 0
            with ExitStack() as loading:
                if workers > 1 and len(paths) > 32:
                    pool = loading.enter_context(process_pool(workers))
                    # In order, each as soon as it is loaded: the forward passes of the first
                    # chunks run while the later ones are still loading.
                    batches = pool.map(_load_entry_chunk, chunks)
                else:
                    batches = map(_load_entry_chunk, chunks)
                for batch in batches:
                    count = len(batch.lengths)
                    _score_batch(batch, json_rows[offset : offset + count])
                    offset += count
    return waiting
