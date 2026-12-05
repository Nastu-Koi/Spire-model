"""Two decision clocks over the same native reward ledger."""
from collections import defaultdict
from contextlib import ExitStack, closing
from dataclasses import dataclass
import math
import random
from statistics import fmean, pstdev

from main.env.dist import all_gather_object, barrier, current_context
from main.env.rewards import DENSE_REWARD_VERSION, GAE_REWARD_VERSION
from main.env.value_boundaries import value_target_version

@dataclass
class Target:
    value: float
    advantage: float
    target: float
    combat: bool
    act: int
    last: bool = False
    tail_weight: float = 0.
    character: str | None = None
    practice: bool = False


def trajectory(macros, *, bootstrap=0.0, lam=.95, practice=False, fight_targets=None, character=None):
    """Compute raw targets. A truncated segment supplies the next map's value."""
    if not math.isfinite(bootstrap) or not 0 <= lam <= 1:
        raise ValueError("Invalid segment bootstrap or GAE lambda")
    n = len(macros)
    values = [float(m["sampled_value"]) for m in macros] + [bootstrap]
    rewards = [float(m["reward"]) for m in macros]
    if not all(map(math.isfinite, values + rewards)):
        raise ValueError("Non-finite sampled reward or value")
    if fight_targets is not None and not all(map(math.isfinite, fight_targets.values())):
        raise ValueError("Non-finite combat endpoint")
    # Each prefix difference accounts for every intervening reward exactly once.
    cumulative = [0.]
    for reward in rewards:
        cumulative.append(cumulative[-1] + reward)
    rows = [None] * n
    next_outside = boundary = n
    outside_carry = 0.
    for i in reversed(range(n)):
        macro = macros[i]
        fight = macro.get("fight")
        combat = fight is not None
        last = False
        if combat:
            last = i + 1 == n or macros[i + 1].get("fight") != fight
            end = boundary if last else i + 1
            carry = 0. if last else rows[end].advantage
        else:
            end, carry = next_outside, outside_carry
        delta = cumulative[end] - cumulative[i] + values[end] - values[i]
        if combat and fight_targets is not None:
            delta = (fight_targets[fight] if last else values[i + 1]) - values[i]
        adv = delta + lam * carry
        weight = 0.
        if combat and not practice and fight_targets is None:
            weight = 1. if last else lam * rows[end].tail_weight
        rows[i] = Target(values[i], adv, values[i] + adv, combat, macro["act"], last, weight, character, practice)
        if not combat:
            next_outside, outside_carry = i, adv
        if combat or macro["phase"] == "map":
            boundary = i
    return rows


def normalize(runs, *, act_stratified=False, min_act_group=16):
    """Balance combat tails by act, then center per (character, phase, practice[, act])
    and scale by within-group std (per (phase, practice, act) when `act_stratified=True`)."""
    tails = defaultdict(list)
    phases = defaultdict(list)
    for rows in runs.values():
        for row in rows:
            if row.last and row.tail_weight:
                tails[row.act].append(row.advantage)
            phases[row.combat].append(row)
    offsets = {act: fmean(vals) for act, vals in tails.items()}
    stats = {}
    for combat, rows in phases.items():
        for row in rows:
            correction = row.tail_weight * offsets.get(row.act, 0.)
            row.advantage -= correction
            row.target -= correction
        by_group = defaultdict(list)
        for row in rows:
            by_group[(row.character, row.practice)].append(row)
        group_means = {key: fmean(r.advantage for r in group) for key, group in by_group.items()}
        if act_stratified:
            by_act_char = defaultdict(list)
            for row in rows:
                by_act_char[(row.character, row.practice, row.act)].append(row)
            act_char_means = {
                key: fmean(r.advantage for r in group)
                for key, group in by_act_char.items()
                if len(group) >= min_act_group
            }
            centered = [
                r.advantage - act_char_means.get((r.character, r.practice, r.act), group_means[(r.character, r.practice)])
                for r in rows
            ]
            by_act_prac = defaultdict(list)
            for r, val in zip(rows, centered):
                by_act_prac[(r.practice, r.act)].append(val)
            global_sd = pstdev(centered)
            act_sds = {
                key: pstdev(vals)
                for key, vals in by_act_prac.items()
                if len(vals) >= min_act_group
            }
            mean = fmean(r.advantage for r in rows)
            phase_name = "combat" if combat else "outside"
            phase_stats = dict(
                count=len(rows),
                mean=mean,
                std=global_sd,
                act_stds={f"{'practice' if p else 'run'}:act{a}": round(sd, 5) for (p, a), sd in sorted(act_sds.items())},
            )
            named = {
                char: group_means[(char, False)]
                for char in sorted(c for c, prac in group_means if c is not None and not prac)
            }
            if named:
                phase_stats["character_means"] = named
            stats[phase_name] = phase_stats
            for r, value in zip(rows, centered):
                sd = act_sds.get((r.practice, r.act), global_sd)
                r.advantage = value / sd if sd > 1e-8 else 0.
            continue
        centered = [r.advantage - group_means[(r.character, r.practice)] for r in rows]
        mean = fmean(r.advantage for r in rows)
        sd = pstdev(centered)
        phase_name = "combat" if combat else "outside"
        phase_stats = dict(count=len(rows), mean=mean, std=sd)
        named = {
            char: group_means[(char, False)]
            for char in sorted(c for c, prac in group_means if c is not None and not prac)
        }
        if named:
            phase_stats["character_means"] = named
        stats[phase_name] = phase_stats
        for r, value in zip(rows, centered):
            r.advantage = value / sd if sd > 1e-8 else 0.
    return dict(last_combat_offset=offsets, phases=stats)


def select_batch(runs, size, seed):
    """Draw distinct decisions after computing targets on the complete episodes."""
    keys = [(key, index) for key in sorted(runs) for index in range(len(runs[key]))]
    if size is None:
        return set(keys)
    if not 0 < size <= len(keys):
        raise ValueError(f"Need {size} distinct PPO decisions, collected {len(keys)}")
    return set(random.Random(seed).sample(keys, size))


def price(waves, *, model, vocabulary, size=None, seed=None, engine_root=None, scorer=None, dist_ctx=None,
          act_stratified=False):
    from main.learn.combat_targets import FightTargets
    from main.play.rollout import policy_digest
    with ExitStack() as stack:
        stack.callback(model.train, model.training)
        model.eval()
        if scorer is None:
            from main.env.engine import AlphaEngine
            factory = None if engine_root is None else lambda: AlphaEngine(root=engine_root, privileged=True)
            scorer = FightTargets(model, vocabulary, stack, engine_factory=factory)
        digest = policy_digest(model) if hasattr(model, "state_dict") else None
        return _price(waves, size, seed, scorer, reward_version=model.config.reward_version, dist_ctx=dist_ctx,
                      act_stratified=act_stratified, policy_digest_str=digest)


# Processes that decode the waves' shards for their scalars: a round has about 20 shards,
# a shard takes about 2 s, and each process holds one decoded shard at a time.
DECODE_WORKERS = 16


GAE_SCALARS_FILE = "gae-scalars.jsonl.gz"

# Above this per-epoch decision count, re-stream each PPO epoch instead of holding all
# /dev/shm-backed Replay tensors in `cached` across epochs (393k decisions at 262k batch
# would otherwise pin >32 GB in /dev/shm simultaneously).
MAX_CACHED_EPOCH_DECISIONS = 200_000


def _extract_run_scalars(run, reward_version):
    key = run["run_id"]
    if run["reward_version"] != reward_version:
        raise ValueError(f"Duplicate episode or incompatible rewards in {key}")
    if run.get("value_target_version") != value_target_version(reward_version):
        raise ValueError("PPO combat labels and frozen outside critic must use the same target contract")
    practice_mode = run.get("outcome") in ("practice_win", "practice_loss")
    frame = None
    if run.get("victory") is None and not practice_mode:
        frame = run.get("bootstrap_frame")
        if run.get("outcome") != "reached" or frame is None:
            raise ValueError("A truncated trajectory needs the next map frame")
    macros = [
        dict(
            act=m["act"],
            phase=m.get("phase"),
            fight=m.get("fight"),
            reward=m["reward"],
            sampled_value=m["sampled_value"],
        )
        for m in run["macros"]
    ]
    fights = sorted({m["fight"] for m in macros if m["fight"] is not None})
    boundaries = {f: run["value_boundaries"][str(f)] for f in fights}
    return key, run.get("character"), macros, practice_mode, frame, boundaries


def _read_wave_shard(args):
    from main.data.shards import RunShards
    path, names, reward_version = args
    shards = RunShards(path)
    return [_extract_run_scalars(run, reward_version) for run in shards.runs(names)]


def _read_wave_scalars(path, expected_ids, reward_version):
    """Fast path: read compact GAE scalar summaries written alongside shards when complete."""
    import gzip
    from pathlib import Path
    import orjson

    scalar_path = Path(path) / GAE_SCALARS_FILE
    if not scalar_path.is_file() or scalar_path.stat().st_size == 0:
        return None
    by_id = {}
    with gzip.open(scalar_path, "rb") as stream:
        for line in stream:
            if line:
                row = orjson.loads(line)
                by_id[row["run_id"]] = row
    if len(by_id) < len(expected_ids) or not all(rid in by_id for rid in expected_ids):
        return None
    return [_extract_run_scalars(by_id[rid], reward_version) for rid in expected_ids]


def _fight_outcome(record):
    """(won, hp_delta_frac) for the training-only auxiliary combat outcome head."""
    entry = record["entry"]
    hp_delta = (record["exit_hp"] - entry["current_hp"]) / entry["max_hp"]
    return float(not record["died"]), round(max(-1., min(1., hp_delta)), 6)


def _precomputed_fight_target(record, *, expected_digest, reward_version):
    """Return the precomputed combat boundary delta when `record` carries inline outside
    values computed by the exact same `policy_digest`, or `None` to fall back to `FightTargets`."""
    if not expected_digest or record.get("valued_policy_digest") != expected_digest:
        return None
    from main.env.rewards import terminal_rewards

    died = bool(record["died"])
    final = bool(record["final"])
    if not died and not final and record.get("same_resources"):
        return 0.0
    v_before = record.get("v_before")
    if v_before is None:
        return None
    v_before = float(v_before)
    low, high = (0., math.inf) if reward_version == DENSE_REWARD_VERSION else (-1., 1.)
    if not (math.isfinite(v_before) and low <= v_before <= high):
        raise ValueError(f"Outside values must be finite and within the {reward_version} scale")
    win, death = terminal_rewards(reward_version)
    if died:
        endpoint = death
    elif final:
        endpoint = win
    else:
        v_after = record.get("v_after")
        if v_after is None:
            return None
        v_after = float(v_after)
        if not (math.isfinite(v_after) and low <= v_after <= high):
            raise ValueError(f"Outside values must be finite and within the {reward_version} scale")
        endpoint = v_after
    delta = endpoint - v_before
    if not math.isfinite(delta):
        raise ValueError("Non-finite combat boundary valuation")
    return delta


def _distributed_scores(ctx, scorer, fight_items, bootstraps):
    from torch.distributed import scatter_object_list

    world = ctx.world_size
    slices = [(fight_items[r::world], bootstraps[r::world]) for r in range(world)] if ctx.is_main else None
    local = [None]
    scatter_object_list(local, slices, src=0)
    fights, frames = local[0]
    if not fights:
        values = []
    elif hasattr(scorer, "score_parts"):
        if hasattr(scorer, "start"):
            scorer.start()
        values = scorer.score_parts([fights])
    elif hasattr(scorer, "score_many"):
        values = scorer.score_many(fights)
    else:
        values = [scorer.score(record) for record in fights]
    boots = scorer.map_values(frames) if frames else []
    gathered = all_gather_object((values, boots), ctx)
    if ctx.is_main:
        fight_values = [None] * len(fight_items)
        boot_values = [None] * len(bootstraps)
        for rank, (values, boots) in enumerate(gathered):
            fight_values[rank::world] = values
            boot_values[rank::world] = boots
        return fight_values, boot_values


def _price(waves, size, seed, scorer, *, reward_version=GAE_REWARD_VERSION, dist_ctx=None, act_stratified=False,
           policy_digest_str=None):
    """Targets remain on their native reward scale across all waves in an update."""
    import os
    from main.data.shards import RunShards
    from main.learn.advantage import write
    from main.learn.loader import process_pool

    ctx = dist_ctx or current_context()
    if ctx.is_distributed:
        if not ctx.is_main:
            _distributed_scores(ctx, scorer, None, None)
            barrier(ctx)
            return {}

    jobs = []
    fast_waves = []
    for name, path in waves.items():
        run_shards = RunShards(path)
        expected_ids = [row["run_id"] for row in run_shards.rows]
        fast = _read_wave_scalars(path, expected_ids, reward_version) if expected_ids else None
        if fast is not None:
            fast_waves.append((name, fast))
        else:
            for names in run_shards.window_names(shards=1):
                jobs.append((name, path, names))
    workers = min(DECODE_WORKERS, os.cpu_count() or 1, len(jobs))
    shards = [(p, n, reward_version) for _, p, n in jobs]
    if jobs and not ctx.is_distributed and hasattr(scorer, "start"):
        # The engines start while the shards are decoded.
        scorer.start()

    runs, by_wave = {}, {name: [] for name in waves}
    wave_runs = []
    bootstraps = []
    fight_values = []
    to_score_slots = []
    to_score_items = []
    fight_outcomes = {}
    seen_keys = set()

    def _consume(name, shard_runs):
        first = len(to_score_items)
        for key, character, macros, practice_mode, frame, boundaries in shard_runs:
            if key in seen_keys:
                raise ValueError(f"Duplicate episode or incompatible rewards in {key}")
            seen_keys.add(key)
            boot_slot = None
            if frame is not None:
                boot_slot = len(bootstraps)
                bootstraps.append(frame)
            fight_slots = {}
            outcomes = {}
            for f, rec in boundaries.items():
                slot = len(fight_values)
                fight_slots[f] = slot
                pre = _precomputed_fight_target(
                    rec, expected_digest=policy_digest_str, reward_version=reward_version
                )
                fight_values.append(pre)
                if pre is None:
                    to_score_slots.append(slot)
                    to_score_items.append(rec)
                outcomes[f] = _fight_outcome(rec)
            fight_outcomes[key] = {i: outcomes[m["fight"]] for i, m in enumerate(macros) if m["fight"] in outcomes}
            wave_runs.append((key, character, macros, practice_mode, boot_slot, fight_slots))
            by_wave[name].append(key)
        return to_score_items[first:]

    def parts():
        """The unvalued fight records of each shard in order, as soon as it is decoded."""
        for name, shard_runs in fast_waves:
            chunk = _consume(name, shard_runs)
            if chunk:
                yield chunk
        if not jobs:
            return
        with ExitStack() as decoding:
            if workers > 1:
                pool = decoding.enter_context(process_pool(workers))
                decoded = pool.map(_read_wave_shard, shards)
            else:
                decoded = map(_read_wave_shard, shards)
            for (name, _, _), shard_runs in zip(jobs, decoded):
                chunk = _consume(name, shard_runs)
                if chunk:
                    yield chunk

    with closing(parts()) as decoded:
        if ctx.is_distributed:
            for _ in decoded:
                pass
            scored_values, boot_values = _distributed_scores(ctx, scorer, to_score_items, bootstraps)
        elif hasattr(scorer, "score_parts"):
            # Only start and run map-reading engines when at least one unvalued fight exists.
            first_part = next(decoded, None)
            if first_part is not None:
                if hasattr(scorer, "start"):
                    scorer.start()
                def _nonempty():
                    yield first_part
                    yield from decoded
                scored_values = scorer.score_parts(_nonempty())
            else:
                scored_values = []
        else:
            for _ in decoded:
                pass
            scored_values = (
                scorer.score_many(to_score_items)
                if hasattr(scorer, "score_many")
                else [scorer.score(rec) for rec in to_score_items]
            ) if to_score_items else []
    for slot, value in zip(to_score_slots, scored_values, strict=True):
        fight_values[slot] = value
    if not ctx.is_distributed:
        boot_values = scorer.map_values(bootstraps) if bootstraps else []
    for key, character, macros, practice_mode, boot_slot, fight_slots in wave_runs:
        bootstrap = 0. if boot_slot is None else boot_values[boot_slot]
        labels = {f: fight_values[slot] for f, slot in fight_slots.items()}
        runs[key] = trajectory(macros, bootstrap=bootstrap, fight_targets=labels, practice=practice_mode, character=character)
    chosen = select_batch(runs, size, seed)
    stats = normalize({key: [row for i, row in enumerate(rows) if (key, i) in chosen]
                       for key, rows in runs.items()}, act_stratified=act_stratified)
    result = {}
    for name, ids in by_wave.items():
        samples = {key: [(i, row.value, row.advantage) for i, row in enumerate(runs[key]) if (key, i) in chosen] for key in ids}
        targets = {key: [(i, row.target) for i, row in enumerate(runs[key]) if (key, i) in chosen] for key in ids}
        aux = {
            key: [[i, *fight_outcomes[key][i]] for i, _ in enumerate(runs[key]) if (key, i) in chosen and i in fight_outcomes[key]]
            for key in ids
        }
        aux = {key: entries for key, entries in aux.items() if entries}
        method = ("two-chain-gae-dense-progress-v1" if reward_version == DENSE_REWARD_VERSION
                  else "two-chain-gae-terminal-win-v3")
        result[name] = write(waves[name], {"method": method, **stats}, samples, targets=targets, aux=aux)
    if ctx.is_distributed:
        barrier(ctx)
    return result


def _partition_table(data, table, world_size, pack_size):
    if len(table) % (world_size * pack_size):
        raise ValueError("Each PPO rank needs an equal number of full packs")
    run_order = {row["run_id"]: (row.get("root", 0), row["shard"], row.get("line", i))
                 for i, row in enumerate(data.rows)}
    keys = sorted(table, key=lambda k: (run_order.get(k[0], (999999, "", 0)), k[0], k[1]))
    chunk = len(keys) // world_size
    return [set(keys[r * chunk:(r + 1) * chunk]) for r in range(world_size)]


def fit_epochs(learner, waves, *, epochs, clip, window_shards, seed=None, target_kl=None, on_epoch_end=None,
               dist_ctx=None):
    """Replay one selected batch for `epochs` passes, packing from shards once on epoch 1."""
    from dataclasses import replace
    from main.data.shards import RunShards
    from main.learn import advantage
    from main.learn.clipped import Clipped, with_advantages
    from main.learn.loader import _release_shared, stream

    if type(epochs) is not int or epochs < 1:
        raise ValueError("PPO requires a positive epoch count")
    ctx = dist_ctx or getattr(learner, "dist_ctx", None) or current_context()
    cfg = learner.config
    paths = list(waves.values())
    data = RunShards(paths)
    table = advantage.read(paths)
    targets = {key: value for path in paths for key, value in advantage.read_targets(path).items()}
    aux_targets = {key: value for path in paths for key, value in advantage.read_aux(path).items()}
    step_size = min(cfg.ppo_step_size, cfg.ppo_batch_size)
    size = len(table)
    if (
        size < cfg.ppo_batch_size
        or targets.keys() != table.keys()
        or size % step_size
        or step_size % cfg.logical_batch_size
    ):
        raise ValueError("PPO requires one value target and advantage per selected decision")
    steps = size // step_size
    # Smaller logical chunks feed more parallel loader workers on small diagnostic batches;
    # full 32k runs keep logical_batch_size=1024 so GPU microbatches reach full size.
    pack_size = (
        min(cfg.logical_batch_size, 512)
        if cfg.loader_workers and size <= 4096 and step_size % 512 == 0
        else cfg.logical_batch_size
    )
    stream_cfg = cfg if pack_size == cfg.logical_batch_size else replace(cfg, logical_batch_size=pack_size)
    weights = dict.fromkeys(data.source_counts, 1 / size)
    if ctx.is_distributed:
        if step_size % (pack_size * ctx.world_size):
            raise ValueError("PPO step size must be divisible by pack size times world size")
        rank_keys = _partition_table(data, table, ctx.world_size, pack_size)[ctx.rank]
        if seed is not None:
            seed = f"{seed}:rank{ctx.rank}"
    else:
        rank_keys = set(table)
    local_accumulate = step_size // (pack_size * ctx.world_size)
    weigh = with_advantages(table, "two_chain", 1., targets=targets, aux=aux_targets or None)
    cached = [] if epochs > 1 and size <= MAX_CACHED_EPOCH_DECISIONS else None
    order = None
    rng = random.Random(seed) if seed is not None else random
    reports = []

    try:
        for epoch in range(epochs):
            seen = set()
            if epoch == 0 or cached is None:
                replay = stream(data, learner.vocabulary, stream_cfg, window_shards=window_shards, shuffle=True,
                                weights=weights, include=rank_keys)

                def logicals():
                    try:
                        for batch in replay:
                            items = [(s.run_id, s.index) for part, _ in batch for s in part]
                            if (len(items) != pack_size or len(set(items)) != len(items)
                                or seen.intersection(items) or not set(items).issubset(rank_keys)):
                                raise ValueError("Incomplete or duplicate decision in PPO replay")
                            seen.update(items)
                            weighted = weigh(batch)[0]
                            batch = None
                            if cached is not None:
                                cached.append(weighted)
                            yield weighted
                            weighted = None
                    finally:
                        replay.close()
            else:
                order = list(cached)
                rng.shuffle(order)

                def logicals():
                    for batch in order:
                        for part, _ in batch:
                            seen.update((s.run_id, s.index) for s in part)
                        yield batch

            updates = learner.updates
            objective = Clipped(None, clip=clip, kl=0., joint=True)
            with closing(logicals()) as batches:
                report = learner.fit(batches, total=size, objective=objective, accumulate=local_accumulate)
            skipped = int(report.get("nonfinite_skipped", 0))
            if (
                seen != rank_keys
                or report["samples"] != size
                or learner.updates + skipped != updates + steps
                or learner.updates <= updates
            ):
                raise ValueError("PPO epoch did not apply complete finite optimizer steps")
            summary = objective.summary()
            approx_kl = summary["approx_kl"]
            early_stopped = bool(target_kl is not None and target_kl > 0 and approx_kl > 1.5 * target_kl)
            report["distinct_decisions"] = size
            report["optimizer_steps"] = learner.updates - updates
            report["entropy_by_phase"] = summary["entropy_by_phase"]
            report["approx_kl"] = round(approx_kl, 6)
            report["early_stopped"] = early_stopped
            report["online_ev_by_phase"] = summary.get("online_ev_by_phase", {})
            if "aux_combat" in summary:
                report["aux_combat"] = summary["aux_combat"]
            readout = learner.model.readout_weights() if hasattr(learner.model, "readout_weights") else None
            if readout is not None:
                report["readout_weights"] = readout
            reports.append(report)
            if early_stopped:
                break
            if on_epoch_end is not None and epoch + 1 < epochs:
                if epoch == 0:
                    _release_shared()
                on_epoch_end(epoch, report)
    finally:
        order = None
        if cached is not None:
            cached.clear()
        _release_shared()
    return reports


def fit_epoch(learner, waves, *, clip, window_shards):
    """Replay one complete selected batch once, applying one optimizer step per ppo_step_size."""
    return fit_epochs(learner, waves, epochs=1, clip=clip, window_shards=window_shards)[0]
