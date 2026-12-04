"""Detached value-head fitting and student held-out diagnostics."""

import copy
import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from main.data.shards import RunShards
from main.learn.loader import stream
from main.learn.segments import RETURNS, read_waves
from main.network import ema
from main.network.model import PolicyNetwork
from main.play.rollout import precision_context

RATE = 2e-4
READ_BATCH = 512
FIT_BATCH = 128
FIT_WINDOW = 8
FIT_MAX_EPOCHS = 12
GAIN = 0.005
WARMUP_MIN_OUTSIDE_EV = 0.30
WARMUP_MIN_COMBAT_EV = 0.25


def fight_keys(shards):
    from main.play import digests

    allowed = shards.identities
    fight = digests.FIELDS.index("fight")
    found = set()
    for directory in shards.directories:
        path = directory / digests.FILE
        if path.exists():
            for run in digests.entries(path):
                if run["run_id"] in allowed:
                    found.update(
                        (run["run_id"], row[0]) for row in run["decisions"] if row[fight]
                    )
    return found


class Values:
    """A detached head on the current policy, with its own recoverable optimizer."""

    def __init__(self, path, model, config, device, *, restore=True):
        if not isinstance(model, PolicyNetwork):
            raise TypeError(
                "Values requires the current shared policy, not a separate model config"
            )
        self.path, self.model, self.config, self.device = (
            Path(path),
            model.to(device),
            config,
            device,
        )
        self.asymmetric = model.config.asymmetric_value
        self.format = "detached-value-v6"
        if self.asymmetric:
            self.format = "phase-win-value-v2" if model.config.outside_win_probability else "phase-private-value-v1"
        self.net = model.value_head
        self.head = getattr(model, "value_optimizer", None) or torch.optim.AdamW(
            self.net.parameters(), lr=RATE, weight_decay=0.01
        )
        self.steps = getattr(model, "value_steps", 0)
        if restore and self.path.is_file():
            saved = torch.load(self.path, map_location=device, weights_only=True)
            if saved.get("format") != self.format:
                raise ValueError("Incompatible value state")
            self.net.load_state_dict(saved["head"])
            self.head.load_state_dict(saved["optimizer"])
            self.steps = saved["steps"]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stage = self.path.with_suffix(".tmp")
        torch.save(
            dict(
                format=self.format,
                head=self.net.state_dict(),
                optimizer=self.head.state_dict(),
                steps=self.steps,
            ),
            stage,
        )
        stage.replace(self.path)

    def parameters(self):
        return sum(p.numel() for p in self.net.parameters())

    @torch.no_grad()
    def read(self, shards, vocabulary, *, skip=()):
        part = replace(self.config, logical_batch_size=READ_BATCH)
        table = {}
        training = self.model.training
        self.model.eval()
        try:
            for logical in stream(
                shards,
                vocabulary,
                part,
                window_shards=8,
                shuffle=False,
                skip=set(skip) if self.asymmetric else fight_keys(shards).union(skip),
                first_only=True,
            ):
                for micro, prepared in logical:
                    if prepared is None:
                        continue
                    with precision_context(self.model, self.config.precision):
                        values = (
                            self.model.values(prepared.to(self.device), warmup=True)
                            .float()
                            .cpu()
                            .tolist()
                        )
                    for item, value in zip(micro, values, strict=True):
                        if self.asymmetric or not item.fight:
                            table[item.run_id, item.index] = value
        finally:
            self.model.train(training)
        return table

    def fit(self, shards, vocabulary, returns, *, max_epochs=FIT_MAX_EPOCHS, phase=None, aux_targets=None, batch_size=FIT_BATCH):
        part = replace(self.config, logical_batch_size=READ_BATCH)
        training = self.model.training
        self.model.eval()
        state_chunks, target_list, run_ids = [], [], []
        private_rows, public_rows, phases, aux_list = [], [], [], []
        # Extract present-policy hidden states once; never cached across policy updates.
        try:
            with torch.no_grad():
                for logical in stream(
                    shards,
                    vocabulary,
                    part,
                    window_shards=FIT_WINDOW,
                    shuffle=False,
                    skip=() if self.asymmetric else fight_keys(shards),
                    first_only=True,
                    combat=(phase == "combat") if phase is not None else None,
                ):
                    for micro, prepared in logical:
                        if prepared is None:
                            continue
                        keep = [i for i, item in enumerate(micro) if (self.asymmetric or not item.fight)
                                and (phase is None or bool(item.fight) == (phase == "combat"))]
                        if not keep:
                            continue
                        gpu_prep = prepared.to(self.device)
                        with precision_context(self.model, self.config.precision):
                            hidden = self.model.hidden(gpu_prep.batch)
                            first_hidden = hidden.index_select(0, gpu_prep.first)
                            states = first_hidden[:, 0].detach().float()
                        lengths = gpu_prep.batch.lengths.index_select(0, gpu_prep.first).tolist()
                        if len(keep) != len(micro):
                            idx = torch.tensor(keep, dtype=torch.long, device=self.device)
                            states = states.index_select(0, idx)
                        state_chunks.append(states)
                        for i in keep:
                            item = micro[i]
                            if self.asymmetric:
                                phases.append(item.fight)
                                private = prepared.privileged
                                private_rows.append(private[i][private[i, :, 0] != 0].detach().cpu() if private is not None
                                                    else torch.empty((0, 4), dtype=torch.long))
                                public_rows.append(first_hidden[i, :lengths[i]].detach().to(device="cpu", dtype=torch.bfloat16))
                                aux_list.append(aux_targets.get((item.run_id, item.index)) if aux_targets is not None else None)
                            target_list.append(returns[item.run_id] if phase is None else returns[item.run_id, item.index])
                            run_ids.append(item.run_id)
        finally:
            self.model.train(training)

        count = len(target_list)
        by_phase = {}
        if self.asymmetric:
            combat_count = sum(bool(fight) for fight in phases)
            by_phase["decisions_by_phase"] = dict(combat=combat_count, outside=count - combat_count)
        if not count:
            return dict(mse=0.0, steps=0, decisions=0, epochs=0, **by_phase)

        all_states = torch.cat(state_chunks, dim=0)
        phase_tensor = torch.tensor(phases, dtype=torch.bool, device=self.device)
        has_any_aux = bool(self.asymmetric and aux_targets and any(a is not None for a in aux_list))

        def predict(indices, *, with_aux=False):
            states = all_states.index_select(0, indices)
            if not self.asymmetric:
                return self.net(states)
            rows = indices.tolist()
            z = torch.nn.utils.rnn.pad_sequence([private_rows[i] for i in rows], batch_first=True).to(states.device)
            pub_list = [public_rows[i] for i in rows]
            pub_lens = torch.tensor([len(p) for p in pub_list], dtype=torch.long, device=states.device)
            pub = torch.nn.utils.rnn.pad_sequence(pub_list, batch_first=True).to(device=states.device, dtype=torch.float32)
            pub_valid = torch.arange(pub.shape[1], device=states.device)[None, :] < pub_lens[:, None]
            flags = phase_tensor.index_select(0, indices)
            return self.model.value_from_state(
                states, flags, z if z.shape[1] else None, public=pub, public_valid=pub_valid, with_aux=with_aux
            )
        all_targets = torch.tensor(target_list, dtype=torch.float32, device=self.device)
        del state_chunks

        distinct_runs = sorted(
            set(run_ids),
            key=lambda r: hashlib.sha256(f"value-fit-val:{r}".encode()).hexdigest(),
        )
        use_holdout = max_epochs > 1 and len(distinct_runs) >= 10
        if use_holdout:
            val_runs = set(distinct_runs[: max(1, len(distinct_runs) // 10)])
            train_idx = torch.tensor(
                [i for i, r in enumerate(run_ids) if r not in val_runs],
                dtype=torch.long,
                device=self.device,
            )
            val_idx = torch.tensor(
                [i for i, r in enumerate(run_ids) if r in val_runs],
                dtype=torch.long,
                device=self.device,
            )
            epochs = max_epochs
        else:
            train_idx = torch.arange(count, dtype=torch.long, device=self.device)
            val_idx = None
            epochs = 1

        generator = torch.Generator(device="cpu")
        generator.manual_seed((self.steps * 1315423911 + count) & 0x7FFFFFFF)
        best_val = float("inf")
        best_snapshot = None
        stale_epochs = 0
        steps = 0
        last_train_mse = 0.0
        epochs_run = 0

        self.net.train()
        try:
            for epoch in range(epochs):
                perm = torch.randperm(len(train_idx), generator=generator).to(self.device)
                order = train_idx.index_select(0, perm)
                epoch_loss = torch.zeros((), dtype=torch.float64, device=self.device)
                for start in range(0, len(order), batch_size):
                    batch_idx = order[start : start + batch_size]
                    self.head.zero_grad(set_to_none=True)
                    out = predict(batch_idx, with_aux=has_any_aux)
                    if has_any_aux:
                        predicted, aux_pred = out
                    else:
                        predicted, aux_pred = out, None
                    target = all_targets.index_select(0, batch_idx)
                    mse_loss = (predicted - target).square().mean()
                    loss = mse_loss
                    if aux_pred is not None:
                        rows = batch_idx.tolist()
                        mask = torch.tensor([aux_list[i] is not None for i in rows], device=self.device)
                        if mask.any():
                            win_t = torch.tensor([aux_list[i][0] if aux_list[i] is not None else 0.0 for i in rows], dtype=torch.float32, device=self.device)
                            hp_t = torch.tensor([aux_list[i][1] if aux_list[i] is not None else 0.0 for i in rows], dtype=torch.float32, device=self.device)
                            win_bce = torch.nn.functional.binary_cross_entropy_with_logits(aux_pred[:, 0].float(), win_t, reduction="none")
                            hp_mse = (aux_pred[:, 1].float().tanh() - hp_t).square()
                            loss = loss + (0.1 * (win_bce + hp_mse) * mask).sum() / mask.sum().clamp_min(1)
                    loss.backward()
                    if phase is not None:
                        # AdamW also updates parameters with zero gradients.
                        # Outside uses public state only; combat trains combat/aux heads and the privileged tower.
                        for name, parameter in self.net.named_parameters():
                            is_outside = name.startswith(("outside.", "outside_"))
                            if (phase == "combat" and is_outside) or (phase == "outside" and not is_outside):
                                parameter.grad = None
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, error_if_nonfinite=True)
                    self.head.step()
                    ema.update(self.model)
                    epoch_loss += mse_loss.detach() * len(batch_idx)
                    steps += 1
                epochs_run = epoch + 1
                last_train_mse = float(epoch_loss.item() / max(len(order), 1))
                if val_idx is not None:
                    self.net.eval()
                    with torch.no_grad():
                        val_chunks = []
                        for start in range(0, len(val_idx), READ_BATCH):
                            part_idx = val_idx[start : start + READ_BATCH]
                            val_chunks.append(predict(part_idx))
                        val_pred = torch.cat(val_chunks, dim=0)
                        val_mse = float(
                            (val_pred - all_targets.index_select(0, val_idx))
                            .square()
                            .mean()
                            .item()
                        )
                    self.net.train()
                    if val_mse + 1e-6 < best_val:
                        best_val = val_mse
                        stale_epochs = 0
                        best_snapshot = (
                            copy.deepcopy(self.net.state_dict()),
                            copy.deepcopy(self.head.state_dict()),
                            copy.deepcopy(getattr(self.model, "ema", None)),
                            steps,
                            last_train_mse,
                            epochs_run,
                        )
                    else:
                        stale_epochs += 1
                        if stale_epochs >= 2:
                            break
        finally:
            self.net.train(training)

        if best_snapshot is not None:
            head_state, opt_state, shadow, steps, last_train_mse, epochs_run = best_snapshot
            self.net.load_state_dict(head_state)
            self.head.load_state_dict(opt_state)
            if shadow is not None:
                self.model.ema = shadow

        self.head.zero_grad(set_to_none=True)
        self.steps += steps
        self.model.value_steps = self.steps
        report = dict(
            mse=round(last_train_mse, 5),
            steps=steps,
            decisions=count,
            epochs=epochs_run,
            **by_phase,
        )
        if best_snapshot is not None:
            report["val_mse"] = round(best_val, 5)
        return report


def value_reader(checkpoint, model, vocabulary):
    if checkpoint:
        raise ValueError(
            "Value uses the current shared backbone; separate value vocabulary is unsupported"
        )
    return model, vocabulary


def gae(values, outcome, lam):
    """The advantages of one run's decisions: `values` their V, `outcome` the run's return,
    its only reward. δ_t = V_{t+1} − V_t, the last with the outcome; A_t = Σ λ^k δ_{t+k}.
    """
    found = [0.0] * len(values)
    following, running = outcome, 0.0
    for place in range(len(values) - 1, -1, -1):
        running = following - values[place] + lam * running
        found[place] = running
        following = values[place]
    return found


def explained(returns, values):
    """1 − Var(R − V) / Var(R)."""
    returns, values = np.asarray(returns), np.asarray(values)
    return (
        float(1 - (returns - values).var() / returns.var())
        if len(returns) and returns.var() > 1e-12
        else float("nan")
    )


# ---- Pretraining ----


@dataclass
class Decisions:
    """Every macro-action of some rounds: its key, its state summary, its run's return and character."""

    waves: list
    keys: list
    rows: np.ndarray
    returns: np.ndarray
    characters: np.ndarray


def decisions(directories, wave, *, combat=False):
    keys, rows, returns, characters = [], [], [], []
    for directory in directories:
        for segment in read_waves(directory, [wave])[wave]:
            outcome = RETURNS[segment.outcome]
            for decision in segment.decisions:
                if bool(decision.fight) != combat:
                    continue
                keys.append((segment.run_id, decision.index))
                rows.append(decision.state)
                returns.append(outcome)
                characters.append(segment.character)
    return Decisions(
        [Path(directory) / wave for directory in directories],
        keys,
        np.asarray(rows, dtype=float),
        np.asarray(returns, dtype=float),
        np.asarray(characters),
    )


def by_character(found, held):
    return {
        name: round(
            explained(
                held.returns[held.characters == name], found[held.characters == name]
            ),
            4,
        )
        for name in np.unique(held.characters)
    }


def within(found, held):
    """1 − Σ_c n_c Var_c(R − V) / Σ_c n_c Var_c(R): explained variance inside each character, pooled."""
    residual = total = 0.0
    for name in np.unique(held.characters):
        mask = held.characters == name
        residual += mask.sum() * (held.returns[mask] - found[mask]).var()
        total += mask.sum() * held.returns[mask].var()
    return round(float(1 - residual / max(total, 1e-12)), 4)


def character_only(taught, held):
    """The taught returns' mean of each character as the prediction, read on `held`."""
    means = {
        name: float(taught.returns[taught.characters == name].mean())
        for name in np.unique(taught.characters)
    }
    found = np.asarray(
        [means.get(name, float(taught.returns.mean())) for name in held.characters]
    )
    return dict(
        explained=round(explained(held.returns, found), 4),
        means={name: round(value, 4) for name, value in means.items()},
    )


def by_act(found, returns, rows):
    if not len(rows):
        return {}
    return {
        str(int(act)): round(
            explained(returns[rows[:, 0] == act], found[rows[:, 0] == act]), 4
        )
        for act in np.unique(rows[:, 0])
    }


def readings(found, held):
    return dict(
        explained=round(explained(held.returns, found), 4),
        by_act=by_act(found, held.returns, held.rows),
        within=within(found, held),
        by_character=by_character(found, held),
    )


def line(taught, held):
    """The state summaries' least squares, fitted on `taught`, read on `held`: acts, floor, HP, HP's share, gold,
    relics, and with more than one character the characters."""
    acts = np.unique(taught.rows[:, 0])
    names = np.unique(taught.characters)
    names = (
        names[1:] if len(names) > 1 else names[:0]
    )  # one character is the acts' intercept

    def design(data):
        rows = data.rows
        share = rows[:, 2] / np.maximum(rows[:, 3], 1)
        return np.stack(
            [rows[:, 0] == act for act in acts]
            + [rows[:, k] for k in range(1, 6)]
            + [share]
            + [data.characters == name for name in names],
            axis=1,
        ).astype(float)

    weights = np.linalg.lstsq(design(taught), taught.returns, rcond=None)[0]
    return readings(design(held) @ weights, held)


def check(values, held, vocabulary):
    table = values.read(RunShards(held.waves), vocabulary)
    found = np.asarray([table[key] for key in held.keys])
    return dict(
        readings(found, held),
        std=round(float(found.std()), 4),
        mse=round(float(np.square(held.returns - found).mean()), 5),
    )


def aux_targets_for(shards):
    """Extract {(run_id, macro_index): (won, hp_delta)} from sharded runs' value_boundaries."""
    from main.learn.gae import _fight_outcome

    out = {}
    for names in shards.window_names(shards=4, shuffle=False):
        for run in shards.read(names):
            boundaries = run.get("value_boundaries") or {}
            outcomes = {int(k): _fight_outcome(v) for k, v in boundaries.items()}
            for idx, macro in enumerate(run.get("macros", ())):
                fight = macro.get("fight")
                if fight is not None and fight in outcomes:
                    out[run["run_id"], idx] = outcomes[fight]
    return out


@torch.no_grad()
def evaluate_aux(model, shards, vocabulary, config, aux_targets):
    """Evaluate aux_combat win accuracy and HP delta MAE on held-out combat decisions."""
    if not aux_targets or not model.config.asymmetric_value:
        return dict(decisions=0, win_accuracy=None, hp_mae=None)
    part = replace(config, logical_batch_size=READ_BATCH)
    training = model.training
    model.eval()
    correct = total = 0
    hp_err = 0.0
    try:
        for logical in stream(shards, vocabulary, part, window_shards=8, shuffle=False, first_only=True, combat=True):
            for micro, prepared in logical:
                if prepared is None:
                    continue
                with precision_context(model, config.precision):
                    _, aux_pred = model.values(prepared.to(model.device), warmup=True, with_aux=True)
                preds = aux_pred.float().cpu().tolist()
                for item, (win_logit, hp_raw) in zip(micro, preds, strict=True):
                    target = aux_targets.get((item.run_id, item.index))
                    if target is None:
                        continue
                    won, hp_delta = target
                    correct += int((win_logit >= 0.0) == (won >= 0.5))
                    hp_err += abs(float(np.tanh(hp_raw)) - hp_delta)
                    total += 1
    finally:
        model.train(training)
    if not total:
        return dict(decisions=0, win_accuracy=None, hp_mae=None)
    return dict(decisions=total, win_accuracy=round(correct / total, 4), hp_mae=round(hp_err / total, 4))


def _warmup_wave(pool, runner, directory, seeds, name, phase, characters):
    from main.env.value_boundaries import value_target_version
    from main.play.groups import start_jobs
    from main.play.rollout import write_run
    from main.ppo import _wave

    seed_plan = json.dumps(seeds, sort_keys=True, separators=(",", ":")).encode()
    identity = dict(wave=name, phase=phase, policy_digest=runner.digest,
                    vocabulary_digest=runner.vocabulary.digest, ascension=runner.ascension,
                    reward_version=runner.reward_version, value_target_version=value_target_version(runner.reward_version),
                    temperatures=runner.temperatures, precision=runner.precision, characters=list(characters),
                    seed_plan_digest=hashlib.sha256(seed_plan).hexdigest())
    marker = directory / "sampling-identity.json"
    if marker.is_file():
        if json.loads(marker.read_text()) != identity:
            raise ValueError(f"Warmup sampling identity changed in {directory}")
    else:
        if directory.exists() and any(p.name != marker.name + ".tmp" for p in directory.iterdir()):
            raise ValueError(f"Missing warmup sampling identity in {directory}")
        write_run(marker, identity)
    return _wave(pool, runner, directory, start_jobs(seeds, 1, name, ("act", 4)), practice_mode=False)


def warmup_value_checkpoint(
    checkpoint,
    output,
    *,
    device,
    seed_root,
    characters,
    ascension=10,
    target_decisions=32768,
    runs_per_wave=32,
    held_runs=16,
    phase="dense",
    reset_critic=False,
    critic_version=None,
    min_outside_ev=WARMUP_MIN_OUTSIDE_EV,
    min_combat_ev=WARMUP_MIN_COMBAT_EV,
    allow_low_value_ev=False,
    workers=64,
    engine_root=None,
    exclude_seeds=(),
    save_checkpoint_path=None,
):
    """One-shot 32k six-character value head warmup with frozen policy backbone and hard EV gate."""
    import math
    import time
    from main.env.engine import AlphaEngine
    from main.env.seeds import canonical, excluded_seeds, round_seeds
    from main.env.value_boundaries import value_target_version
    from main.learn.combat_targets import warmup_targets
    from main.learn.trainer import Learner
    from main.network.critic import PhaseCritic
    from main.network.model import ValueHead
    from main.play.rollout import RolloutRunner, policy_digest
    from main.play.sampling import Samplers, bias_budget

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = Path(save_checkpoint_path) if save_checkpoint_path else out_dir / "calibrated"

    learner, _ = Learner.load(checkpoint, device, weights_only=True)
    metadata = learner.checkpoint_metadata
    for key in ("training_seeds", "validation_seeds"):
        # Imported samples can already be SHA-256 split groups. Their lowercase
        # spelling is how validate_evaluation_seeds recognizes them.
        metadata[key] = sorted({s if re.fullmatch(r"[0-9a-f]{64}", s) else canonical(s)
                                for s in map(str, metadata.get(key, ()))})
    model = learner.model
    dense = phase == "dense"
    want_critic_version = model.config.critic_version if critic_version is None else int(critic_version)
    want_config = replace(
        model.config,
        asymmetric_value=True,
        dense_progress_rewards=dense,
        outside_win_probability=not dense,
        critic_version=want_critic_version,
    )
    need_reset = (
        reset_critic
        or not model.config.asymmetric_value
        or model.config.dense_progress_rewards != dense
        or model.config.outside_win_probability != (not dense)
        or model.config.critic_version != want_critic_version
    )
    model.config = want_config
    train_config = replace(learner.config, ascension=ascension)
    if need_reset:
        d = want_config.hidden_size
        # Collected runs include value predictions. Recreate the same head when
        # resuming partial waves, without reseeding the subsequent sampler.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(policy_digest(model)[:16], 16))
            model.value_head = PhaseCritic(
                d,
                lambda n: ValueHead(n, legacy=False),
                outside_win_probability=want_config.outside_win_probability,
                dense_progress_rewards=want_config.dense_progress_rewards,
                critic_version=want_config.critic_version,
            ).to(device)
        learner = Learner(model, learner.vocabulary, train_config)
        learner.checkpoint_metadata = metadata
    else:
        learner.config = train_config

    excluded = excluded_seeds(exclude_seeds, metadata["training_seeds"] + metadata["validation_seeds"])
    training_seeds = set()
    runner = RolloutRunner(
        model,
        learner.vocabulary,
        precision=learner.config.precision,
        ascension=ascension,
        iteration=0,
        temperatures=learner.config.temperatures,
        two_chain=True,
        value_boundaries=True,
        reward_version=model.config.reward_version,
    )
    engine_factory = lambda: AlphaEngine(root=engine_root, privileged=True)

    t0 = time.monotonic()
    wave_dirs = []
    collected = 0
    slot = 0
    with Samplers(engine_factory, model, learner.vocabulary, engines=workers, bias_budget=bias_budget(model.config)) as pool:
        while collected < target_decisions:
            slot += 1
            seeds = round_seeds(f"{seed_root}:warmup", slot, runs_per_wave, excluded, list(characters))
            wave_seeds = {canonical(s) for rows in seeds.values() for s in rows}
            excluded.update(wave_seeds)
            training_seeds.update(wave_seeds)
            wdir = out_dir / f"warmup-wave-{slot:03d}"
            n = _warmup_wave(pool, runner, wdir, seeds, f"warmup-{slot:03d}", phase, characters)
            wave_dirs.append(wdir)
            collected += n
        held_seeds = round_seeds(f"{seed_root}:warmup-held", 1, held_runs, excluded, list(characters))
        held_dir = out_dir / "warmup-held"
        _warmup_wave(pool, runner, held_dir, held_seeds, "warmup-held", phase, characters)
    sample_seconds = time.monotonic() - t0

    t1 = time.monotonic()
    train_shards = RunShards(wave_dirs)
    held_shards = RunShards(held_dir)
    values = Values(out_dir / "value.pt", model, learner.config, device, restore=False)

    outside_targets, _ = warmup_targets(train_shards, model, learner.vocabulary, combat=False)
    outside_fit = values.fit(train_shards, learner.vocabulary, outside_targets, phase="outside", batch_size=FIT_BATCH)
    combat_targets, _ = warmup_targets(train_shards, model, learner.vocabulary, combat=True)
    combat_aux = aux_targets_for(train_shards)
    combat_fit = values.fit(
        train_shards, learner.vocabulary, combat_targets, phase="combat", aux_targets=combat_aux, batch_size=FIT_BATCH
    )
    values.save()
    fit_seconds = time.monotonic() - t1

    t2 = time.monotonic()
    preds = values.read(held_shards, learner.vocabulary)
    held_out, _ = warmup_targets(held_shards, model, learner.vocabulary, combat=False)
    held_com, _ = warmup_targets(held_shards, model, learner.vocabulary, combat=True)
    outside_ev = explained([held_out[k] for k in held_out], [preds[k] for k in held_out])
    combat_ev = explained([held_com[k] for k in held_com], [preds[k] for k in held_com])
    held_aux = evaluate_aux(model, held_shards, learner.vocabulary, learner.config, aux_targets_for(held_shards))
    eval_seconds = time.monotonic() - t2

    passed = (
        math.isfinite(outside_ev)
        and math.isfinite(combat_ev)
        and outside_ev >= min_outside_ev
        and combat_ev >= min_combat_ev
    )
    report = dict(
        phase=phase,
        reward_version=model.config.reward_version,
        value_target_version=value_target_version(model.config.reward_version),
        collected_decisions=collected,
        waves=len(wave_dirs),
        fit=dict(outside=outside_fit, combat=combat_fit),
        held=dict(
            outside_decisions=len(held_out),
            combat_decisions=len(held_com),
            outside_ev=round(outside_ev, 5) if math.isfinite(outside_ev) else None,
            combat_ev=round(combat_ev, 5) if math.isfinite(combat_ev) else None,
            aux_combat=held_aux,
        ),
        gate=dict(
            min_outside_ev=min_outside_ev,
            min_combat_ev=min_combat_ev,
            passed=passed,
            continued_with_low_ev=bool(not passed and allow_low_value_ev),
        ),
        seconds=dict(
            sampling=round(sample_seconds, 2),
            fitting=round(fit_seconds, 2),
            evaluating=round(eval_seconds, 2),
        ),
        checkpoint=str(save_path),
    )
    (out_dir / "warmup-report.json").write_text(json.dumps(report, indent=2))
    if not passed and not allow_low_value_ev:
        raise ValueError(
            f"Value warmup gate failed: outside_ev={report['held']['outside_ev']} (min {min_outside_ev}), "
            f"combat_ev={report['held']['combat_ev']} (min {min_combat_ev})"
        )
    learner.save(save_path, extra=dict(value_gate=report["gate"], warmup_report=report["held"],
                                       training_seeds=sorted(training_seeds),
                                       validation_seeds=sorted({canonical(s) for rows in held_seeds.values() for s in rows})))
    return report
