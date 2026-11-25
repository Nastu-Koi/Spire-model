"""Detached value-head fitting and student held-out diagnostics."""

import copy
import hashlib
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
FIT_BATCH = 512
FIT_WINDOW = 8
FIT_MAX_EPOCHS = 6
GAIN = 0.005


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

    def fit(self, shards, vocabulary, returns, *, max_epochs=FIT_MAX_EPOCHS, phase=None):
        part = replace(self.config, logical_batch_size=FIT_BATCH)
        training = self.model.training
        self.model.eval()
        state_chunks, target_list, run_ids = [], [], []
        private_rows, phases = [], []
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
                        with precision_context(self.model, self.config.precision):
                            hidden = self.model.hidden(prepared.to(self.device).batch)
                            states = hidden[prepared.first, 0].detach().float()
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
        def predict(indices):
            states = all_states.index_select(0, indices)
            if not self.asymmetric:
                return self.net(states)
            rows = indices.tolist()
            z = torch.nn.utils.rnn.pad_sequence([private_rows[i] for i in rows], batch_first=True).to(states.device)
            flags = phase_tensor.index_select(0, indices)
            return self.model.value_from_state(states, flags, z if z.shape[1] else None)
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
        steps = 0
        last_train_mse = 0.0
        epochs_run = 0

        self.net.train()
        try:
            for epoch in range(epochs):
                perm = torch.randperm(len(train_idx), generator=generator).to(self.device)
                order = train_idx.index_select(0, perm)
                epoch_loss = torch.zeros((), dtype=torch.float64, device=self.device)
                for start in range(0, len(order), FIT_BATCH):
                    batch_idx = order[start : start + FIT_BATCH]
                    self.head.zero_grad(set_to_none=True)
                    predicted = predict(batch_idx)
                    target = all_targets.index_select(0, batch_idx)
                    loss = (predicted - target).square().mean()
                    loss.backward()
                    if phase is not None:
                        # AdamW also updates parameters with zero gradients. In the combat
                        # stage the shared private embedding and outside teacher must stay fixed.
                        for name, parameter in self.net.named_parameters():
                            if (phase == "combat" and not name.startswith("combat.")
                                    or phase == "outside" and name.startswith("combat.")):
                                parameter.grad = None
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, error_if_nonfinite=True)
                    self.head.step()
                    ema.update(self.model)
                    epoch_loss += loss.detach() * len(batch_idx)
                    steps += 1
                epochs_run = epoch + 1
                last_train_mse = float(epoch_loss.item() / max(len(order), 1))
                if val_idx is not None:
                    self.net.eval()
                    with torch.no_grad():
                        val_pred = predict(val_idx)
                        val_mse = float(
                            (val_pred - all_targets.index_select(0, val_idx))
                            .square()
                            .mean()
                            .item()
                        )
                    self.net.train()
                    if val_mse + 1e-6 < best_val:
                        best_val = val_mse
                        best_snapshot = (
                            copy.deepcopy(self.net.state_dict()),
                            copy.deepcopy(self.head.state_dict()),
                            copy.deepcopy(getattr(self.model, "ema", None)),
                            steps,
                            last_train_mse,
                            epochs_run,
                        )
                    else:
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
