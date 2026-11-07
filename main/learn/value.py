"""The value network: the baseline of the outside decisions' advantages (`main/iterate.py`).

A small network of the policy's structure (`CRITIC`, about 2.4M parameters) reads the state of
every macro-action of a round of whole runs and says the run's expected return, ±1 for a win or a
loss (`segments.RETURNS`), squashed by tanh. It reads by the running average of its weights
(`EMA`) and learns one pass over each outside round after the round's advantages are taken, its
target the run's return. It may read in a vocabulary and structure of its own, another
checkpoint's (`value_reader`): the policy of structure version 4 goes on with the value network of
a version 3 run.

The advantages are GAE over a run's decisions (`gae`): the only reward is the run's return at its
end, δ_t = V_{t+1} − V_t with the return in place of the value after the last, A_t = Σ λ^k δ_{t+k}.

Before the policy is first updated the network is pretrained on rounds the start policy played
(`pretrain`): passes over all but the last rounds, a check on the held-out ones after every few,
the best check's network kept. It passes when its explained variance is at least the gate and
above a least-squares line through the decisions' state summaries by the margin.
"""

import copy
import json
import random
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from main.data.shards import RunShards
from main.learn.loader import stream
from main.learn.segments import RETURNS, read_waves
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.network.optim import build_optimizer
from main.play.rollout import precision_context

# The structure of trial 38, on the vocabulary it reads in.
CRITIC = dict(hidden_size=128, num_heads=4, layers=8, ffn_size=352, local_size=64, local_heads=2, local_layers=2,
              backend="sdpa", compile_blocks=False)
RATE = 2e-4  # 1e-3 until ppo-1's round 60: each round's one pass came to memorize its runs
EMA = 0.998
READ_BATCH = 512
FIT_BATCH = 512
# Shards in memory at a time over the feeders. A shard takes about 0.75 GB with its packers: 8 of
# them cost 13 GB on a real round, 16 with half the packers 17 GB, and 32 ran the machine out.
FIT_WINDOW = 8
# How far a pretraining check must go past the best to count as one, about a check's noise.
GAIN = 0.005


class Critic(nn.Module):
    def __init__(self, vocabulary_size, field_size, relation_size):
        super().__init__()
        self.network = PolicyNetwork(ModelConfig(vocabulary_size=vocabulary_size, field_size=field_size,
                                                 relation_size=relation_size, **CRITIC))
        self.value = nn.Linear(CRITIC["hidden_size"], 1)
        # The global token's state starts every value near 0.
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, prepared):
        """V of every macro-action of a prepared batch, at its first decision."""
        with precision_context(self.network, "bf16"):
            hidden = self.network.hidden(prepared.batch)
        return torch.tanh(self.value(hidden[prepared.first, 0].float())).squeeze(-1)


class Values:
    """The value network, its running average (which reads) and their optimizers, on disk at `path`."""

    def __init__(self, path, model, config, device):
        """`model`: the network (or its `ModelConfig`) whose vocabulary sizes the value network takes."""
        self.path, self.config, self.device = Path(path), config, device
        sizes = getattr(model, "config", model)
        self.net = Critic(sizes.vocabulary_size, sizes.field_size, sizes.relation_size).to(device)
        self.average = copy.deepcopy(self.net).eval().requires_grad_(False)
        rated = replace(config, muon_lr=RATE, backbone_lr=RATE, embedding_lr=RATE, head_lr=RATE,
                        embedding_lr_final=RATE if config.embedding_decay_updates else None)
        self.body = build_optimizer(self.net.network, rated)
        self.head = torch.optim.AdamW(self.net.value.parameters(), lr=RATE, weight_decay=0.01)
        self.steps = 0
        if self.path.is_file():
            saved = torch.load(self.path, map_location=device, weights_only=False)
            self.net.load_state_dict(saved["net"])
            self.average.load_state_dict(saved["average"])
            self.body.load_state_dict(saved["body"])
            self.head.load_state_dict(saved["head"])
            self.steps = saved["steps"]
            for group in (*self.body.param_groups, *self.head.param_groups):  # a saved optimizer brings its own rate back
                group["lr"] = RATE

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stage = self.path.with_suffix(".tmp")
        torch.save(dict(net=self.net.state_dict(), average=self.average.state_dict(), body=self.body.state_dict(),
                        head=self.head.state_dict(), steps=self.steps), stage)
        stage.replace(self.path)

    def parameters(self):
        return sum(p.numel() for p in self.net.parameters())

    @torch.no_grad()
    def read(self, shards, vocabulary):
        """{(run id, macro index): V} of a round's decisions, by the average."""
        part = replace(self.config, logical_batch_size=READ_BATCH)
        table = {}
        for logical in stream(shards, vocabulary, part, window_shards=8, shuffle=False):
            for micro, prepared in logical:
                values = self.average(prepared.to(self.device)).float().cpu().tolist()
                for item, value in zip(micro, values, strict=True):
                    table[item.run_id, item.index] = value
        return table

    def fit(self, shards, vocabulary, returns):
        """One pass over a round, each decision's target its run's return. Returns the mean
        squared error seen and the steps made."""
        part = replace(self.config, logical_batch_size=FIT_BATCH)
        self.net.train()
        total, count, steps = 0.0, 0, 0
        for logical in stream(shards, vocabulary, part, window_shards=FIT_WINDOW, shuffle=True):
            macros = sum(len(micro) for micro, _ in logical)
            self.body.zero_grad(set_to_none=True)
            self.head.zero_grad(set_to_none=True)
            for micro, prepared in logical:
                target = torch.tensor([returns[item.run_id] for item in micro], dtype=torch.float32, device=self.device)
                loss = (self.net(prepared.to(self.device)) - target).square().sum()
                (loss / macros).backward()
                total += float(loss.detach())
            count += macros
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.body.step()
            self.head.step()
            with torch.no_grad():
                for mean, value in zip(self.average.parameters(), self.net.parameters(), strict=True):
                    mean.lerp_(value, 1 - EMA)
            steps += 1
        self.steps += steps
        return dict(mse=round(total / max(count, 1), 5), steps=steps, decisions=count)


def value_reader(checkpoint, model, vocabulary):
    """(the sizes, the vocabulary) the value network reads in: a checkpoint's, or the policy's."""
    if not checkpoint:
        return model.config, vocabulary
    from main.network.checkpoint import load_model
    other, found, _ = load_model(checkpoint, "cpu")
    return other.config, found


def gae(values, outcome, lam):
    """The advantages of one run's decisions: `values` their V, `outcome` the run's return,
    its only reward. δ_t = V_{t+1} − V_t, the last with the outcome; A_t = Σ λ^k δ_{t+k}."""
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
    return float(1 - (returns - values).var() / max(returns.var(), 1e-12))


# ---- Pretraining ----

@dataclass
class Decisions:
    """Every macro-action of some rounds: its key, its state summary, its run's return and character."""
    waves: list
    keys: list
    rows: np.ndarray
    returns: np.ndarray
    characters: np.ndarray


def decisions(directories, wave):
    keys, rows, returns, characters = [], [], [], []
    for directory in directories:
        for segment in read_waves(directory, [wave])[wave]:
            outcome = RETURNS[segment.outcome]
            for decision in segment.decisions:
                keys.append((segment.run_id, decision.index))
                rows.append(decision.state)
                returns.append(outcome)
                characters.append(segment.character)
    return Decisions([Path(directory) / wave for directory in directories], keys, np.asarray(rows, dtype=float),
                     np.asarray(returns, dtype=float), np.asarray(characters))


def by_character(found, held):
    return {name: round(explained(held.returns[held.characters == name], found[held.characters == name]), 4)
            for name in np.unique(held.characters)}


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
    means = {name: float(taught.returns[taught.characters == name].mean()) for name in np.unique(taught.characters)}
    found = np.asarray([means.get(name, float(taught.returns.mean())) for name in held.characters])
    return dict(explained=round(explained(held.returns, found), 4), means={name: round(value, 4) for name, value in means.items()})


def by_act(found, returns, rows):
    return {str(int(act)): round(explained(returns[rows[:, 0] == act], found[rows[:, 0] == act]), 4)
            for act in np.unique(rows[:, 0])}


def readings(found, held):
    return dict(explained=round(explained(held.returns, found), 4), by_act=by_act(found, held.returns, held.rows),
                within=within(found, held), by_character=by_character(found, held))


def line(taught, held):
    """The state summaries' least squares, fitted on `taught`, read on `held`: acts, floor, HP, HP's share, gold,
    relics, and with more than one character the characters."""
    acts = np.unique(taught.rows[:, 0])
    names = np.unique(taught.characters)
    names = names[1:] if len(names) > 1 else names[:0]  # one character is the acts' intercept

    def design(data):
        rows = data.rows
        share = rows[:, 2] / np.maximum(rows[:, 3], 1)
        return np.stack([rows[:, 0] == act for act in acts] + [rows[:, k] for k in range(1, 6)] + [share]
                        + [data.characters == name for name in names], axis=1).astype(float)

    weights = np.linalg.lstsq(design(taught), taught.returns, rcond=None)[0]
    return readings(design(held) @ weights, held)


def check(values, held, vocabulary):
    table = values.read(RunShards(held.waves), vocabulary)
    found = np.asarray([table[key] for key in held.keys])
    return dict(readings(found, held), std=round(float(found.std()), 4), mse=round(float(np.square(held.returns - found).mean()), 5))


def pretrain(values, vocabulary, rounds, wave, *, held_out, check_every, passes, patience, gate, margin, inherited,
             say=print):
    """Pretrain `values` on the round directories `rounds` (their `wave`), the last `held_out` of them
    held out; `inherited` says the network came from another run, whose held-out reading is the one to
    beat. Writes nothing but the network's best (`Values.save`). Returns the report."""
    began = time.monotonic()
    taught, held = rounds[:-held_out], rounds[-held_out:]
    pool, kept = decisions(taught, wave), decisions(held, wave)
    plain = line(pool, kept)
    alone = character_only(pool, kept)
    returns = dict(zip((key[0] for key in pool.keys), pool.returns.tolist(), strict=True))
    say(dict(taught_runs=len(returns), taught=len(pool.keys), held=len(kept.keys),
             return_std=round(float(kept.returns.std()), 4), line=plain, character_only=alone,
             parameters=values.parameters(), steps=values.steps))
    shards = pool.waves
    order = random.Random(0)
    best, checks, stale, done = -np.inf, [], 0, False
    if inherited:
        read = check(values, kept, vocabulary)
        best = read["explained"]
        checks.append(dict(passes=0, steps=values.steps, held=read, kept=True, inherited=True,
                           seconds=round(time.monotonic() - began)))
        say(checks[-1])
    for number in range(passes):
        turn = order.sample(shards, len(shards))
        for start in range(0, len(turn), check_every):
            fitted = values.fit(RunShards(turn[start:start + check_every]), vocabulary, returns)
            read = check(values, kept, vocabulary)
            gained = read["explained"] > best + GAIN
            if gained:
                best, stale = read["explained"], 0
                values.save()
            else:
                stale += 1
            checks.append(dict(passes=number + (start + len(turn[start:start + check_every])) / len(turn),
                               taught_mse=fitted["mse"], steps=values.steps, held=read, kept=gained,
                               seconds=round(time.monotonic() - began)))
            say(checks[-1])
            if stale >= patience:
                done = True
                break
        if done:
            break
    passed = bool(best >= max(gate, plain["explained"] + margin))
    return dict(rounds=len(rounds), held_out=held_out, taught_runs=len(returns), line=plain, character_only=alone,
                characters=sorted(set(kept.characters.tolist())), checks=checks, best=best,
                gate=gate, margin=margin, passed=passed, seconds=round(time.monotonic() - began))


def run_pretrain(output, checkpoints, checkpoint, config, *, rounds, wave, held_out, check_every, passes, patience,
                 gate, margin, value_vocabulary=None, value_config=None, value_init=None, device="cuda", say=print):
    """The pretraining of a run's value network (`pretrain`) on its first `rounds` rounds, kept at
    `<checkpoints>/value/current.pt` (copied from `value_init`, another run's, if this run has none
    yet) and as `pretrained.pt`; the report goes to `<output>/value-pretrain.json`. Returns it."""
    from main.network.checkpoint import load_model
    from main.network.config import TrainConfig

    model, vocabulary, manifest = load_model(value_vocabulary or checkpoint, "cpu")
    profile = value_config or config
    training = TrainConfig.from_profile(profile) if profile else TrainConfig(**manifest["training"])
    output, directory = Path(output), Path(checkpoints) / "value"
    inherited = bool(value_init) and not (directory / "current.pt").is_file()
    if inherited:
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copy(value_init, directory / "current.pt")
    values = Values(directory / "current.pt", model, training, device)
    del model
    report = pretrain(values, vocabulary, [output / "groups" / f"round-{n}" for n in range(rounds)], wave,
                      held_out=held_out, check_every=check_every, passes=passes, patience=patience, gate=gate,
                      margin=margin, inherited=bool(value_init), say=say)
    shutil.copy(directory / "current.pt", directory / "pretrained.pt")
    (output / "value-pretrain.json").write_text(json.dumps(report, indent=1))
    return report
