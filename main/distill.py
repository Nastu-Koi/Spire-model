"""Distillation of a student network from the policy it replaces (ADR 0002, 0006): one student of
structure version 4 from two source networks, the outside's for the decisions outside fights and the
fights' for those inside one (one network may be both).

A round: the sources play `--runs` whole runs of each character at `--ascension`, every decision drawn
at the source's temperature (fights too: their frames are kept) and recorded with its whole
distribution over the legal candidates. A sampling process tags a decision with its temperature, the
fights' or the rest's, and that tag routes it: the pass runs both networks and keeps each row from its
own (`DistillSamplers`). The student then takes one pass over the round: on every decision the forward
KL(π_source ‖ π_student) at temperature 1, the source's distribution recovered exactly from the
recorded one at temperature T, π ∝ exp(T · log π_T), summed over a macro-action's decisions
(`Distill`); sample weights are BC's, balanced by character and phase. A fixed held-out round
(seeds of their own, `<seed root>:held`) is scored per side after every round (KL per decision,
argmax agreement); the round's runs are deleted and the student is saved. When the held-out KL has
not improved by `--tolerance` for `--patience` rounds the rate decays linearly to zero over
`--decay-fraction` of the updates made, and the run ends. A driver stopped goes on from its last
saved round.

    python -m main --device cuda distill --outside <checkpoint> --fights <checkpoint> \
        --output runs/<run> --checkpoints checkpoints/<run> --rounds 40
"""
import json
import math
import shutil
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from main.data.shards import RunShards
from main.encoding.batch import given
from main.encoding.vocabulary import Vocabulary
from main.env import clock
from main.env.engine import CliEngine
from main.env.protocol import ProtocolError
from main.env.seeds import excluded_seeds, round_seeds
from main.learn.loader import stream
from main.learn.trainer import Learner
from main.network.config import ModelConfig, TrainConfig
from main.network.model import PolicyNetwork
from main.play import sampling
from main.play.groups import FORMAT, WaveWriter, start_jobs, write_summary
from main.play.rollout import SEGMENTS, RolloutRunner, precision_context, write_run
from main.play.wire import tables, unpack

WAVE = "run"
NO_ACT = 4  # an act no run reaches: a job plays to the run's end
WINDOW = 8  # shards in memory at a time over the feeders (`value.FIT_WINDOW`)
SIDES = ("outside", "fights")


# ---- Sampling: each decision from its own source ----

class DistillSamplers(sampling.Samplers):
    """`Samplers` whose passes draw a decision tagged with the fights' temperature from the
    fights' network (the processes' own, `self.model`) and the rest from `outside`, each row
    with the distribution of the network that drew it."""

    def __init__(self, engine_factory, fights, outside, vocabulary, *, inside, **kwargs):
        super().__init__(engine_factory, fights, vocabulary, **kwargs)
        self.outside, self.inside = outside, inside
        self.rows = defaultdict(int)

    def _collect(self, runner, jobs, sample, on_run, layout):
        self.outside.eval()
        self.outside.graphed(True)
        self._outside_tables = tables(self.outside, len(self.samplers))
        try:
            return super()._collect(runner, jobs, sample, on_run, layout)
        finally:
            self._outside_tables = None

    def _answer(self, runner, asked, sample):
        if not sample:
            raise ValueError("A distillation round is sampled")
        tagged = [entry for _, entries in asked for entry in entries]
        self.channels[sampling.POLICY] += len(tagged)
        messages = [entry[1] for entry in tagged]
        temperature = torch.tensor([entry[2] for entry in tagged], dtype=torch.float32)
        inside = (temperature - self.inside).abs() < 1e-6
        found = []
        for network, encoder in ((self.model, self._tables), (self.outside, self._outside_tables)):
            # Every message into both networks' tables: each table must hold what its process sent.
            decisions, unregistered = unpack(messages, encoder)
            self.vocabulary.report(unregistered)
            with torch.no_grad(), precision_context(network, runner.precision):
                chosen = network.choose(decisions, sample=True, distributions=True,
                                        temperature=temperature.to(network.device))
                with clock.timed("readback"):
                    columns = [column.float().unsqueeze(1) for column in chosen[:3]]
                    found.append(torch.cat(columns + [chosen[3].float()], dim=1).cpu())
        table = torch.where(inside.unsqueeze(1), found[0], found[1]).numpy()
        self.rows["fights"] += int(inside.sum())
        self.rows["outside"] += len(tagged) - int(inside.sum())
        start = 0
        for connection, entries in asked:
            end = start + len(entries)
            part = table[start:end]
            connection.send(([row[:3].tolist() for row in part], [row[3:] for row in part]))
            start = end
        self._timing.passes += 1
        self._timing.decisions += len(tagged)
        # Answered here, the pass waited for: nothing is left for `_finish`.
        return []


def sample_round(samplers, runner, seeds, directory):
    """A round of whole runs with their fights' frames, one wave of shards under `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    write_run(directory / "metadata" / "seeds.json", seeds)
    began = time.monotonic()
    samplers.rows.clear()
    jobs = start_jobs(seeds, 1, WAVE, ("act", NO_ACT))
    writer = WaveWriter(directory / WAVE)

    def arrived(_, run):
        run.pop("save", None)
        writer.add(run)

    try:
        samplers.collect(runner, jobs, sample=True, on_run=arrived, layout=dict(SEGMENTS, combat_frames=True))
    finally:
        writer.close_files()
    wave = writer.close(WAVE, None, jobs, time.monotonic() - began, samplers.timing)
    if not wave.get("distributions"):
        raise ProtocolError("The round kept no distributions")
    summary = dict(kind="distill", format=FORMAT, iteration=runner.iteration, policy_digest=runner.digest,
                   temperature=dict(runner.temperatures), ascension=runner.ascension, rows=dict(samplers.rows),
                   seconds=round(time.monotonic() - began, 1), seeds="metadata/seeds.json", waves=[WAVE],
                   **{WAVE: wave})
    write_summary(directory, summary)
    return summary


# ---- The objective ----

def terms(logits, prepared, temperatures):
    """Per decision of a replay: KL(π_source ‖ π) at temperature 1, whether the two agree on
    the most likely candidate, and whether the decision had a choice. `temperatures` is each
    macro-action's, the one its recorded distributions (`Replay.reference`) were drawn at."""
    if prepared.reference is None:
        raise ProtocolError("A decision kept no distribution; distillation needs every one")
    legal = prepared.masks
    t = temperatures.float()[prepared.owners].unsqueeze(1)
    source = (t * prepared.reference.float()).log_softmax(-1)
    student = logits.float().log_softmax(-1)
    weight = source.exp()
    kl = torch.where(legal & (weight > 0), weight * (source - student), torch.zeros_like(student)).sum(-1)
    choice = legal.sum(-1) > 1
    agree = (student.argmax(-1) == source.argmax(-1)) & choice
    return kl, agree, choice, student


TALLY = ("kl", "decisions", "agree", "choices")


class Distill:
    """`Learner.fit`'s objective: a macro-action's loss is the sum of its decisions' KL."""

    def __init__(self):
        self._seen, self._samples = None, 0

    def __call__(self, learner, prepared, micro):
        model = learner.model
        prepared = prepared.to(model.device)
        if any(item.temperature is None for item in micro):
            raise ProtocolError("A sampled macro-action has no temperature")
        temperatures = given([item.temperature for item in micro], model.device)
        with precision_context(model, learner.config.precision):
            logits = model._replay_scores(prepared)
        kl, agree, choice, student = terms(logits, prepared, temperatures)
        macros = len(prepared.first)
        loss = kl.new_zeros(macros).index_add(0, prepared.owners, kl)
        entropy = -(student.exp() * student.masked_fill(~prepared.masks, 0)).sum(-1)
        entropy = entropy.new_zeros(macros).index_add(0, prepared.owners, entropy.detach())
        counts = torch.stack((agree.long(), choice.long()), dim=1)
        accuracy = counts.new_zeros((macros, 2)).index_add(0, prepared.owners, counts)
        with torch.no_grad():
            tally = torch.stack([kl.detach().sum(), kl.new_tensor(float(len(kl))),
                                 agree.sum().to(kl.dtype), choice.sum().to(kl.dtype)]).double()
        self._seen = tally if self._seen is None else self._seen + tally
        self._samples += len(micro)
        return loss, entropy, accuracy

    def flush(self):
        seen, samples = self._seen, self._samples
        self._seen, self._samples = None, 0
        return seen, samples

    @staticmethod
    def means(tally, samples):
        values = dict(zip(TALLY, tally.tolist() if tally is not None else [0.0] * len(TALLY)))
        return dict(distill_kl=values["kl"] / max(values["decisions"], 1),
                    distill_agreement=values["agree"] / max(values["choices"], 1))


def score(model, vocabulary, shards, config, inside, *, only=None, precision="bf16"):
    """Held-out numbers of `model` per side: KL per decision and argmax agreement on decisions
    with a choice. `only` scores one side alone (a source on its own side)."""
    totals = {side: [0.0, 0, 0, 0] for side in SIDES}
    model.eval()
    quiet = replace(config, loader_workers=0)
    with torch.no_grad():
        for logical in stream(shards, vocabulary, quiet, window_shards=2, shuffle=False):
            for micro, prepared in logical:
                prepared = prepared.to(model.device)
                temperatures = given([item.temperature for item in micro], model.device)
                with precision_context(model, precision):
                    logits = model._replay_scores(prepared)
                kl, agree, choice, _ = terms(logits, prepared, temperatures)
                fight = (temperatures[prepared.owners] - inside).abs() < 1e-6
                for side, mask in (("fights", fight), ("outside", ~fight)):
                    if only is not None and side != only:
                        continue
                    entry = totals[side]
                    entry[0] += float(kl[mask].sum())
                    entry[1] += int(mask.sum())
                    entry[2] += int((agree & mask).sum())
                    entry[3] += int((choice & mask).sum())
    model.train()
    return {side: dict(kl=round(kl / max(n, 1), 5), agreement=round(a / max(c, 1), 4), decisions=n)
            for side, (kl, n, a, c) in totals.items() if n}


# ---- The student ----

def student_vocabulary(source, config):
    """The sources' tables with what a structure-4 network reads besides (`copies`): frames
    are parsed with the cards merged (`Vocabulary.merge_cards`)."""
    state = source.state()
    symbols, fields = list(state["symbols"]), list(state["fields"])
    if "copies=<number>" not in symbols:
        symbols.append("copies=<number>")
    if "copies" not in fields:
        fields.append("copies")
    return Vocabulary(symbols, config.vocabulary_size, fields=fields, relations=state["relations"],
                      field_capacity=config.field_size, relation_capacity=config.relation_size,
                      ordered=True, merge_cards=True)


def load_student(checkpoints, profile, source_vocabulary, *, warmup=None, muon_lr=None, decay_updates=0):
    """(learner, last round) of the newest saved round, or a new student (`warmup`, `muon_lr`:
    in place of the profile's). `decay_updates`: the closing decay the run is in, if any; a
    checkpoint of the constant rate starts it (`BCSchedule`)."""
    saved = sorted(checkpoints.glob("round-*"))
    if saved:
        learner, _ = Learner.load(saved[-1], "cuda", decay_updates=decay_updates)
        return learner, int(saved[-1].name.split("-")[1])
    spec = json.loads(Path(profile).read_text())
    config, training = ModelConfig(**spec["model"]), TrainConfig(**spec["training"])
    if warmup is not None:
        training = replace(training, bootstrap_warmup_updates=warmup)
    if muon_lr is not None:
        training = replace(training, muon_lr=muon_lr)
    torch.manual_seed(0)
    learner = Learner(PolicyNetwork(config).cuda(), student_vocabulary(source_vocabulary, config), training)
    return learner, 0


def combined(held_out):
    """The held-out KL per decision over both sides."""
    decisions = sum(side["decisions"] for side in held_out.values())
    return sum(side["kl"] * side["decisions"] for side in held_out.values()) / max(decisions, 1)


def allow_compiled_variants():
    """A block is compiled once per kind of pass: training (sparse bias, recomputed), scoring and
    sampling (dense), the shapes as they come. Past the default 8 a variant would run eagerly."""
    import torch._dynamo

    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, 64)
    for name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, 1024)


def run(args):
    allow_compiled_variants()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fights, _ = Learner.load(args.fights, "cuda", inference=True)
    outside, _ = Learner.load(args.outside, "cuda", inference=True)
    if fights.vocabulary.digest != outside.vocabulary.digest:
        raise ValueError("The sources' vocabularies differ")
    temperatures = fights.config.temperatures
    if temperatures != outside.config.temperatures or temperatures["combat"] == temperatures["other"]:
        raise ValueError(f"The sources must share temperatures that tell fights apart: {temperatures}")
    inside = temperatures["combat"]

    if args.check_sources:
        shards = RunShards(Path(args.check_sources) / WAVE)
        report = {"outside": score(outside.model, outside.vocabulary, shards, outside.config, inside, only="outside"),
                  "fights": score(fights.model, fights.vocabulary, shards, fights.config, inside, only="fights")}
        return report

    checkpoints = Path(args.checkpoints)
    checkpoints.mkdir(parents=True, exist_ok=True)
    data = Path(args.data) if args.data else output
    state_path = checkpoints / "state.json"
    # Best held-out KL, rounds since it, the decay once started, and whether it is spent.
    state = json.loads(state_path.read_text()) if state_path.is_file() else dict(
        best=None, since_best=0, decay_updates=0, decay_from=None, finished=False)
    if state["finished"]:
        return dict(finished=True, state=state)
    learner, done = load_student(checkpoints, args.profile, outside.vocabulary, warmup=args.warmup,
                                 muon_lr=args.muon_lr, decay_updates=state["decay_updates"])
    runner = RolloutRunner(fights.model, fights.vocabulary, precision="bf16", ascension=args.ascension,
                           temperatures=temperatures)

    # The sampling processes are forked once, now, before anything is trained, and serve every
    # round, their engines resting in between (`Samplers.rest`): forked after training, each
    # copies the trainer's heap page by page (round 2 of the first run, 11-06, ran out of memory).
    pool = DistillSamplers(lambda: CliEngine(), fights.model, outside.model, fights.vocabulary,
                           inside=inside, engines=args.workers)

    def sampled(number, seeds):
        """A round's runs under `data`, sampled unless they are there already."""
        directory = data / f"round-{number:04d}"
        if (directory / "summary.json").is_file() and RunShards.is_at(directory / WAVE):
            return directory, json.loads((directory / "summary.json").read_text())
        shutil.rmtree(directory, ignore_errors=True)
        runner.iteration = number
        summary = sample_round(pool, runner, seeds, directory)
        pool.rest()
        torch.cuda.empty_cache()
        return directory, summary

    # The fixed held-out round: never trained on, scored after every round, kept.
    held_seeds = round_seeds(args.seed_root + ":held", 0, args.held_runs, excluded_seeds(args.exclude_seeds),
                             characters=args.characters)
    held_directory, _ = sampled(0, held_seeds)
    held = RunShards(held_directory / WAVE)
    excluded = excluded_seeds(args.exclude_seeds) | {seed for listed in held_seeds.values() for seed in listed}
    log = (output / "rounds.jsonl").open("a")
    for number in range(done + 1, args.rounds + 1):
        seeds = round_seeds(args.seed_root, number, args.runs, excluded, characters=args.characters)
        directory, summary = sampled(number, seeds)
        train = RunShards(directory / WAVE)
        began = time.monotonic()
        updates = []
        metrics = learner.fit(stream(train, learner.vocabulary, learner.config, window_shards=WINDOW, shuffle=True),
                              total=train.macros, objective=Distill(), on_update=updates.append)
        trained = time.monotonic() - began
        held_out = score(learner.model, learner.vocabulary, held, learner.config, inside)
        kl = combined(held_out)
        decaying = bool(state["decay_updates"])
        spent = learner.scheduler.exhausted
        path = checkpoints / f"round-{number:04d}"
        learner.save(path, extra=dict(training_seeds=sorted(train.seeds), distill_round=number))
        if state["best"] is None or kl < state["best"] * (1 - args.tolerance):
            state["best"], state["since_best"] = kl, 0
        else:
            state["since_best"] += 1
        started = False
        if not decaying and not args.no_decay and state["since_best"] >= args.patience:
            # The constant rate has stopped paying: decay to zero from this checkpoint.
            state["decay_updates"] = max(1, round(args.decay_fraction * learner.updates))
            state["decay_from"] = number
            learner, _ = Learner.load(path, "cuda", decay_updates=state["decay_updates"])
            started = True
        state["finished"] = spent
        state_path.write_text(json.dumps(state, indent=1) + "\n")
        row = dict(round=number, sampled_seconds=summary.get("seconds"), rows=summary.get("rows"),
                   train_macros=train.macros, updates=learner.updates, train_seconds=round(trained, 1),
                   held_out=held_out, held_out_kl=round(kl, 5), best=round(state["best"], 5),
                   since_best=state["since_best"], decaying=decaying, decay_started=started,
                   decay_updates=state["decay_updates"], finished=spent,
                   train_kl=[round(u.get("distill_kl", math.nan), 5) for u in updates[::max(1, len(updates) // 8)]],
                   loss=metrics.get("loss"), learning_rates=metrics.get("learning_rates"))
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
        if not args.keep:
            shutil.rmtree(directory / WAVE)
        # Only the newest checkpoints stay: each is a few gigabytes.
        for old in sorted(checkpoints.glob("round-*"))[:-args.keep_checkpoints]:
            shutil.rmtree(old)
        if spent:
            break
    pool.close()
    return dict(state=state)
