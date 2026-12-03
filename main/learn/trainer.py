"""The learner: one policy with its optimizer and schedule, and a pass of updates over logical batches."""

import math
import time
from collections import defaultdict
from itertools import chain, count, islice
from pathlib import Path

import torch

from main.network.checkpoint import load_model, restore_training, save_checkpoint
from main.network.config import TrainConfig
from main.network import ema
from main.env.dist import all_gather_object, all_reduce_grads, all_reduce_tensor, current_context
from main.encoding.batch import given
from main.learn.loader import batches
from main.network.optim import BootstrapSchedule, build_optimizer, clear_momentum
from main.play.rollout import precision_context


def _by_source(sources):
    """{source: weighted mean loss, total weight, samples, weighted mean entropy} of what
    was accumulated."""
    return {
        name: {
            "loss": loss / max(weight, 1e-12),
            "weight": weight,
            "samples": count,
            "entropy": entropy / max(weight, 1e-12),
        }
        for name, (loss, weight, count, entropy) in sorted(sources.items())
    }


# What the global layers of a pass's microbatches computed over, by source (`_shape`).
SHAPES = ("microbatches", "rows", "tokens", "padded_tokens", "pairs", "padded_pairs")


def _shape(prepared):
    """A packed batch's rows, tokens and attention pairs (a relation bias and a score
    per pair), as they are and as padded to its length (`SHAPES`)."""
    lengths, pad = prepared.batch.lengths, prepared.batch.pad
    rows = len(lengths)
    return (
        1,
        rows,
        int(lengths.sum()),
        rows * pad,
        int(lengths.square().sum()),
        rows * pad * pad,
    )


def _steps(logicals, accumulate):
    """The microbatches of every optimizer step: `accumulate` logical batches at a
    time, the last step whatever is left."""
    iterator = iter(logicals)
    if accumulate == 1:
        yield from iterator
        return
    while True:
        first = next(iterator, None)
        if first is None:
            return
        # Consume each packed batch before asking a feeder for the next one.
        yield chain.from_iterable(chain((first,), islice(iterator, accumulate - 1)))


class _Readback:
    """A step's numbers on their way to the host: per-sample (loss, entropy) rows, the
    accuracy counts, the gradient norm and the objective's tally, copied into pinned
    memory behind the step's kernels and read (`wait`) once the next step is launched.
    On the CPU they are simply kept."""

    def __init__(self, rows, accuracy, norm, tally, **info):
        parts = [rows.flatten(), accuracy.flatten(), norm.reshape(1)] + (
            [tally.flatten()] if tally is not None else []
        )
        packed = torch.cat([part.detach().double() for part in parts])
        self.sizes = [part.numel() for part in parts]
        self.width = rows.shape[1] if rows.dim() == 2 else 2
        if packed.device.type == "cuda":
            self.host = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=True)
            self.host.copy_(packed, non_blocking=True)
            self.event = torch.cuda.Event()
            self.event.record()
        else:
            self.host, self.event = packed, None
        self.__dict__.update(info)

    def wait(self):
        """(rows, accuracy counts, norm, tally) once they have arrived."""
        if self.event is not None:
            self.event.synchronize()
        parts = torch.split(self.host, self.sizes)
        rows = parts[0].view(-1, self.width).tolist()
        correct, decisions = (int(round(value)) for value in parts[1].tolist())
        norm = float(parts[2][0])
        tally = parts[3] if len(parts) > 3 else None
        return rows, (correct, decisions), norm, tally


class Learner:
    """One policy with its optimizer and schedule.

    Every update lowers a weighted loss over a logical batch of macro-actions: the
    objective's (the clipped objective of a round, `main/learn/grpo.py`; a distillation's
    KL, `main/distill.py`), or their negative log-likelihood without one. Where a
    macro-action comes from is the sample's `source`; its weight is what the loader gave
    it from the data set's index (`data.samples`). The batch's loss is scaled by the data
    set's macro count over the batch size, so that a short final batch and a split into
    microbatches change nothing of the update.
    """

    def __init__(
        self, model, vocabulary, config=None, *, policy_version=0, decay_updates=0, dist_ctx=None
    ):
        from accelerate import Accelerator

        self.config = config or TrainConfig()
        self.dist_ctx = dist_ctx or current_context()
        self.accelerator = Accelerator(
            cpu=model.device.type == "cpu",
            mixed_precision=self.config.precision,
            gradient_accumulation_steps=1,
        )
        if self.accelerator.num_processes > 1 and not (
            self.dist_ctx.is_distributed and self.accelerator.num_processes == self.dist_ctx.world_size
        ):
            raise ValueError(
                "v1 uses one GPU learner; distributed reductions have not been enabled"
            )
        self.model, self.vocabulary = model, vocabulary
        if self.config.compile_model and model.device.type == "cuda" and hasattr(model, "enable_compile"):
            model.enable_compile(True)
        if model.config.asymmetric_value:
            ema.reset(model)
        self.optimizer = build_optimizer(model, self.config)
        self.value_optimizer = torch.optim.AdamW(
            model.value_head.parameters(), lr=2e-4, weight_decay=0.01
        )
        model.value_optimizer = self.value_optimizer
        self.value_steps = 0
        # Explicit logical-batch boundaries prevent a short/variable microbatch from
        # receiving a different statistical weight. No automatic loss division.
        self.optimizer = self.accelerator.prepare(self.optimizer)
        cfg = self.config
        self.scheduler = BootstrapSchedule(
            self.optimizer.optimizer,
            cfg.bootstrap_warmup_updates,
            decay_updates,
            table_final_ratio=(
                cfg.embedding_lr_final / cfg.embedding_lr
                if cfg.embedding_lr_final is not None
                else 1.0
            ),
            table_decay_updates=cfg.embedding_decay_updates,
        )
        self.policy_version, self.updates = policy_version, 0
        self.checkpoint_metadata = {}  # what the checkpoint it came from recorded

    @classmethod
    def load(
        cls,
        checkpoint,
        device,
        *,
        weights_only=False,
        training=None,
        decay_updates=0,
        inference=False,
        rates=None,
        split_phase_heads=False,
        weights="raw",
    ):
        """A checkpoint's policy with its training state, as (learner, manifest).
        `inference` loads it to play only: nothing is resumed, so a checkpoint whose
        training has ended, a finished decay among them, is accepted. `weights_only`
        starts a new run from its weights. `rates` (`LearningRates`) are the rates the
        run trains at instead of the checkpoint's; the optimizer's state and the
        schedule's progress go on."""
        if weights != "raw" and not inference:
            raise ValueError("EMA selection is for evaluation")
        if split_phase_heads and not weights_only:
            raise ValueError("split_phase_heads migration requires weights_only=True")
        model, vocab, manifest = load_model(
            checkpoint, device, allow_legacy_encoding=weights_only, weights=weights
        )
        source_policy_digest = None
        if split_phase_heads and not model.config.split_phase_heads:
            from main.play.rollout import policy_digest

            source_policy_digest = policy_digest(model)
            model.enable_phase_heads()
        progress = manifest.get("progress", {})
        saved_training = TrainConfig(**manifest["training"])
        if not weights_only and training is not None:
            # The sampling settings are the profile's, the rates a file's if given; the profile
            # may differ from the checkpoint in nothing else.
            training = saved_training.with_sampling(training, rates=rates is not None)
        if rates is not None:
            training = (training or saved_training).with_rates(rates)
        learner = cls(
            model,
            vocab,
            training or saved_training,
            policy_version=0 if weights_only else progress.get("policy_version", 0),
            decay_updates=decay_updates,
        )
        if weights_only:
            learner.checkpoint_metadata = {
                "training_seeds": progress.get("training_seeds", []),
                "validation_seeds": progress.get("validation_seeds", []),
                "initialization": "weights-only",
                "source_checkpoint": str(Path(checkpoint).resolve()),
                "source_updates": progress.get("updates", 0),
                "value_gate": progress.get("value_gate"),
                **({"source_policy_digest": source_policy_digest} if source_policy_digest else {}),
            }
            return learner, manifest
        if inference:
            learner.updates = progress.get("updates", 0)
        else:
            if "optimizer" not in manifest:
                raise ValueError(
                    "Checkpoint has no optimizer state; load it with weights_only=True to start a new run from its weights"
                )
            if model.config.asymmetric_value:
                if not manifest.get("ema"):
                    raise ValueError("Strict resume requires EMA weights")
                model.ema = ema.read(Path(checkpoint) / manifest["ema"], model)
            progress = restore_training(
                checkpoint, learner.optimizer, learner.scheduler
            )
            learner.updates = progress.get("updates", 0)
        runtime = torch.load(
            Path(checkpoint) / "runtime.pt", map_location=device, weights_only=True
        )
        auxiliary = runtime.get("auxiliary", {})
        if not inference:
            if "value_optimizer" not in auxiliary:
                raise ValueError(
                    "Strict resume requires detached value optimizer state"
                )
            learner.value_optimizer.load_state_dict(auxiliary["value_optimizer"])
            learner.value_steps = auxiliary.get("value_steps", 0)
            learner.model.value_steps = learner.value_steps
        learner.checkpoint_metadata = {
            k: v
            for k, v in manifest["progress"].items()
            if k not in {"policy_version", "updates"}
        }
        return learner, manifest

    def save(self, path, extra=None):
        """Write the policy with its optimizer and schedule to `path`, under the metadata
        it was loaded with and `extra` on top; the training seeds of both accumulate.
        A `current` is replaced in place."""
        metadata = {**self.checkpoint_metadata, **(extra or {})}
        metadata["training_seeds"] = sorted(
            set(self.checkpoint_metadata.get("training_seeds", []))
            | set(metadata.get("training_seeds", []))
        )
        metadata["validation_seeds"] = sorted(
            set(self.checkpoint_metadata.get("validation_seeds", []))
            | set(metadata.get("validation_seeds", []))
        )
        save_checkpoint(
            path,
            self.model,
            self.vocabulary,
            self.optimizer,
            self.scheduler,
            overwrite=Path(path).name == "current",
            training=self.config,
            auxiliary=dict(
                value_optimizer=self.value_optimizer.state_dict(),
                value_steps=getattr(self.model, "value_steps", self.value_steps),
            ),
            progress={
                **metadata,
                "reward_version": self.model.config.reward_version,
                "policy_version": self.policy_version,
                "updates": self.updates,
            },
        )
        self.checkpoint_metadata = metadata

    def clear_momentum(self):
        """Forget the momentum of what was trained on so far (`optim.clear_momentum`), before a pass
        over data of another kind; returns how many buffers were cleared."""
        return clear_momentum(self.optimizer.optimizer)

    def _replay(self, prepared, *, with_accuracy=False):
        """Macro-action (log-prob, entropy) rows of a prepared batch, at temperature 1:
        the negative log-likelihood a pass without an objective learns."""
        # Autocast ends here: the caller runs outside it.
        with precision_context(self.model, self.config.precision):
            return self.model.replay(
                prepared.to(self.model.device), with_accuracy=with_accuracy
            )

    def _optimize(
        self, logicals, *, total, on_update=None, objective=None, accumulate=1
    ):
        if type(accumulate) is not int or accumulate < 1:
            raise ValueError("A step accumulates at least one logical batch")
        try:
            return self._optimize_batches(
                logicals, total, on_update, objective, accumulate
            )
        finally:
            if hasattr(logicals, "close"):
                logicals.close()

    def _optimize_batches(
        self, logicals, total, on_update, objective=None, accumulate=1
    ):
        """One pass over logical batches as the loader yields them: an update for every
        `accumulate` of them, their gradients summed, ending early once the schedule's
        decay is spent. `total` is the macro count of the whole data set: the scale of
        every batch's loss is `total` over the samples of one step (`accumulate` logical
        batches), so that a step is the mean over its samples whatever the loader's
        batch. Each macro-action's loss is its negative log-likelihood, or what
        `objective` makes of the microbatch (`fit`).

        The host never waits for a step: its numbers (per-sample rows, accuracy counts,
        gradient norm, the objective's tally) are queued to pinned memory behind its
        kernels (`_Readback`) and read once the next step is launched, so that the CPU
        launching kernels and the GPU running them overlap. Non-finite gradients are
        therefore seen one step late: the pass fails there, and the policy on disk is
        the last archive's."""
        cfg = self.config
        if total is None or total < 1:
            raise ValueError("A pass needs the macro count of its whole data set")
        # The same scale applies to every microbatch, window and the final short step.
        ctx = self.dist_ctx
        world = ctx.world_size
        loss_scale = total / (cfg.logical_batch_size * accumulate * world)
        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        self.model.train()
        total_metrics = defaultdict(float)
        weights = 0.0
        accuracy_correct = accuracy_decisions = 0
        samples_seen = 0
        unrun = 0  # samples of the batches left unpacked (`loader.pack`): no loss, no gradient
        grad_norms = []
        gradient_clipped = 0
        update_stats = defaultdict(
            lambda: {
                "samples": 0,
                "delta_l2_sum": 0.0,
                "relative_sum": 0.0,
                "relative_max": 0.0,
            }
        )
        # Weighted loss, weight, samples and weighted entropy of every source: what a report of mixed
        # sources tells apart. The update itself sums by weight alone.
        sources = defaultdict(lambda: [0.0, 0.0, 0, 0.0])
        shapes = defaultdict(lambda: [0] * len(SHAPES))
        last_rates = {}
        waited_seconds = 0.0  # blocked on the loader for the next logical batch
        duration_seconds = 0.0
        tallies = objective is not None and hasattr(objective, "flush")
        pending = []  # steps whose numbers are on their way to the host

        def finish(step):
            """Account a step whose numbers have arrived: totals, then `on_update`."""
            nonlocal weights, accuracy_correct, accuracy_decisions, gradient_clipped
            host_rows, (correct, decisions), norm, tally = step.wait()
            if not math.isfinite(norm):
                raise FloatingPointError(
                    f"Non-finite gradients in update {step.updates}; the pass cannot go on"
                )
            grad_norms.append(norm)
            gradient_clipped += norm > cfg.max_grad_norm
            total_metrics["last_grad_norm"] = norm
            batch_weight = 0.0
            batch_metrics = defaultdict(float)
            batch_sources = defaultdict(lambda: [0.0, 0.0, 0, 0.0])
            for item, (loss, entropy) in zip(step.items, host_rows):
                w = item.weight
                batch_weight += w
                for key, value in (("loss", loss), ("entropy", entropy)):
                    total_metrics[key] += value * w
                    batch_metrics[key] += value * w
                weights += w
                for entry in (
                    batch_sources[item.source or "unknown"],
                    sources[item.source or "unknown"],
                ):
                    entry[0] += loss * w
                    entry[1] += w
                    entry[2] += 1
                    entry[3] += entropy * w
            accuracy_correct += correct
            accuracy_decisions += decisions
            if on_update:
                on_update(
                    {
                        **{
                            key: value / max(batch_weight, 1e-12)
                            for key, value in batch_metrics.items()
                        },
                        **(objective.means(tally, step.samples) if tallies else {}),
                        "accuracy": correct / decisions if decisions else None,
                        "accuracy_correct": correct,
                        "accuracy_decisions": decisions,
                        "updates": step.updates,
                        "samples": len(step.items),
                        "weight": batch_weight,
                        "last_grad_norm": norm,
                        "gradient_clip_fraction": float(norm > cfg.max_grad_norm),
                        "learning_rates": step.rates,
                        "parameter_updates": step.changes,
                        "loss_scale": loss_scale,
                        "sources": _by_source(batch_sources),
                        "duration_seconds": step.duration,
                        "wait_seconds": step.waited,
                    }
                )

        logicals = _steps(logicals, accumulate)
        update_started = time.monotonic()
        while True:
            if self.scheduler.exhausted:
                total_metrics["decay_exhausted"] = 1
                break
            logical = next(logicals, None)
            waited = time.monotonic() - update_started
            if world > 1:
                # Exhausted shards still contribute to the last global updates.
                active = torch.tensor(int(logical is not None), device=self.model.device)
                if not all_reduce_tensor(active, ctx).item():
                    break
                if logical is None:
                    logical = ()
            elif logical is None:
                break
            self.optimizer.zero_grad(set_to_none=True)
            logical_rows = []
            logical_items = []
            logical_accuracy = []
            for micro, prepared in logical:
                if prepared is None:
                    # Members of the batch whose loss is 0 with no gradient (`loader.pack`):
                    # the step's gradient is the same without running them.
                    unrun += len(micro)
                    samples_seen += len(micro)
                    continue
                # Read from the host's copy, before the pass moves it to the GPU.
                shape = shapes[micro[0].source or "unknown"]
                for index, value in enumerate(_shape(prepared)):
                    shape[index] += value
                if objective is None:
                    log_prob, entropy, accuracy = self._replay(
                        prepared, with_accuracy=True
                    )
                    loss = -log_prob
                else:
                    loss, entropy, accuracy = objective(self, prepared, micro)
                logical_accuracy.append(accuracy.sum(0))
                with precision_context(self.model, cfg.precision):
                    weight = given([item.weight for item in micro], loss.device)
                    weighted_loss = (weight * loss).sum() * loss_scale
                    rows = torch.stack([loss.float(), entropy.float()], dim=1)
                # A non-finite loss gives non-finite gradients, which the norm read back
                # below reports; checking here would stall the GPU queue.
                self.accelerator.backward(weighted_loss)
                logical_rows.append(rows.detach())
                logical_items.extend(micro)
            samples_seen += len(logical_items)
            if world > 1:
                # An optimizer skips a globally unused parameter (including its momentum
                # and decay). An entirely unrun global step has explicit zero gradients.
                used = torch.tensor([bool(logical_rows), *(p.grad is not None for p in params)],
                                    dtype=torch.int32, device=self.model.device)
                any_rows, *used = all_reduce_tensor(used, ctx).tolist()
            if not logical_rows:
                # Every sample of the step was left unrun: its gradient is zero, and the
                # optimizer steps on it as it would have.
                for parameter in (
                    p for group in self.optimizer.param_groups for p in group["params"]
                ):
                    if parameter.requires_grad:
                        parameter.grad = torch.zeros_like(parameter)
                device = self.model.device
                logical_rows.append(torch.zeros((0, 2), device=device))
                logical_accuracy.append(torch.zeros(2, dtype=torch.long, device=device))
            # The step before has finished on the GPU by now: account it while this
            # one's backward runs, before the update counter moves on.
            while pending:
                finish(pending.pop(0))
            if world > 1:
                all_reduce_grads(params, ctx)
                if any_rows:
                    for p, present in zip(params, used):
                        if not present:
                            p.grad = None
            norm = self.accelerator.clip_grad_norm_(
                (p for group in self.optimizer.param_groups for p in group["params"]),
                cfg.max_grad_norm,
            )
            if self.model.config.asymmetric_value and not torch.isfinite(norm).item():
                self.optimizer.zero_grad(set_to_none=True)
                total_metrics["nonfinite_skipped"] += 1
                continue
            self.scheduler.prepare()
            last_rates = {g["name"]: g["lr"] for g in self.optimizer.param_groups}
            snapshots = []
            if self.updates % cfg.update_stats_every == 0:
                snapshots = [
                    (
                        group["name"],
                        [
                            (p, p.detach().clone())
                            for p in group["params"]
                            if p.grad is not None
                        ],
                    )
                    for group in self.optimizer.param_groups
                ]
            self.optimizer.step()
            ema.update(self.model, decay=cfg.ema_decay)
            parameter_changes = {}
            for name, pairs in snapshots:
                if not pairs:
                    continue
                delta = (
                    torch.stack(
                        [
                            (p.detach() - before).float().square().sum()
                            for p, before in pairs
                        ]
                    )
                    .sum()
                    .sqrt()
                )
                reference = (
                    torch.stack([before.float().square().sum() for _, before in pairs])
                    .sum()
                    .sqrt()
                )
                relative = float(delta / reference.clamp_min(1e-12))
                entry = update_stats[name]
                entry["samples"] += 1
                entry["delta_l2_sum"] += float(delta)
                entry["relative_sum"] += relative
                entry["relative_max"] = max(entry["relative_max"], relative)
                parameter_changes[name] = {
                    "delta_l2": float(delta),
                    "relative_l2": relative,
                }
            self.scheduler.step()
            self.updates += 1
            tally, tallied = objective.flush() if tallies else (None, 0)
            duration = (
                time.monotonic() - update_started
            )  # waiting for the batch included
            waited_seconds += waited
            duration_seconds += duration
            step = _Readback(
                torch.cat(logical_rows),
                torch.stack(logical_accuracy).sum(0),
                norm,
                tally,
                items=logical_items,
                samples=tallied,
                updates=self.updates,
                rates=last_rates,
                changes=parameter_changes,
                duration=duration,
                waited=waited,
            )
            pending.append(step)
            update_started = time.monotonic()
        while pending:
            finish(pending.pop(0))
        if world > 1:
            totals = (weights, total_metrics["loss"], total_metrics["entropy"], accuracy_correct,
                      accuracy_decisions, samples_seen, unrun)
            reports = all_gather_object((totals, dict(sources), dict(shapes)), ctx)
            (weights, total_metrics["loss"], total_metrics["entropy"], accuracy_correct,
             accuracy_decisions, samples_seen, unrun) = map(sum, zip(*(r[0] for r in reports)))
            sources.clear()
            shapes.clear()
            for _, rank_sources, rank_shapes in reports:
                for target, entries in ((sources, rank_sources), (shapes, rank_shapes)):
                    for name, values in entries.items():
                        for i, value in enumerate(values):
                            target[name][i] += value
            if hasattr(objective, "sync_distributed"):
                objective.sync_distributed(ctx)
        if self.vocabulary.unregistered():
            total_metrics["unregistered_names"] = self.vocabulary.unregistered()
        for key in ("loss", "entropy"):
            total_metrics[key] /= max(weights, 1e-12)
        total_metrics["updates"] = self.updates
        # The macro-actions the loader delivered to this pass.
        total_metrics["samples"] = samples_seen
        total_metrics["unrun"] = unrun
        total_metrics["weight"] = weights
        total_metrics["wait_seconds"] = waited_seconds
        total_metrics["duration_seconds"] = duration_seconds
        total_metrics["loss_scale"] = loss_scale
        total_metrics["sources"] = _by_source(sources)
        total_metrics["shapes"] = {
            name: dict(zip(SHAPES, values)) for name, values in sorted(shapes.items())
        }
        total_metrics["learning_rates"] = last_rates
        total_metrics["gradient_clip_fraction"] = gradient_clipped / max(
            len(grad_norms), 1
        )
        if grad_norms:
            norms = torch.tensor(grad_norms)
            total_metrics["grad_norm"] = {
                "mean": float(norms.mean()),
                "max": max(grad_norms),
                "p50": float(norms.quantile(0.5)),
                "p95": float(norms.quantile(0.95)),
            }
        total_metrics["parameter_updates"] = {
            name: {
                "samples": s["samples"],
                "mean_delta_l2": s["delta_l2_sum"] / s["samples"],
                "mean_relative_l2": s["relative_sum"] / s["samples"],
                "max_relative_l2": s["relative_max"],
            }
            for name, s in update_stats.items()
        }
        total_metrics.update(
            accuracy=(
                accuracy_correct / accuracy_decisions if accuracy_decisions else None
            ),
            accuracy_correct=accuracy_correct,
            accuracy_decisions=accuracy_decisions,
        )
        if self.scheduler.decay_updates:
            total_metrics["decay"] = {
                "updates": self.scheduler.decay_updates,
                "completed": self.scheduler.decayed_updates,
            }
        return dict(total_metrics)

    def fit(self, logicals, *, total, on_update=None, objective=None, accumulate=1):
        """One pass over logical batches the caller supplies: an update for each, or for
        every `accumulate` of them, their gradients
        summed into one step of that many times the batch. `total` is the macro count
        the samples' weights are normalized over, the scale of every step's loss. A
        caller that mixes sources in a batch has put their weights on that one scale
        (`main/learn/batches.py`). The policy is a new version afterwards.

        `objective(learner, prepared, micro)` replaces the negative log-likelihood: it
        returns the loss, the entropy at temperature 1 and the accuracy counts of every
        macro-action of a microbatch (`main/learn/grpo.py`)."""
        if self.scheduler.exhausted:
            raise ValueError("The decay has finished; this checkpoint is final")
        before = self.updates
        metrics = self._optimize(
            logicals,
            total=total,
            on_update=on_update,
            objective=objective,
            accumulate=accumulate,
        )
        if self.updates > before:
            self.policy_version += 1
        return metrics
