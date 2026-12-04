"""The clipped objective of sampled decisions: a clipped ratio and a KL to a reference.

What a sampled decision teaches, given its advantage, whatever priced it: an outside
round's GAE or a fight group's comparison. A sampled macro-action i
is learned with

    L_i = −min(r_i A_i, clip(r_i, 1 − ε, 1 + ε) A_i) + κ · KL_i

- **The policy is the tempered one.** Every macro-action was drawn at its temperature
  T_i from π_T ∝ π^(1/T) (`Sample.temperature`). The most likely action, which greedy
  evaluation takes, is the same at every temperature, so π_T is what is optimized:
  r_i = π_θ,T(a_i) / π_old,T(a_i) from the log-probability the macro-action was drawn
  with (`Sample.old_log_prob`). The update is then on-policy, with no correction for
  the temperature.
- **No signal, no step.** A macro-action with A_i = 0 has no policy gradient, whatever
  it was: a group whose segments all ended alike does not pull the policy toward what
  it already does, as weighted behavior cloning would.
- **A trust region.** Once a macro-action's ratio is outside [1 − ε, 1 + ε] in the
  direction its advantage pushes, it stops pushing.
- **An anchor.** KL_i is the sum over the macro-action's decisions of
  KL(π_θ,T ‖ π_ref,T) over the legal actions, exact, with π_ref the reference the
  driver chooses, run on the same batch without gradients. Where the reference is the
  policy that played the round, its distributions are those the decisions were drawn
  from, kept as they were sampled (`Choice.log_probs`, `Replay.reference`), and it is not
  run at all (`Reference.recorded`). It keeps the drift of a policy learning from its own
  samples in check. κ may be one for every decision or one for each source (the wave a
  sample came from, `with_advantages`): a microbatch is of one source, and takes its κ.
- **No division by the group's spread.** Returns are ±1 and groups are small: a group
  of one win in four would be magnified.

The weights are the sampled data's share weights (`main/learn/streams.py`); the
trainer sums Σ w_i L_i on the scale of behavior cloning (`trainer.Learner.fit`).

What it saw is tallied by the sign of the advantage too (`RATIO_KINDS`): how many, how
many with a ratio above `OVER`, and the largest ratio. A decision with a negative
advantage is the one a large ratio pushes with its whole size. With a κ for each source,
the summary tells the sources apart as well.
"""

import math
from dataclasses import replace

import torch

from main.encoding.batch import given
from main.env.dist import all_reduce_tensor, current_context
from main.env.protocol import ProtocolError
from main.play.rollout import precision_context

CLIP = 0.2
KL = 0.01
# A log-ratio beyond this is numerically the same as the bound: exp(20) is far outside any clip.
LOG_RATIO_BOUND = 20.0
# The decisions whose ratios are tallied apart, by the sign of their advantage (none for a zero advantage).
RATIO_KINDS = ("negative", "positive")
OVER = 10.0  # a ratio above this is counted (`<kind>_over`)
# The tally's entries, in order (`Clipped.__call__`, `means`).
TALLY = ("ratio", "clipped", "kl", "zero",
         *(f"{kind}_{entry}" for kind in RATIO_KINDS for entry in ("count", "over", "max_log_ratio")))
# The entries combined by their maximum rather than their sum.
MAXIMA = tuple(index for index, name in enumerate(TALLY) if name.endswith("_max_log_ratio"))


def combine(first, second, maxima=MAXIMA):
    """Two tallies as one: their sum, but the maximum of the entries at `maxima`."""
    if first is None or second is None:
        return second if first is None else first
    total = first + second
    if maxima:
        places = list(maxima)
        total[places] = torch.maximum(first[places], second[places])
    return total


class Clipped:
    """The clipped-ratio objective with a KL to `reference`, a frozen policy network
    of the same vocabulary, or with None to the distributions the decisions were drawn
    from (`Replay.reference`). `kl` is the KL's coefficient κ, or {source: κ}: each
    microbatch's by the source of its samples. It is what `trainer.Learner.fit(objective=)`
    calls for every microbatch, and it keeps what it saw of each batch until `take`."""

    def __init__(self, reference, *, clip=CLIP, kl=KL, joint=False):
        self.joint = joint
        self.phase_tallies = {}
        self.ev_tallies = {}
        self.aux_tally = None
        self.approx_kl_sum = None
        self.approx_kl_count = 0
        if not 0 < clip < 1:
            raise ValueError("The clip ε is in (0, 1)")
        if any(value < 0 for value in (kl.values() if isinstance(kl, dict) else [kl])):
            raise ValueError("The KL coefficient is not negative")
        self.reference, self.clip, self.kl = reference, clip, dict(kl) if isinstance(kl, dict) else kl
        if reference is not None:
            reference.eval().requires_grad_(False)
        # Tallies (`TALLY`) since the last flush and over everything, kept on the
        # device: reading them would make the host wait for the step (`flush`, `means`).
        self._seen = self._all = None
        self._samples = self._samples_all = 0
        # With a κ for each source, the tallies over everything by source.
        self._sources = {}
        self._local_totals = None

    def coefficient(self, micro):
        """κ of a microbatch: the one κ, or its source's."""
        if not isinstance(self.kl, dict):
            return self.kl
        sources = {item.source for item in micro}
        if len(sources) != 1 or not sources <= set(self.kl):
            raise ProtocolError(f"A microbatch of the sources {sorted(map(str, sources))} has no one KL "
                                f"coefficient of {sorted(self.kl)}")
        return self.kl[sources.pop()]

    def __call__(self, learner, prepared, micro):
        """(loss, entropy at temperature 1, accuracy counts) of every macro-action of a
        microbatch, the loss differentiable."""
        self._restore_local_totals()
        missing = [item for item in micro if None in (item.temperature, item.old_log_prob, item.advantage)]
        if missing:
            item = missing[0]
            raise ProtocolError(f"Sampled decision {(item.run_id, item.index)} has no temperature, log-probability "
                                "or advantage; a clipped update needs all three")
        model = learner.model
        coefficient = self.coefficient(micro)
        prepared = prepared.to(model.device)
        temperatures = given([item.temperature for item in micro], model.device)
        if coefficient and self.reference is None and prepared.reference is None:
            raise ProtocolError("A decision kept no distribution it was drawn from; the KL needs a reference policy")
        with precision_context(model, learner.config.precision):
            if self.joint:
                if coefficient:
                    raise ValueError("Two-chain PPO uses the recorded sampling ratio and phase entropy")
                want_aux = model.config.asymmetric_value and any(item.aux_target is not None for item in micro)
                replay_kwargs = dict(
                    with_accuracy=True, temperatures=temperatures, with_values=True, with_aux=want_aux,
                    critic_backbone_grad_scale=learner.config.critic_backbone_grad_scale,
                )
                if learner.config.outside_value_backbone_grad_scale is not None:
                    replay_kwargs["outside_backbone_grad_scale"] = learner.config.outside_value_backbone_grad_scale
                replayed = model.replay(prepared, **replay_kwargs)
                if want_aux:
                    log_prob, entropy, accuracy, values, aux_pred = replayed
                else:
                    log_prob, entropy, accuracy, values = replayed
                    aux_pred = None
                kl = torch.zeros_like(log_prob)
            elif not coefficient:
                # No KL: the reference is not run, and its KL is reported as 0.
                log_prob, entropy, accuracy = model.replay(prepared, with_accuracy=True, temperatures=temperatures)
                kl = torch.zeros_like(log_prob)
            else:
                if self.reference is None:
                    reference = prepared.reference
                else:
                    with torch.no_grad():
                        reference = self.reference.decision_log_probs(prepared, temperatures)
                log_prob, entropy, accuracy, kl = model.replay(
                    prepared, with_accuracy=True, temperatures=temperatures, reference=reference)
        old = given([item.old_log_prob for item in micro], model.device)
        advantage = given([item.advantage for item in micro], model.device)
        if getattr(learner.config, "advantage_clip", None) is not None:
            cap = float(learner.config.advantage_clip)
            advantage = advantage.clamp(-cap, cap)
        log_ratio = (log_prob.float() - old).clamp(-LOG_RATIO_BOUND, LOG_RATIO_BOUND)
        ratio = log_ratio.exp()
        bounded = ratio.clamp(1 - self.clip, 1 + self.clip)
        pushed = ratio * advantage
        pg = -torch.minimum(pushed, bounded * advantage)
        if self.joint:
            targets = given([item.value_target for item in micro], model.device)
            combat = torch.tensor([item.fight for item in micro], device=model.device)
            pg_scale = torch.where(combat, 1.0, float(learner.config.outside_pg_scale))
            coefs = torch.where(combat, learner.config.combat_entropy, learner.config.outside_entropy)
            loss = pg_scale * pg + coefficient * kl.float() + .5 * (values.float() - targets).square() - coefs * entropy.float()
            with torch.no_grad():
                v_det = values.detach().float()
                err = targets - v_det
                for phase, mask in (("combat", combat), ("outside", ~combat)):
                    n = mask.sum().double()
                    t_m = targets.masked_select(mask).double()
                    e_m = err.masked_select(mask).double()
                    ev_vec = torch.stack((n, t_m.sum(), t_m.square().sum(), e_m.sum(), e_m.square().sum()))
                    self.ev_tallies[phase] = self.ev_tallies.get(phase, 0) + ev_vec
            if aux_pred is not None:
                has_aux = torch.tensor([item.aux_target is not None for item in micro], device=model.device)
                win_tgt = given([item.aux_target[0] if item.aux_target is not None else 0.0 for item in micro], model.device)
                hp_tgt = given([item.aux_target[1] if item.aux_target is not None else 0.0 for item in micro], model.device)
                win_bce = torch.nn.functional.binary_cross_entropy_with_logits(aux_pred[:, 0].float(), win_tgt, reduction="none")
                hp_mse = (aux_pred[:, 1].float().tanh() - hp_tgt).square()
                loss = loss + torch.where(has_aux, 0.1 * (win_bce + hp_mse), torch.zeros_like(loss))
                with torch.no_grad():
                    aux_n = has_aux.sum().double()
                    aux_correct = (((aux_pred[:, 0].detach().float() >= 0.0) == (win_tgt >= 0.5)) & has_aux).sum().double()
                    aux_hp_mae = ((aux_pred[:, 1].detach().float().tanh() - hp_tgt).abs() * has_aux).sum().double()
                    aux_vec = torch.stack((aux_n, aux_correct, aux_hp_mae))
                    self.aux_tally = aux_vec if self.aux_tally is None else self.aux_tally + aux_vec
            for phase, mask in (("combat", combat), ("outside", ~combat)):
                sums = torch.stack((entropy.detach().masked_select(mask).sum(), accuracy[:, 1].masked_select(mask).sum()))
                self.phase_tallies[phase] = self.phase_tallies.get(phase, 0) + sums
        else:
            loss = pg + coefficient * kl.float()
        with torch.no_grad():
            step_kl = ((ratio.detach() - 1.0) - log_ratio.detach()).sum().double()
            self.approx_kl_sum = step_kl if self.approx_kl_sum is None else self.approx_kl_sum + step_kl
            self.approx_kl_count += len(micro)
            # Clipped: the bound is the smaller term, so the ratio no longer moves it.
            clipped = ((bounded * advantage < pushed) & (advantage != 0)).sum()
            # The ratios by the sign of the advantage: how many, how many above `OVER`, the largest.
            extremes = []
            for kind in (advantage < 0, advantage > 0):
                extremes += [kind.sum().to(ratio.dtype), (kind & (ratio > OVER)).sum().to(ratio.dtype),
                             torch.where(kind, log_ratio, torch.full_like(log_ratio, -math.inf)).max()]
            tally = torch.stack([
                ratio.sum(), clipped.to(ratio.dtype), kl.float().sum(), (advantage == 0).sum().to(ratio.dtype),
                *extremes]).double()
        self._seen = combine(self._seen, tally)
        self._all = combine(self._all, tally)
        self._samples += len(micro)
        self._samples_all += len(micro)
        if isinstance(self.kl, dict):
            source = micro[0].source
            kept, count = self._sources.get(source, (None, 0))
            self._sources[source] = (combine(kept, tally), count + len(micro))
        return loss, entropy, accuracy

    def flush(self):
        """The tally since the last flush and its macro-action count, the tally still on
        the device: what the trainer reads back with the step's own numbers (`means`)."""
        seen, samples = self._seen, self._samples
        self._seen, self._samples = None, 0
        return seen, samples

    @staticmethod
    def means(tally, samples):
        """The report of a tally (on any device; waits for it) over `samples` macro-actions."""
        count = max(samples, 1)
        seen = dict(zip(TALLY, tally.tolist() if tally is not None else [0.0] * len(TALLY)))
        extremes = {}
        for kind in RATIO_KINDS:
            counted = int(seen[f"{kind}_count"])
            extremes.update({f"ratio_samples_{kind}": counted, f"ratio_over_{kind}": int(seen[f"{kind}_over"]),
                             f"ratio_max_{kind}": math.exp(seen[f"{kind}_max_log_ratio"]) if counted else None})
        return dict(ratio_mean=seen["ratio"] / count, clip_fraction=seen["clipped"] / count, kl=seen["kl"] / count,
                    zero_share=seen["zero"] / count, **extremes)

    def take(self):
        """What was seen since the last `take` or `flush`, as means over its macro-actions."""
        return self.means(*self.flush())

    def _restore_local_totals(self):
        if self._local_totals is not None:
            (self._all, self._samples_all, self.approx_kl_sum, self.approx_kl_count,
             self.phase_tallies, self.ev_tallies, self.aux_tally, self._sources) = self._local_totals
            self._local_totals = None

    def sync_distributed(self, dist_ctx=None):
        """Publish global cumulative telemetry, retaining local totals for further replay."""
        ctx = dist_ctx or current_context()
        if not ctx.is_distributed:
            return
        self._restore_local_totals()
        self._local_totals = (self._all, self._samples_all, self.approx_kl_sum, self.approx_kl_count,
                              self.phase_tallies, self.ev_tallies, self.aux_tally, self._sources)
        device = ctx.device or current_context().device

        def vector(value, width):
            if value is None:
                return torch.zeros(width, dtype=torch.float64, device=device)
            return torch.as_tensor(value, dtype=torch.float64, device=device).reshape(width)

        def reduce_tally(tally, count):
            values = vector(tally, len(TALLY))
            maxima = values[list(MAXIMA)]
            if tally is None:
                maxima.fill_(-math.inf)
            all_reduce_tensor(maxima, ctx, torch.distributed.ReduceOp.MAX)
            packed = all_reduce_tensor(torch.cat((values, vector(count, 1))), ctx)
            packed[list(MAXIMA)] = maxima
            return packed[:-1], int(packed[-1])

        self._all, self._samples_all = reduce_tally(self._all, self._samples_all)
        if isinstance(self.kl, dict):
            sources = {}
            for source in sorted(self.kl):
                tally, count = reduce_tally(*self._sources.get(source, (None, 0)))
                if count:
                    sources[source] = tally, count
            self._sources = sources

        phases = ("combat", "outside")
        parts = [vector(self.approx_kl_sum, 1), vector(self.approx_kl_count, 1)]
        if self.joint:
            parts.extend(vector(self.phase_tallies.get(phase), 2) for phase in phases)
            parts.extend(vector(self.ev_tallies.get(phase), 5) for phase in phases)
            parts.append(vector(self.aux_tally, 3))
        reduced = all_reduce_tensor(torch.cat(parts), ctx).split([part.numel() for part in parts])
        self.approx_kl_sum = reduced[0][0]
        self.approx_kl_count = int(reduced[1][0])
        if self.joint and self._samples_all:
            self.phase_tallies = dict(zip(phases, reduced[2:4]))
            self.ev_tallies = dict(zip(phases, reduced[4:6]))
            self.aux_tally = reduced[6] if reduced[6][0].item() else None

    def summary(self):
        """The same over everything seen; with a κ for each source, by source too (`sources`)."""
        found = dict(self.means(self._all, self._samples_all), samples=self._samples_all)
        found["approx_kl"] = (
            float(self.approx_kl_sum.item() / self.approx_kl_count) if self.approx_kl_count and self.approx_kl_sum is not None else 0.0
        )
        if self.joint:
            found["entropy_by_phase"] = {k: float(t[0] / t[1].clamp_min(1)) for k, t in self.phase_tallies.items()}
            online_ev = {}
            for phase, vec in self.ev_tallies.items():
                n, sum_t, sum_t2, sum_e, sum_e2 = vec.tolist()
                if n > 1:
                    var_t = sum_t2 / n - (sum_t / n) ** 2
                    var_e = sum_e2 / n - (sum_e / n) ** 2
                    online_ev[phase] = round(1.0 - var_e / var_t, 5) if var_t > 1e-12 else None
                else:
                    online_ev[phase] = None
            found["online_ev_by_phase"] = online_ev
            if self.aux_tally is not None:
                aux_n, aux_correct, aux_hp_mae = self.aux_tally.tolist()
                found["aux_combat"] = (
                    dict(decisions=int(round(aux_n)), win_accuracy=round(aux_correct / aux_n, 4), hp_mae=round(aux_hp_mae / aux_n, 4))
                    if aux_n > 0 else dict(decisions=0, win_accuracy=None, hp_mae=None)
                )
        if isinstance(self.kl, dict):
            found["sources"] = {source: dict(self.means(tally, count), samples=count)
                                for source, (tally, count) in sorted(self._sources.items())}
        return found


def with_advantages(table, source, scale, *, advantage_scale=1.0, targets=None, aux=None):
    """A stream's batches with every sample's advantage, reported as `source`, weights
    times `scale`, and policy-gradient advantages scaled by `advantage_scale` (leaving
    the KL anchor weight at `scale`)."""
    def weigh(batch):
        try:
            priced = [([replace(item, source=source, weight=item.weight * scale,
                                advantage=table[item.run_id, item.index] * advantage_scale,
                                value_target=targets[item.run_id, item.index] if targets is not None else None,
                                aux_target=aux.get((item.run_id, item.index)) if aux is not None else None) for item in micro], prepared)
                      for micro, prepared in batch]
        except KeyError as missing:
            raise ProtocolError(f"Sampled decision {missing.args[0]} has no advantage; compute the "
                                "advantages of the round first") from None
        advantages = [item.advantage for micro, _ in priced for item in micro]
        return priced, dict(samples=len(advantages), zero=sum(a == 0 for a in advantages),
                            advantage_abs=sum(map(abs, advantages)))
    return weigh


class Reference:
    """The frozen policy a clipped update's KL is to, with the digest of its vocabulary.
    Without a model (`recorded`), the KL is to the distributions the decisions were
    drawn from: the reference is the policy that played the round."""

    def __init__(self, model, vocabulary_digest=None):
        self.model, self.vocabulary_digest = model, vocabulary_digest

    @classmethod
    def recorded(cls):
        return cls(None)

    @classmethod
    def load(cls, checkpoint, device):
        from main.network.checkpoint import load_model

        model, vocabulary, _ = load_model(checkpoint, device)
        return cls(model, vocabulary.digest)
