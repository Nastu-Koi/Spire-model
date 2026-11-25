"""One pass of the clipped objective over a round's waves of sampled decisions.

What a round teaches, with the advantages written beside each wave's shards (an outside
round's GAE, `main/iterate.py`; a fight round's group advantages, `main/learn/fight_groups.py`)
and the batches of its waves (`main/learn/batches.py`), by the clipped objective
(`main/learn/clipped.py`): a clipped ratio of the tempered policy and a KL to a reference.

The weights are each wave's share weights times its share of the decisions; the trainer sums
Σ w_i L_i on the scale of the round's decisions (`trainer.Learner.fit`).
"""

from main.data.shards import extent
from main.env.protocol import ProtocolError
from main.learn import batches, streams
from main.learn.clipped import CLIP, KL, Clipped, with_advantages


def group_update(learner, waves, reference, *, clip=CLIP, kl=KL, updates=None, window_shards=8, on_update=None,
                 weight_cap=streams.WEIGHT_CAP, shares=None, accumulate=1, budgets=None, phase_weights="even",
                 once=False, advantage_scales=None, joint_values=False):
    """One pass over a round's waves with the clipped objective (`Clipped`): every logical
    batch draws from each wave's decisions in proportion to `shares` (each wave's share of
    the round's decisions by default, `batches.wave_shares`) at the wave's capped share
    weights (`streams.buffer_weights`: by phase group, or with `phase_weights` `even` every
    decision of a wave alike, the plain policy gradient); `reference` is the frozen policy
    network the KL is to (`Reference`), or `Reference.recorded()`: the distributions the
    decisions were drawn from. `waves` maps a wave's name to its directory. `kl` is the KL's
    coefficient, or {wave: κ}. `budgets` ({wave: tokens}) packs a wave's microbatches to a
    token budget of its own, the profile's for the others. `updates` sets the pass in
    logical batches (`batches.pass_updates` sees every wave about once at the default
    shares); without it the largest wave does. Every `accumulate` logical batches make one
    optimizer step (`trainer.Learner.fit`). With `once=True`, every wave is drained in a
    single pass at its collected macro proportions while `shares` sets each wave's loss
    weight and `advantage_scales` ({wave: scale}) scales policy-gradient advantages
    independently of the KL anchor. Returns the pass's metrics, with `groups`: what
    each wave drew from and what the objective saw."""
    if not waves:
        raise ValueError("An update needs at least one wave")
    if isinstance(kl, dict) and set(kl) != set(waves):
        raise ValueError("A KL coefficient for every wave, nothing else")
    if budgets is not None and not set(budgets) <= set(waves):
        raise ValueError("Token budgets are of the update's waves")
    coefficients = dict(kl) if isinstance(kl, dict) else dict.fromkeys(waves, kl)
    budgets = budgets or {}
    adv_scales = dict.fromkeys(waves, 1.0)
    if advantage_scales is not None:
        if set(advantage_scales) != set(waves) or any(v <= 0 for v in advantage_scales.values()):
            raise ValueError("Advantage scales must give a positive scale for every wave")
        adv_scales = dict(advantage_scales)
    if reference.vocabulary_digest is not None and reference.vocabulary_digest != learner.vocabulary.digest:
        raise ProtocolError("The reference policy has another vocabulary than the policy it anchors")
    config = learner.config
    data = batches.priced_waves(waves)
    macros = {name: shards.macros for name, (shards, _) in data.items()}
    shares = dict(batches.wave_shares(macros) if shares is None else shares)
    if set(shares) != set(macros):
        raise ValueError("The shares name every wave, nothing else")
    if once and updates is not None:
        raise ValueError("A single pass drains both waves without an update limit")
    batch_shares = batches.wave_shares(macros) if once else shares
    counts = streams.sizes(config.logical_batch_size, batch_shares)
    total = sum(macros.values())
    primary = max(waves, key=lambda name: macros[name])
    window = max(1, window_shards // len(macros))
    feeders = streams.stream_feeders(config, shares)
    # Without a KL a decision whose advantage is 0 has a loss of 0 and no gradient: it stays in
    # its batch, unpacked and never run (`loader.pack`, `trainer.Learner.fit`).
    skips = {name: (frozenset(key for key, value in table.items() if value == 0) if not coefficients[name] and not joint_values else None)
             for name, (_, table) in data.items()}
    from main.learn.advantage import read_targets
    parts = {name: (streams.batches(learner, shards,
                                    streams.buffer_weights(shards.source_counts, weight_cap, phase_weights),
                                    counts[name], window, feeders[name], skips[name], budgets.get(name)),
                    with_advantages(table, name, shares[name] if once else shards.macros / total,
                                    advantage_scale=adv_scales[name],
                                    targets=read_targets(waves[name]) if joint_values else None))
             for name, (shards, table) in data.items()}
    joint = streams.Joint(parts, primary, updates, once=once)
    objective = Clipped(reference.model, clip=clip, kl=kl, joint=joint_values)

    def told(metrics):
        done = joint.last
        on_update(dict(
            metrics, **{f"{name}_loss": metrics["sources"].get(name, {}).get("loss") for name in waves},
            **{f"{name}_zero_share": done[name]["zero"] / max(done[name]["samples"], 1) if name in done else None
               for name in waves}))

    metrics = learner.fit(joint, total=total, on_update=told if on_update else None, objective=objective,
                          accumulate=accumulate)

    def wave(name, shards):
        seen = joint.seen[name]
        samples = sum(entry["samples"] for entry in seen)
        return dict(batches=len(seen), samples=samples,
                    zero_share=sum(entry["zero"] for entry in seen) / max(samples, 1),
                    advantage_abs=sum(entry["advantage_abs"] for entry in seen) / max(samples, 1),
                    data=extent(shards))

    metrics["groups"] = dict(
        clip=clip, kl=dict(kl) if isinstance(kl, dict) else kl, shares=shares, sizes=counts, decisions=total,
        accumulate=accumulate,
        unrun=sum(len(skip) for skip in skips.values() if skip),
        batch=config.logical_batch_size * accumulate,
        waves={name: wave(name, shards) for name, (shards, _) in data.items()},
        losses={name: metrics["sources"].get(name, {}).get("loss") for name in waves},
        weight_cap=weight_cap or None, phase_weights=phase_weights, seen=objective.summary(),
        **({"advantage_scales": adv_scales} if advantage_scales is not None else {}),
        **({"budgets": dict(budgets)} if budgets else {}))
    return metrics
