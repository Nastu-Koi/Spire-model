"""A training replay packs each distinct entity row once (`collate(distinct=True)`): the
encoder's output, and so every log-probability and gradient, is that of one row per token."""

from dataclasses import replace

import torch

from main.play.testing import vocabulary_for
from main.data.shards import samples
from main.encoding.batch import collate
from main.env.control import is_policy_frame
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.network.policy import observer, prepare_replay
from main.play.testing import demonstration


def test_a_replay_of_distinct_rows_trains_as_one_of_every_row():
    runs = [demonstration("Ironclad", f"rows-{i}", 3 + i, 2) for i in range(2)]
    config = replace(ModelConfig.tiny(), checkpoint_layers=True)
    vocabulary = vocabulary_for(runs, config)
    steps = [item.macro["steps"] for item in samples(runs)[:8]]
    distinct = prepare_replay(vocabulary, steps)
    batch = distinct.batch
    # The decisions repeat their entities: far fewer rows than tokens.
    assert batch.token_index is not None and len(batch.tokens.ids) < int(batch.lengths.sum())
    assert batch.token_index.shape == (int(batch.lengths.sum()),)
    every = replace(distinct, batch=collate(
        [observer(vocabulary)(step["frame"]) for macro in steps for step in macro
         if is_policy_frame(step["frame"])],
        vocabulary, batch.pad))
    assert every.batch.token_index is None and len(every.batch.tokens.ids) == int(batch.lengths.sum())
    torch.manual_seed(1)
    model = PolicyNetwork(config).train()
    found = []
    for prepared in (distinct, every):
        model.zero_grad(set_to_none=True)
        log_prob, entropy = model.replay(prepared)
        (log_prob.sum() + entropy.sum()).backward()
        found.append((log_prob.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}))
    (a, ga), (b, gb) = found
    assert torch.allclose(a, b, atol=1e-5)
    assert ga.keys() == gb.keys() and all(torch.allclose(ga[n], gb[n], atol=1e-5) for n in ga)
