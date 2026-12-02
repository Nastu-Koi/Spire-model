"""Telemetry records real optimizer steps as they are made, without changing training."""

import copy
import time
from types import SimpleNamespace

import pytest
import torch

from main.play.testing import vocabulary_for
from main.network.config import ModelConfig, TrainConfig
from main.env.control import is_policy_frame
from main.learn.loader import batches
from main.data.shards import samples
from main.network.model import PolicyNetwork
from main.env.protocol import CHARACTERS
from main.play.testing import demonstration
from main.learn.trainer import SHAPES, Learner


def setup_learner():
    runs = [demonstration(character, "telemetry", 4, 2) for character in CHARACTERS]
    config = ModelConfig.tiny()
    vocabulary = vocabulary_for(runs, config)
    training = TrainConfig(optimizer="adamw", precision="no", loader_workers=0,
                           logical_batch_size=3, microbatch_size=1,
                           bootstrap_warmup_updates=0, update_stats_every=2, ascension=0)
    return Learner(PolicyNetwork(config), vocabulary, training), runs


def test_accuracy_counts_legal_top1_decisions_without_changing_replay_or_gradients(monkeypatch):
    model = PolicyNetwork(ModelConfig.tiny())
    width = model.config.hidden_size
    hidden = torch.zeros(4, 5, width)
    hidden[:, 0, 0] = 1
    hidden[:, 1:, 0] = torch.tensor([[10, 3, 1, 0], [8, 4, 1, 2],
                                    [9, 4, 1, 0], [5, 1, 3, 0]])
    hidden.requires_grad_()
    with torch.no_grad():
        for head in (model.query, model.key):
            head.weight.copy_(torch.eye(width))
    # Scores are the hidden values themselves: the head's norms would level them.
    model.query_norm = model.key_norm = torch.nn.Identity()
    monkeypatch.setattr(model, "hidden", lambda batch: hidden)
    prepared = SimpleNamespace(
        batch=SimpleNamespace(lengths=[5] * 4, actions=torch.tensor([[1, 2, 3, 4]] * 4)),
        masks=torch.tensor([[False, True, True, False], [True, True, False, True],
                            [False, True, False, False], [True, True, True, False]]),
        labels=torch.tensor([1, 1, 1, 2]), owners=torch.tensor([0, 0, 0, 1]), first=torch.tensor([0, 3]),
    )
    original = model.replay(prepared)
    measured = model.replay(prepared, with_accuracy=True)
    # The masked highest score in row 0 cannot win; row 2 is a forced choice.
    assert measured[2].tolist() == [[1, 2], [0, 1]]
    assert measured[2].dtype == torch.long and not measured[2].requires_grad
    assert len(original) == 2 and len(measured) == 3
    for actual, expected in zip(measured[:2], original):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    parameters = (hidden, model.query.weight, model.key.weight)
    before = torch.autograd.grad(-original[0].sum(), parameters)
    after = torch.autograd.grad(-measured[0].sum(), parameters)
    for actual, expected in zip(after, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_per_update_metrics_match_epoch_aggregate_without_changing_weights():
    learner, runs = setup_learner()
    baseline = Learner(copy.deepcopy(learner.model), learner.vocabulary, learner.config)
    # Exercise multiple microbatches and a short final logical batch.
    items = samples(runs)[:7]
    records = []

    def completed(metrics):
        assert metrics["updates"] == learner.updates
        assert len(records) + 1 == learner.updates
        assert metrics["learning_rates"]
        assert metrics["duration_seconds"] >= 0
        records.append(metrics)

    actual = learner._optimize(batches(items, learner.vocabulary, learner.config),
                               total=len(items), on_update=completed)
    expected = baseline._optimize(batches(items, baseline.vocabulary, baseline.config),
                                  total=len(items))
    assert [row["updates"] for row in records] == [1, 2, 3]
    assert [row["samples"] for row in records] == [3, 3, 1]
    assert [row["accuracy_decisions"] for row in records] == [
        sum(is_policy_frame(step["frame"]) for item in items[start:start + 3] for step in item.macro["steps"])
        for start in range(0, len(items), 3)
    ]
    for row in records:
        assert 0 <= row["accuracy_correct"] <= row["accuracy_decisions"]
        assert row["accuracy"] == row["accuracy_correct"] / row["accuracy_decisions"]
    assert actual["accuracy_correct"] == sum(row["accuracy_correct"] for row in records)
    assert actual["accuracy_decisions"] == sum(row["accuracy_decisions"] for row in records)
    assert actual["accuracy"] == actual["accuracy_correct"] / actual["accuracy_decisions"]
    assert actual["accuracy"] == expected["accuracy"]
    for name in ("loss", "entropy"):
        weighted = sum(row[name] * row["weight"] for row in records) / sum(row["weight"] for row in records)
        assert actual[name] == pytest.approx(weighted)
        assert actual[name] == pytest.approx(expected[name])
    for a, b in zip(learner.model.parameters(), baseline.model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_a_pass_counts_what_its_microbatches_computed_over_as_they_are_and_padded():
    learner, runs = setup_learner()
    items = samples(runs)[:7]
    logicals = list(batches(items, learner.vocabulary, learner.config))
    metrics = learner._optimize(iter(logicals), total=len(items))
    parts = [prepared for logical in logicals for _, prepared in logical]
    assert list(metrics["shapes"]) == sorted({item.source or "unknown" for item in items})
    shape = {key: sum(entry[key] for entry in metrics["shapes"].values()) for key in SHAPES}
    assert shape["microbatches"] == len(parts) == 7
    assert shape["rows"] == sum(len(prepared.batch.lengths) for prepared in parts)
    assert shape["tokens"] == sum(int(prepared.batch.lengths.sum()) for prepared in parts) <= shape["padded_tokens"]
    assert shape["padded_tokens"] == sum(len(prepared.batch.lengths) * prepared.batch.pad for prepared in parts)
    assert shape["tokens"] <= shape["pairs"] <= shape["padded_pairs"]


def test_the_time_an_update_waits_for_its_batch_is_told_apart_from_its_duration():
    learner, runs = setup_learner()
    items = samples(runs)[:7]

    def slowly(logicals):
        for logical in logicals:
            time.sleep(0.05)
            yield logical

    records = []
    metrics = learner._optimize(slowly(batches(items, learner.vocabulary, learner.config)),
                                total=len(items), on_update=records.append)
    assert len(records) == 3
    for row in records:
        assert 0.05 <= row["wait_seconds"] <= row["duration_seconds"]
    assert metrics["wait_seconds"] == pytest.approx(sum(row["wait_seconds"] for row in records))
    assert metrics["duration_seconds"] == pytest.approx(sum(row["duration_seconds"] for row in records))
    assert metrics["wait_seconds"] <= metrics["duration_seconds"]


def test_the_loaders_feeders_yield_the_processor_to_the_trainer(tmp_path):
    """A feeder (and so the workers it forks) runs at a higher niceness than the
    trainer, whose thread launching the step's kernels competes with dozens of them."""
    import multiprocessing
    import os

    from main.learn import loader
    from main.network.config import TrainConfig

    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    remains, remaining = context.Pipe(duplex=False)
    told, telling = context.Pipe(duplex=False)

    def report(connection, remainder, back):
        # No windows: the feeder sets itself up, sends its empty remainder, says it is
        # done and returns.
        loader._feed(connection, remainder, tmp_path, None, (0, []), None, None, TrainConfig(), False, 0)
        back.send(os.getpriority(os.PRIO_PROCESS, 0))

    process = context.Process(target=report, args=(sender, remaining, telling))
    process.start()
    sender.close()
    remaining.close()
    telling.close()
    assert receiver.recv() == ("done", 0)
    assert remains.recv() == []
    niceness = told.recv()
    process.join(timeout=30)
    assert process.exitcode == 0
    assert niceness == os.getpriority(os.PRIO_PROCESS, 0) + loader.FEEDER_NICE
