"""Entity grouping, public derived features, and additive multi-relations."""

import copy
import torch
from main.encoding.representation import observation
from main.encoding.vocabulary import Vocabulary
from main.encoding.batch import collate
from main.network.model import PolicyNetwork
from main.network.config import ModelConfig
from main.network.attention import relation_bias, relation_biases
from main.tests.test_encoding import frame, action


def test_object_binding_is_preserved_but_collection_order_is_not_a_feature():
    a = frame(
        [
            dict(
                ref="player",
                entity_type="player",
                hp=30,
                max_hp=60,
                modifiers=[
                    dict(content_id="A", stacks=2),
                    dict(content_id="B", stacks=8),
                ],
            )
        ],
        [action("one", "END_TURN"), action("two", "PLAY_CARD")],
    )
    b = copy.deepcopy(a)
    b["public"]["entities"][0]["modifiers"].reverse()
    c = copy.deepcopy(a)
    c["public"]["entities"][0]["modifiers"][0]["stacks"] = 8
    c["public"]["entities"][0]["modifiers"][1]["stacks"] = 2
    config = ModelConfig.tiny()
    vocab = Vocabulary.from_frames([a, b, c], config)
    model = PolicyNetwork(config).eval()
    with torch.no_grad():
        h = model.hidden(collate([observation(f) for f in [a, b, c]], vocab))[:, 0]
    torch.testing.assert_close(h[0], h[1], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(h[0], h[2])


def test_public_derivatives_keep_unknown_masks_and_plural_references():
    f = frame(
        [
            dict(
                ref="player", entity_type="player", hp=30, max_hp=60, energy=3, gold=50
            ),
            dict(ref="card", entity_type="card", cost=2, zone="hand"),
        ],
        [action("play", "PLAY_CARD", source=["card"]), action("end", "END_TURN")],
    )
    obs = observation(f)
    hero = {x.name: x for x in obs.tokens[obs.refs["player"]]}
    assert hero["hp_ratio"].number[0] == 0.5 and hero["missing_hp"].number[0] == 30
    played = {x.name: x for x in obs.tokens[obs.action_indices[0]]}
    assert played["energy_margin"].number[0] == 1
    f["public"]["entities"][0]["known_masks"] = {"hp": False}
    masked = observation(f)
    hero = {x.name: x for x in masked.tokens[masked.refs["player"]]}
    assert hero["hp_ratio"].number[1] == hero["missing_hp"].number[1] == 0


def test_multiple_relations_add_and_each_takes_a_gradient():
    table = torch.nn.Embedding(8, 2, padding_idx=0)
    edges = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 3]])
    valid = torch.tensor([[True, True]])
    bias = relation_bias(table, edges, valid)
    torch.testing.assert_close(bias[0, :, 0, 1], table.weight[2] + table.weight[3])
    bias[0, :, 0, 1].sum().backward()
    assert torch.equal(table.weight.grad[2], torch.ones(2))
    assert torch.equal(table.weight.grad[3], torch.ones(2))


def test_sdpa_bias_rounds_after_adding_relations_and_aligns_each_row():
    tables = [torch.nn.Embedding(4, 2) for _ in range(3)]
    valid = torch.tensor([[True] * 8 + [False]])
    edges = torch.tensor([[0, 1, 3, 1], [0, 1, 3, 2]])
    with torch.no_grad():
        for table in tables:
            # Rounding these separately before addition would lose the last bit.
            table.weight[1].fill_(1 + 1 / 256)
            table.weight[2].fill_(1 / 1024)
        packed = relation_biases(tables, edges, valid, sdpa_dtype=torch.bfloat16, elements=1)
        for table, bias in zip(tables, packed, strict=True):
            expected = relation_bias(table, edges, valid).bfloat16()
            assert torch.equal(bias, expected) and bias[0, 0, 1, 3] > 1
            assert bias.stride(-1) == 1 and bias.stride(-2) % 8 == 0


def test_summary_links_match_separate_biases_and_backpropagate_per_layer():
    tables = [torch.nn.Embedding(8, 2, padding_idx=0) for _ in range(3)]
    valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
    edges = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 3], [1, 1, 0, 4]])
    cells = torch.tensor([8, 28, 2, 19])
    directions = torch.tensor([0, 0, 1, 1])
    weights = torch.nn.Parameter(torch.randn(3, 2, 2))

    actual = relation_biases(
        tables, edges, valid, elements=64, summary_links=(cells, directions, weights)
    )
    expected = [
        relation_bias(table, edges, valid)
        + torch.zeros(32, 2).index_add(0, cells, layer[directions]).view(2, 4, 4, 2).permute(0, 3, 1, 2)
        for table, layer in zip(tables, weights, strict=True)
    ]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    sum(bias.masked_fill(~valid[:, None, None, :], 0).sum() for bias in actual).backward()
    torch.testing.assert_close(weights.grad, torch.full_like(weights, 2))
    for table in tables:
        torch.testing.assert_close(table.weight.grad[2:5], torch.ones(3, 2))
