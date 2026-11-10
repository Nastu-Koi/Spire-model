"""The structure of the shared policy: normalized queries and keys, depth-scaled
residual init, field attention, a relation table per layer, RMSNorm and no Linear
biases; and the parameter budget of the 200M configuration."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import main.network.model as network
from main.play.testing import vocabulary_for
from main.network.config import ModelConfig, TrainConfig
from main.data.shards import samples
from main.learn.loader import batches
from main.network.model import PolicyNetwork
from main.network.optim import _adamw_groups, _muon_parameter_ids, build_optimizer, clear_momentum
from main.play.testing import demonstration
from main.learn.trainer import Learner

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


NAMES = ("q_norm", "k_norm", "query_norm", "key_norm", "field_block", "relation.0")
SMALL = dict(hidden_size=256, num_heads=4, layers=24, ffn_size=704, local_size=128, local_heads=4,
             local_layers=2, vocabulary_size=8192, compile_blocks=True)
LARGE = dict(hidden_size=768, num_heads=12, layers=24, ffn_size=2304, local_size=384, local_heads=6,
             local_layers=2, vocabulary_size=8192, compile_blocks=True, checkpoint_layers=True)


def test_the_profiles_are_one_structure_at_two_sizes():
    for name, sizes in (("rtxpro6000.json", SMALL), ("rtxpro6000-200m.json", LARGE)):
        assert ModelConfig(**json.loads((CONFIGS / name).read_text())["model"]) == ModelConfig(**sizes)
    # A profile of the structure before this one names its version and is refused.
    with pytest.raises(ValueError, match="architecture version"):
        ModelConfig(**dict(SMALL, architecture_version=2))


def test_residual_branch_outputs_start_scaled_by_depth(monkeypatch):
    torch.manual_seed(0)
    scaled = PolicyNetwork(ModelConfig.tiny())
    # The same draws without the scaling, which draws nothing itself.
    monkeypatch.setattr(network, "scale_residual_outputs", lambda blocks: None)
    torch.manual_seed(0)
    plain = PolicyNetwork(ModelConfig.tiny())
    pairs = [(plain.blocks, scaled.blocks, 2), (plain.encoder.local_blocks, scaled.encoder.local_blocks, 1),
             ([plain.encoder.field_block], [scaled.encoder.field_block], 1)]
    for a, b, count in pairs:
        assert len(a) == count
        factor = 1 / math.sqrt(2 * count)
        for x, y in zip(a, b):
            torch.testing.assert_close(y.attention.output.weight, x.attention.output.weight * factor)
            torch.testing.assert_close(y.ffn.output.weight, x.ffn.output.weight * factor)
            torch.testing.assert_close(y.attention.qkv.weight, x.attention.qkv.weight)
            torch.testing.assert_close(y.ffn.input.weight, x.ffn.input.weight)


@pytest.mark.parametrize("backend", ["reference", "sdpa"])
def test_every_parameter_trains_with_either_attention_backend(backend):
    runs = [demonstration("Ironclad", f"opt-{i}", 4 + i, 2) for i in range(2)]
    config = replace(ModelConfig.tiny(), backend=backend)
    vocabulary = vocabulary_for(runs, config)
    torch.manual_seed(3)
    model = PolicyNetwork(config)
    training = TrainConfig(optimizer="adamw", precision="no", loader_workers=0,
                           logical_batch_size=3, microbatch_size=3, bootstrap_warmup_updates=0,
                           update_stats_every=1)
    learner = Learner(model, vocabulary, training)
    items = samples(runs)[:3]
    result = learner._optimize(batches(items, vocabulary, training), total=3)
    names = dict(model.named_parameters())
    assert result["updates"] == 1 and math.isfinite(result["loss"])
    assert all(any(tag in name for name in names) for tag in NAMES)
    # Queries and keys are normalized in every block: the global layers, the local one
    # and the field block.
    assert sum("q_norm" in n or "k_norm" in n for n in names) == 2 * (config.layers + config.local_layers + 1)
    assert {n for n in names if n.startswith("relation.")} == {f"relation.{i}.weight" for i in range(config.layers)}
    # No Linear layer keeps a bias; every norm is RMSNorm.
    assert [n for n in names if n.endswith(".bias")] == []
    assert all(isinstance(m, torch.nn.RMSNorm) for m in model.modules() if "Norm" in type(m).__name__)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in names.values())


def test_qk_norm_gains_train_under_adamw_without_decay():
    model = PolicyNetwork(ModelConfig.tiny())
    muon = _muon_parameter_ids(model)
    named = [(n, p) for n, p in model.named_parameters() if id(p) not in muon]
    norms = {id(p) for n, p in named if "q_norm" in n or "k_norm" in n}
    assert norms and not norms & muon
    groups = _adamw_groups(named, TrainConfig())
    holding = [g for g in groups if norms & {id(p) for p in g["params"]}]
    assert [g["name"] for g in holding] == ["backbone_no_decay"]
    assert holding[0]["weight_decay"] == 0.0


def test_the_fields_of_a_programs_real_nodes_encode_as_the_padded_rows_did():
    """A program group carries the fields of its real nodes with their rows in the
    padded layout (`ProgramGroup.nodes`): encoding them compact and scattering into
    zeros gives what encoding every padded row gave, as the padding rows came out zero."""
    from main.encoding.batch import Fields
    from main.network.policy import prepare_decisions
    from main.tests.test_sampling import FRAMES, build

    model, vocabulary = build(FRAMES)
    batch = prepare_decisions(vocabulary, FRAMES)[1].batch
    encoder = model.encoder
    assert any(len(group.lengths) > 1 for group in batch.programs)
    with torch.no_grad():
        for group in batch.programs:
            count, length, compact = len(group.lengths), group.length, group.fields
            assert len(compact.ids) == int(group.lengths.sum()) < count * length or count * length == len(compact.ids)
            width = compact.ids.shape[1]
            padded = Fields(*(getattr(compact, name).new_zeros((count * length, width, *getattr(compact, name).shape[2:]))
                              .index_copy_(0, group.nodes, getattr(compact, name))
                              for name in ("ids", "kinds", "numbers", "mask")))
            reference = encoder.fields(padded)
            scattered = reference.new_zeros(reference.shape).index_copy_(0, group.nodes, encoder.fields(compact))
            torch.testing.assert_close(scattered, reference, atol=1e-6, rtol=1e-6)


def test_field_attention_keeps_rows_without_fields_finite():
    from main.encoding.batch import Fields
    config = ModelConfig.tiny()
    torch.manual_seed(0)
    encoder = PolicyNetwork(config).encoder
    rows, width = 3, 4
    ids = torch.randint(1, config.vocabulary_size, (rows, width))
    kinds = torch.randint(1, config.field_size, (rows, width))
    numbers = torch.zeros((rows, width, 4))
    mask = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)
    out = encoder.fields(Fields(ids, kinds, numbers, mask))
    assert out.shape == (rows, config.local_size) and torch.isfinite(out).all()
    # A row without fields carries nothing into the sum: the norm of zero.
    torch.testing.assert_close(out[2], encoder.field_norm(torch.zeros(config.local_size)))


def test_optimizer_groups_cover_the_structure():
    model = PolicyNetwork(ModelConfig.tiny())
    muon = _muon_parameter_ids(model)
    names = {id(p): n for n, p in model.named_parameters()}
    in_muon = {names[i] for i in muon}
    assert {n for n in in_muon if n.startswith("encoder.field_block")} == {
        "encoder.field_block.attention.qkv.weight", "encoder.field_block.attention.output.weight",
        "encoder.field_block.ffn.input.weight", "encoder.field_block.ffn.output.weight"}
    assert not any(n.startswith(("relation.", "query", "key")) for n in in_muon)
    rest = [(n, p) for n, p in model.named_parameters() if id(p) not in muon]
    groups = {g["name"]: {names[id(p)] for p in g["params"]} for g in _adamw_groups(rest, TrainConfig())}
    assert {n for n in groups["embedding_no_decay"] if n.startswith("relation.")} == {
        f"relation.{i}.weight" for i in range(model.config.layers)}
    assert groups["head_no_decay"] == {"query_norm.weight", "key_norm.weight"}
    assert groups["head_decay"] == {"query.weight", "key.weight"}
    assert set(groups) == {"embedding_no_decay", "backbone_decay", "backbone_no_decay", "head_decay", "head_no_decay"}


def test_cleared_momentum_no_longer_moves_the_muon_matrices():
    """Muon steps at full size along its momentum whatever the gradient is: on a zero gradient the
    buffers of earlier gradients still move the matrices, and cleared they do not. AdamW's
    state stays."""
    torch.manual_seed(0)
    model = PolicyNetwork(ModelConfig.tiny())
    optimizer = build_optimizer(model, TrainConfig(weight_decay=0.0))
    matrices = [p for group in optimizer.muon.param_groups for p in group["params"]]

    def moved(gradient):
        for parameter in model.parameters():
            parameter.grad = gradient(parameter)
        before = [p.detach().clone() for p in matrices]
        optimizer.step()
        return max(float((p.detach() - b).abs().max()) for p, b in zip(matrices, before))

    assert moved(torch.randn_like) > 0
    assert moved(torch.zeros_like) > 0
    first_moments = {key: state["exp_avg"].clone() for key, state in optimizer.adamw.state.items()}
    assert clear_momentum(optimizer) == len(matrices) > 0
    assert moved(torch.zeros_like) == 0
    assert all(float(first_moments[key].abs().max()) > 0 for key in first_moments)
    for key, state in optimizer.adamw.state.items():
        # One more step on a zero gradient decays AdamW's first moment by β1 and nothing else.
        torch.testing.assert_close(state["exp_avg"], first_moments[key] * 0.9)
    # Plain AdamW has no such buffers.
    assert clear_momentum(build_optimizer(model, TrainConfig(optimizer="adamw"))) == 0


def test_200m_configuration_meets_its_budget():
    spec = json.loads((CONFIGS / "rtxpro6000-200m.json").read_text())
    config = ModelConfig(**spec["model"])
    training = TrainConfig(**spec["training"])
    assert config.hidden_size // config.num_heads == 64 == config.local_size // config.local_heads
    # Same vocabulary layout as the 20M profile, so the data pipeline is shared.
    assert (config.vocabulary_size, config.field_size, config.relation_size) == (8192, 1024, 128)
    with torch.device("meta"):
        model = PolicyNetwork(config)
    total = sum(p.numel() for p in model.parameters())
    assert 185e6 <= total <= 205e6
    # The relation bias is [sequences, heads, tokens, tokens]: pairs x heads stays
    # near the 20M profile's budget (41943040 pairs x 4 heads).
    assert training.pair_budget * config.num_heads <= 41943040 * 4 * 1.25
    assert training.token_budget * config.hidden_size <= 163840 * 256 * 2


def test_the_biases_of_every_layer_from_one_scatter_equal_the_layers_own():
    from main.network.attention import relation_bias, relation_biases

    torch.manual_seed(0)
    tables = torch.nn.ModuleList([torch.nn.Embedding(16, 4, padding_idx=0) for _ in range(5)])
    for table in tables:
        torch.nn.init.normal_(table.weight)
        with torch.no_grad():
            table.weight[0].zero_()
    valid = torch.tensor([[True] * 6 + [False] * 2, [True] * 3 + [False] * 5, [True] * 8])
    # Several relations between one pair add up; a padded key is masked whatever its relations.
    edges = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 7], [0, 5, 7, 1], [1, 0, 1, 9], [2, 7, 0, 15], [2, 7, 0, 15]])
    expected = [relation_bias(table, edges, valid) for table in tables]
    for elements in (1 << 26, 1):  # every table at once; one at a time
        found = relation_biases(list(tables), edges, valid, elements=elements)
        assert len(found) == len(tables) and all(torch.equal(a, b) for a, b in zip(found, expected))
        assert all(bias.is_contiguous() for bias in found)
    # Built in the attention's dtype from the start: a pair's single relation rounds as
    # the FP32 bias would; several relations are summed in that dtype, so their sum is
    # off by up to a unit in the last place of the summands.
    halves = relation_biases(list(tables), edges, valid, dtype=torch.bfloat16)
    assert halves[1].dtype == torch.bfloat16
    largest = max(float(table.weight.abs().max()) for table in tables)
    for half, full in zip(halves, expected):
        assert torch.equal(torch.isinf(half), torch.isinf(full))
        finite = torch.isfinite(full)
        assert torch.allclose(half[finite].float(), full[finite], rtol=2 ** -7, atol=largest * 2 ** -7)
    assert torch.equal(relation_biases(list(tables), edges[:0], valid)[2], relation_bias(tables[2], edges[:0], valid))
    # The gradients are the tables' own, and the padding row takes none.
    sum(bias.masked_fill(~torch.isfinite(bias), 0).pow(2).sum() for bias in expected).backward()
    wanted = [table.weight.grad.clone() for table in tables]
    for table in tables:
        table.weight.grad = None
    sum(bias.masked_fill(~torch.isfinite(bias), 0).pow(2).sum() for bias in relation_biases(list(tables), edges, valid)).backward()
    assert all(torch.allclose(table.weight.grad, grad) for table, grad in zip(tables, wanted))
    assert all(table.weight.grad[0].eq(0).all() for table in tables)


@pytest.mark.parametrize("backend", ["reference", "sdpa"])
def test_a_block_on_the_real_tokens_only_computes_the_padded_blocks_values(backend):
    """The global layers take only the real tokens (`Block.forward` with `slots`): each
    real token's output, and the gradient it sends back, are those of the padded pass."""
    from main.network.attention import relation_bias
    from main.network.model import Block

    torch.manual_seed(0)
    block = Block(16, 4, 24, backend=backend)
    table = torch.nn.Embedding(8, 4, padding_idx=0)
    torch.nn.init.normal_(table.weight)
    lengths = torch.tensor([5, 2, 7])
    rows, pad = len(lengths), 7
    valid = torch.arange(pad)[None, :] < lengths[:, None]
    edges = torch.tensor([[0, 1, 2, 3], [0, 4, 0, 1], [2, 6, 5, 7], [1, 0, 1, 2]])
    bias = relation_bias(table, edges, valid)
    row = torch.repeat_interleave(torch.arange(rows), lengths)
    starts = lengths.cumsum(0) - lengths
    slots = row * pad + torch.arange(int(lengths.sum())) - starts[row]
    real = torch.randn(int(lengths.sum()), 16, requires_grad=True)
    padded = real.new_zeros(rows * pad, 16).index_copy(0, slots, real).view(rows, pad, 16)
    expected = block(padded, valid, bias).reshape(rows * pad, 16)
    flat = block(real, valid, bias, slots)
    torch.testing.assert_close(flat, expected.index_select(0, slots), rtol=1e-5, atol=1e-6)
    # The padding of the padded pass stays zero.
    assert expected.view(rows, pad, 16)[~valid].abs().max() == 0
    weights = torch.randn_like(flat)
    (gradient,) = torch.autograd.grad((expected.index_select(0, slots) * weights).sum(), real)
    (flat_gradient,) = torch.autograd.grad((flat * weights).sum(), real)
    torch.testing.assert_close(flat_gradient, gradient, rtol=1e-5, atol=1e-6)


def test_a_strict_resume_takes_the_profiles_capacity_but_nothing_the_optimizer_was_built_under():
    """How a logical batch is split and packed (budgets, buckets, loader processes) never
    changes its samples or weights: a resumed run takes the profile's. The rest must agree."""
    saved = TrainConfig(token_budget=49152, microbatch_size=512, loader_workers=2, loader_feeders=2)
    profile = replace(saved, token_budget=98304, microbatch_size=256, loader_workers=4, loader_feeders=3,
                      token_buckets=[64, 128, 256, 4096], other_temperature=0.7)
    resumed = saved.with_sampling(profile)
    assert (resumed.token_budget, resumed.microbatch_size, resumed.loader_workers, resumed.loader_feeders) == \
        (98304, 256, 4, 3)
    assert resumed.token_buckets == [64, 128, 256, 4096] and resumed.other_temperature == 0.7
    with pytest.raises(ValueError, match="logical_batch_size"):
        saved.with_sampling(replace(profile, logical_batch_size=1024))
