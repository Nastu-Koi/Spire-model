from dataclasses import replace

import numpy as np
import pytest
import torch

from main.encoding import behavior
from main.encoding.representation import observation
from main.encoding.vocabulary import Vocabulary
from main.network.attention import Attention
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.network.policy import group_logs, native_logs, prepare_decisions
from main.tests.test_encoding import action, frame, map_frame
from main.tests.test_reviewed_mechanisms import battle


def cards():
    entities = [dict(entity_type="card", ref=name, zone="deck", content_id="CARD.STRIKE_IRONCLAD",
                     cost=1, stats={"Damage": 6}) for name in ("a", "b", "c")]
    entities.append(dict(entities[0], ref="d", content_id="CARD.DEFEND_IRONCLAD", stats={"Block": 5}))
    return frame(entities, [action(e["ref"], "SELECT_ONE", source=[e["ref"]]) for e in entities],
                 phase="card_select")


def test_equivalent_actions_only_normalize_once_and_teacher_mass_round_trips():
    raw = cards()
    obs = observation(raw, single_stack=True)
    assert obs.slot_refs == ["a", "d"]
    ix, members = obs.candidate_layout(raw["legal"]["candidates"])
    assert ix == [0, 0, 0, 1]
    teacher = group_logs(ix, np.log([.3, .2, .15, .35]), len(members))
    np.testing.assert_allclose(np.exp(teacher), [.65, .35])
    np.testing.assert_allclose(group_logs(ix, native_logs(teacher, ix, members), 2), teacher)
    # A cached bank may include an unavailable representative of a still legal group.
    assert [c["candidate_ref"] for c in obs.candidate_layout(raw["legal"]["candidates"][1:])[1][0]] == ["b", "c"]
    raw["public"]["entities"][1]["enchantment"] = "ENCHANTMENT.SPIRAL"
    assert len(observation(raw, single_stack=True).slot_refs) == 3
    for e in raw["public"]["entities"]:
        e["zone"] = "hand"
    hand = observation(raw, single_stack=True)
    assert len(hand.slot_refs) == len(set(hand.refs[k] for k in "abcd")) == 4


def test_shop_reads_shelf_price_and_balance_again_after_a_purchase():
    def shop(price, gold):
        raw = frame([dict(entity_type="player", ref="p", gold=gold),
                     dict(entity_type="shop_item", ref="item", content_id="RELIC.ANCHOR", price=price),
                     dict(entity_type="shop_item", ref="dear", content_id="RELIC.BAG_OF_PREPARATION", price=400)],
                    [action("buy", "BUY_ITEM", source=["item"]), action("leave", "LEAVE_ROOM")], phase="shop")
        return observation(raw, single_stack=True)
    def value(row, name):
        return next(f.number[0] for f in row if f.name == name)
    original, next_frame = shop(80, 130), shop(40, 65)
    for obs, price, balance in ((original, 80, 50), (next_frame, 40, 25)):
        assert value(obs.tokens[obs.refs["item"]], "price") == price
        assert value(obs.tokens[obs.action_indices[0]], "gold_margin") == balance
        assert "dear" in obs.refs and obs.slot_refs == ["buy", "leave"]


def test_all_global_layers_read_the_same_tokens_and_routes_have_one_score_each():
    raw = map_frame()
    model = PolicyNetwork(ModelConfig.tiny())
    vocab = Vocabulary.from_frames([raw], model.config)
    (obs,), decisions = prepare_decisions(vocab, [raw])
    query_rows = [i for i, row in enumerate(obs.tokens) if any(f.symbol == "entity_type=route_summary" for f in row)]
    assert len(query_rows) == 8
    links = [{b for a, b, role in obs.edges if a == ix and role == "route_summary"} for ix in obs.action_indices]
    assert len(links) == 2 and all(len(group) == 4 for group in links) and links[0].isdisjoint(links[1])
    lengths = []
    hooks = [block.register_forward_pre_hook(lambda _, args: lengths.append(args[0].shape[1]))
             for block in model.blocks]
    try:
        _, _, _, scores = model.choose(decisions, sample=False, distributions=True)
        scores[0, 0].backward()
    finally:
        for hook in hooks:
            hook.remove()
    assert lengths == [len(obs.tokens)] * model.config.layers and scores.shape == (1, 2)
    assert model.encoder.route_queries.grad.abs().sum() > 0


def test_verified_power_rule_is_shared_across_sources_and_holders():
    obs = observation(battle(), single_stack=True)
    nodes = {b for a, b, role in obs.edges if role == "uses_power_rule" and a in
             {obs.refs[k] for k in ("card:0", "buff", "enemy-buff")}}
    assert len(nodes) == 1
    for name in ("card:0", "buff", "enemy-buff"):
        assert (obs.refs[name], next(iter(nodes)), "uses_power_rule") in obs.edges
    assert (obs.refs["buff"], obs.refs["player"], "owner") in obs.edges
    assert (obs.refs["enemy-buff"], obs.refs["foe"], "owner") in obs.edges


def test_reference_segments_survive_packing_multiple_workers():
    from main.play import wire

    raw = [map_frame(), battle()]
    model = PolicyNetwork(ModelConfig.tiny()).eval()
    vocab = Vocabulary.from_frames(raw, model.config)
    _, dense = prepare_decisions(vocab, raw)
    messages = []
    for i, frame in enumerate(raw):
        obs, decision = prepare_decisions(vocab, [frame], tensors=False)
        messages.append(wire.pack(decision, obs, wire.Sent(i)))
    joined, _ = wire.unpack(messages, wire.tables(model, len(raw)))
    targets = dense.batch.reference_targets
    assert torch.equal(targets, targets.sort(stable=True).values)
    assert len(targets.unique()) < len(targets)
    for name in ("reference_targets", "reference_sources", "reference_roles"):
        assert torch.equal(getattr(dense.batch, name), getattr(joined.batch, name))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA autocast")
def test_bf16_packed_queries_and_keys_preserve_learned_norms():
    attention = Attention(288, 6).cuda().eval().requires_grad_(False)
    attention.q_norm.weight.uniform_(0.1, 1.9)
    attention.k_norm.weight.uniform_(-1.5, 1.5)
    x = torch.randn(3, 13, 288, device="cuda")
    valid = torch.arange(13, device="cuda")[None, :] < torch.tensor([[8], [12], [13]], device="cuda")
    bias = torch.randn(3, 6, 13, 13, device="cuda").masked_fill(~valid[:, None, None, :], -torch.inf)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.enable_grad():
            expected = attention(x, valid, bias)
        with torch.no_grad():
            assert torch.equal(attention(x, valid, bias), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
def test_graph_replay_retains_all_scores_and_tracks_weight_updates():
    raw = [map_frame(), cards(), battle()]
    cfg = replace(ModelConfig.tiny(), backend="sdpa")
    vocab = Vocabulary.from_frames(raw, cfg)
    model = PolicyNetwork(cfg).cuda().eval()
    _, decisions = prepare_decisions(vocab, raw)
    batch = decisions.to("cuda")
    with torch.no_grad():
        def scores(graph):
            model.graphed(graph)
            return model.choose(batch, sample=False, distributions=True)[-1].clone()
        expected = scores(False)
        for _ in range(4):
            actual = scores(True)
        assert model._graphs.replays >= 2
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        next(model.blocks[0].parameters()).add_(0.3)
        changed = scores(True)
        torch.testing.assert_close(changed, scores(False), rtol=1e-4, atol=1e-5)
        assert not torch.equal(changed, actual)


def test_forecast_version_is_checked_separately_from_legacy_catalog(tmp_path, monkeypatch):
    from main.network.checkpoint import save_checkpoint, load_model

    for version in (6, 7):
        config = replace(ModelConfig.tiny(), architecture_version=version)
        vocab = Vocabulary.from_frames([], config)
        save_checkpoint(tmp_path / str(version), PolicyNetwork(config), vocab)
    monkeypatch.setattr(behavior, "forecast_digest", lambda **kwargs: "different")
    with pytest.raises(ValueError, match="forecast rules"):
        load_model(tmp_path / "7")
    assert load_model(tmp_path / "6")[0].config.architecture_version == 6
