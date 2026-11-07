"""Structure version 4 reads a frame with the cards that read alike merged (ADR 0006):
one token per group of a zone's equal cards, with a `copies` field; candidates stay one
per engine candidate and name the group's token."""

import copy
from dataclasses import replace

import pytest
import torch

from main.play.testing import vocabulary_for
from main.encoding.representation import observation
from main.encoding.vocabulary import Vocabulary, merges_cards, names_from_frames
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.network.policy import prepare_decisions
from main.play.testing import demonstration


def _frame():
    """A card selection of the test demonstrations: seven hand cards, one candidate each."""
    run = demonstration("Silent", "merge-0", 7, 2)
    frame = next(step["frame"] for macro in run["macros"] for step in macro["steps"]
                 if any(e.get("entity_type") == "card" for e in step["frame"]["public"]["entities"]))
    return copy.deepcopy(frame)


def _cards(frame):
    return {e["ref"]: e for e in frame["public"]["entities"] if e.get("entity_type") == "card"}


def _alike(frame, refs, zone="deck"):
    """Make the cards `refs` equal to the first of them, in `zone`."""
    cards = _cards(frame)
    first = cards[refs[0]]
    first["zone"] = zone
    for ref in refs[1:]:
        cards[ref].clear()
        cards[ref].update(copy.deepcopy(first), ref=ref)
    return frame


def _token(obs, ref):
    return obs.tokens[obs.refs[ref]]


def _copies(row):
    return next((f.number[0] for f in row if f.name == "copies"), None)


def test_equal_cards_of_a_zone_become_one_token_and_their_candidates_name_it():
    frame = _alike(_frame(), ["card:0", "card:2", "card:4"])
    plain, merged = observation(frame), observation(frame, merge_cards=True)
    assert len(merged.tokens) == len(plain.tokens) - 2
    assert merged.refs["card:0"] == merged.refs["card:2"] == merged.refs["card:4"]
    assert _copies(_token(merged, "card:0")) == 3 and _copies(_token(plain, "card:0")) is None
    # Candidates stay one per engine candidate, in the same order.
    assert merged.slot_refs == plain.slot_refs and len(merged.action_indices) == len(plain.action_indices)
    assert merged.action_indices == list(range(len(merged.tokens) - len(merged.slot_refs), len(merged.tokens)))
    token = merged.refs["card:0"]
    sources = {merged.action_indices[i] for i, slot in enumerate(merged.slot_refs) if slot in {"card:0", "card:2", "card:4"}}
    assert len(sources) == 3 and all((action, token, "source") in merged.edges for action in sources)
    # No pair keeps two edges of one role.
    assert len(set(merged.edges)) == len(merged.edges)


def test_zones_fields_and_selection_keep_cards_apart():
    frame = _alike(_frame(), ["card:0", "card:2"], zone="draw_pile")
    _cards(frame)["card:4"].update(copy.deepcopy(_cards(frame)["card:0"]), ref="card:4", zone="discard_pile")
    merged = observation(frame, merge_cards=True)
    assert merged.refs["card:0"] == merged.refs["card:2"] != merged.refs["card:4"]
    # A field apart (a cost) keeps a card apart.
    frame = _alike(_frame(), ["card:0", "card:2"])
    _cards(frame)["card:2"]["cost"] = 3
    assert len({observation(frame, merge_cards=True).refs[r] for r in ("card:0", "card:2")}) == 2
    # A selected card is marked: it leaves its group.
    frame = _alike(_frame(), ["card:0", "card:2", "card:4"])
    frame["public"]["selection_context"]["selected_refs"] = ["card:2"]
    merged = observation(frame, merge_cards=True)
    assert merged.refs["card:0"] == merged.refs["card:4"] != merged.refs["card:2"]
    assert _copies(_token(merged, "card:0")) == 2


def test_without_merging_a_frame_reads_as_before():
    frame = _alike(_frame(), ["card:0", "card:2"])
    plain, again = observation(frame), observation(frame, merge_cards=False)
    assert plain.tokens == again.tokens and plain.edges == again.edges and plain.refs == again.refs


def test_a_version_4_vocabulary_merges_and_says_so_in_its_digest():
    v3, v4 = ModelConfig.tiny(), replace(ModelConfig.tiny(), architecture_version=4)
    assert not merges_cards(v3) and merges_cards(v4)
    plain, merging = Vocabulary.from_frames([], v3), Vocabulary.from_frames([], v4)
    assert merging.merge_cards and not plain.merge_cards and plain.digest != merging.digest
    assert Vocabulary.from_state(merging.state(), v4).merge_cards
    assert merging.expanded().merge_cards and merging.expanded().digest == merging.digest
    assert "copies" in names_from_frames((), merge_cards=True)[1]
    assert "copies" not in names_from_frames(())[1] and "copies" not in plain.fields.names


def test_the_candidates_of_merged_copies_score_alike():
    frame = _alike(_frame(), ["card:0", "card:2", "card:4"])
    runs = [demonstration("Silent", "merge-0", 7, 2)]
    config = replace(ModelConfig.tiny(), architecture_version=4)
    vocabulary = vocabulary_for(runs, config)
    assert vocabulary.merge_cards
    (obs,), decisions = prepare_decisions(vocabulary, [frame])
    assert _copies(_token(obs, "card:0")) == 3
    assert vocabulary.unregistered() == [] or all("copies" not in name for name in vocabulary.unregistered())
    torch.manual_seed(0)
    model = PolicyNetwork(config).eval()
    with torch.no_grad():
        _, _, _, logits = model.choose(decisions, sample=False, distributions=True)
    scores = {slot: float(logits[0, i]) for i, slot in enumerate(obs.slot_refs)}
    # Alike up to rounding: the copies' candidates sit at different places of one pass.
    assert scores["card:2"] == pytest.approx(scores["card:0"], abs=1e-5) == scores["card:4"]
    assert max(scores.values()) - min(scores.values()) > 1e-3
