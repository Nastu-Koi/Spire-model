"""Observation and encoder properties: field binding, map compression, relations, batching."""

import copy
import json

import pytest
import torch

from main.network.config import ModelConfig
from main.network.model import PolicyNetwork, _field_input, numeric_features
from main.encoding.batch import Fields
from main.encoding.fields import entity_fields, fields_of, row_digest
from main.encoding.programs import effect_tree
from main.encoding.representation import observation
from main.encoding.vocabulary import Vocabulary


def action(slot, verb="PLAY_CARD", source=(), target=()):
    return {"verb": verb, "decoder_slot_ref": slot, "candidate_ref": slot,
            "source_refs": list(source), "target_refs": list(target)}


def frame(entities, candidates, relations=(), phase="combat"):
    return {"public": {"phase": phase, "entities": entities, "relations": list(relations), "memory": []},
            "legal": {"candidates": candidates}}


def node(col, floor, content="Monster", **flags):
    return dict({"ref": f"map:{col}:{floor}", "entity_type": "map_node", "content_id": content,
                 "floor": floor, "col": col, "current": False, "visited": False}, **flags)


def edge(source, target):
    return {"source": source, "target": target, "role": "map_edge"}


def map_frame(change=None):
    """Floor 0 start (current), two branches which rejoin at the boss, and a dead branch.

        0:0 -> 0:1 -> 0:2 -> boss        1:1 -> 1:2 -> boss        2:1 (not reachable from 0:0)
        0:0 -> 1:1
    """
    nodes = [node(0, 0, "Ancient", current=True, visited=True), node(0, 1), node(1, 1, "Elite"), node(2, 1, "Shop"),
             node(0, 2, "RestSite"), node(1, 2, "Treasure"), node(0, 3, "Boss")]
    for item in nodes:
        if change and item["ref"] == change[0]:
            item["content_id"] = change[1]
    edges = [edge("map:0:0", "map:0:1"), edge("map:0:0", "map:1:1"), edge("map:0:1", "map:0:2"),
             edge("map:1:1", "map:1:2"), edge("map:2:1", "map:1:2"), edge("map:0:2", "map:0:3"),
             edge("map:1:2", "map:0:3")]
    player = {"ref": "player", "entity_type": "player", "hp": 60, "max_hp": 80}
    moves = [action("move:" + ref, "MOVE_TO_NODE", source=[ref]) for ref in ("map:0:1", "map:1:1")]
    return frame([player] + nodes, moves, edges, phase="map")


def build(frames):
    torch.manual_seed(0)
    config = ModelConfig.tiny()
    return PolicyNetwork(config).eval(), Vocabulary.from_frames(frames, config)


def row_vocabulary(rows):
    return Vocabulary({f.symbol for row in rows for f in row}, 4096,
                      fields={f.name for row in rows for f in row})


def logits(model, vocabulary, frames):
    observations = [observation(f, **vocabulary.reading) for f in frames]
    with torch.no_grad():
        encoded = model.encode(observations, vocabulary)
        masks = [torch.ones(len(o.slot_refs), dtype=torch.bool) for o in observations]
        return [out.logits for out in model.decode_batch(encoded, masks)]


def rule_program(obs, ref):
    owner=obs.refs[ref]
    children=[i for i,j,role in obs.edges if j==owner and role=="owner" and
              any(f.name=="rule_kind" for f in obs.tokens[i])]
    return obs.effects[children[0]] if children else obs.effects[owner]


def test_numbers_are_bound_to_their_fields():
    torch.manual_seed(0)
    encoder = PolicyNetwork(ModelConfig.tiny()).eval().encoder
    rows = [fields_of(x) for x in ({"entity_type": "enemy", "hp": 12, "block": 40},
                                   {"entity_type": "enemy", "hp": 40, "block": 12},
                                   {"entity_type": "enemy", "hp": 12, "block": 40})]
    with torch.no_grad():
        a, swapped, same = encoder.fields(Fields.pack(rows, row_vocabulary(rows)))
    assert torch.allclose(a, same, atol=1e-6)
    assert (a - swapped).abs().max() > 1e-3


def test_rows_and_programs_of_the_same_content_have_the_same_digest():
    """What the network reads decides a digest: an entity's reference does not, a
    number does; a program's digest is its nodes' and edges'."""
    enemy = {"ref": "enemy:0", "entity_type": "enemy", "content_id": "MONSTER.CULTIST", "hp": 40}
    row = entity_fields(enemy)
    assert row_digest(row) == row.digest == row_digest(entity_fields(dict(enemy, ref="enemy:1")))
    assert row_digest(row) == row_digest(list(row))
    assert row_digest(row) != row_digest(entity_fields(dict(enemy, hp=39)))
    damage = {"op": "DAMAGE", "amount": 6, "target": {"kind": "entity", "ref": "enemy:0"}}
    assert effect_tree(damage).digest == effect_tree(dict(damage, target={"kind": "entity", "ref": "enemy:1"})).digest
    assert effect_tree(damage).digest != effect_tree(dict(damage, amount=7)).digest


def test_content_keys_distinguish_negative_python_hash_collisions():
    from main.play.wire import Sent

    entity = {"entity_type": "power", "content_id": "POWER.STRENGTH_POWER"}
    minus_one, minus_two = [row_digest(entity_fields(dict(entity, stacks=count))) for count in (-1, -2)]
    assert hash(minus_one) == hash(minus_two)
    assert minus_one != minus_two
    sent = Sent(0)
    first, _ = sent.tokens.place([minus_one])
    changed, new = sent.tokens.place([minus_two])
    assert first[0] != changed[0] and new[0]
    assert not sent.tokens.place([minus_two])[1][0]
    effects = [effect_tree({"op": "DAMAGE", "amount": count}).digest for count in (-1, -2)]
    slots, new = sent.programs.place(effects)
    assert slots[0] != slots[1] and new.all()


def test_adjacent_large_numbers_stay_distinct():
    torch.manual_seed(0)
    encoder = PolicyNetwork(ModelConfig.tiny()).eval().encoder
    rows = [fields_of({"entity_type": "player", "gold": gold}) for gold in (998, 999)]
    with torch.no_grad():
        a, b = encoder.fields(Fields.pack(rows, row_vocabulary(rows)))
    assert (a - b).abs().max() > 1e-3


def test_field_tensors_pad_each_row_with_its_own_fields_in_order():
    from main.encoding.fields import NUMBER_WIDTH, attributes, field_tensors

    rows = [fields_of(x) for x in ({"entity_type": "enemy", "hp": 12, "block": 40, "hit_ratio": 1 / 3},
                                   {},
                                   {"entity_type": "player", "gold": 2 ** 25 + 1, "max_hp": 80})]
    vocabulary = row_vocabulary(rows)

    def nested(rows, width):
        # Row by row, as nested lists: what the packed tensors must equal.
        pad = [width - len(row) for row in rows]
        return (
            torch.tensor([[vocabulary.encode(f.symbol) for f in row] + [0] * p for row, p in zip(rows, pad)],
                         dtype=torch.long).reshape(len(rows), width),
            torch.tensor([[vocabulary.fields.encode(f.name) for f in row] + [0] * p for row, p in zip(rows, pad)],
                         dtype=torch.long).reshape(len(rows), width),
            torch.tensor([[attributes(f) for f in row] + [(0,) * NUMBER_WIDTH] * p for row, p in zip(rows, pad)],
                         dtype=torch.float32).reshape(len(rows), width, NUMBER_WIDTH),
            torch.tensor([[True] * len(row) + [False] * p for row, p in zip(rows, pad)],
                         dtype=torch.bool).reshape(len(rows), width),
        )

    for subset, width in ((rows, None), (rows, 9), (rows[1:2], None), ([], None), ([], 4)):
        expected = nested(subset, max(map(len, subset), default=1) if width is None else width)
        packed = field_tensors(subset, vocabulary, width)
        for got, want in zip(packed, expected):
            assert got.dtype == want.dtype and got.shape == want.shape and torch.equal(got, want)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_field_input_matches_eager_bits():
    generator = torch.Generator(device="cuda").manual_seed(48)
    identity = torch.randn(3, 17, 37, device="cuda", generator=generator)
    meta = torch.randn(3, 17, 8, device="cuda", generator=generator)
    meta[0, :10, 0] = torch.tensor(
        [-0., 0., 1e-38, -1e-38, 1., 3., 999., -23.75, 1e20, -1e20], device="cuda"
    )
    meta[..., 5] = 2
    meta[:, ::2, 5] = 0
    with torch.no_grad():
        for numbers in (meta, meta[..., :4].contiguous(), meta.transpose(0, 1).contiguous().transpose(0, 1)):
            expected = torch.cat((identity, numeric_features(numbers)), dim=-1)
            actual = _field_input(identity, numbers)
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_field_input_uses_eager_when_the_optional_compiler_is_missing(monkeypatch):
    from main.network import model
    kernels = pytest.importorskip("main.network.field_inputs")
    if torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("needs a device eligible for the field kernel")
    attempts = []

    def unavailable(*args):
        attempts.append(1)
        raise RuntimeError("Failed to find C compiler.")

    monkeypatch.setattr(model, "_unavailable_field_devices", set())
    monkeypatch.setattr(kernels, "pack_field_input", unavailable)
    with torch.no_grad():
        identity = torch.randn(3, 4, device="cuda")
        numbers = torch.randn(3, 8, device="cuda")
        expected = torch.cat((identity, numeric_features(numbers)), dim=-1)
        for _ in range(2):
            assert torch.equal(_field_input(identity, numbers), expected)
    assert len(attempts) == 1


def test_field_pooling_normalizes_each_nonempty_branch_and_preserves_gradients():
    torch.manual_seed(59)
    encoder = PolicyNetwork(ModelConfig.tiny()).encoder
    ids = torch.arange(20).reshape(4, 5)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]]).bool()
    numbers = torch.randn(4, 5, 8)
    numbers[..., 4] = torch.tensor([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0]*5, [0]*5])
    numbers[..., 6] = 0
    numbers[:3, 0, 6] = 1
    packed = Fields(ids, ids, numbers, mask)
    actual = encoder.fields(packed)

    identity = encoder.symbol(ids) + encoder.field(ids)
    x = identity + encoder.numeric(torch.cat((identity, numeric_features(numbers)), dim=-1))
    type_state = (identity * numbers[..., 6:7]).sum(1)
    rows = []
    for i, fields in enumerate(x):
        branches = []
        for j, stable in enumerate((True, False)):
            values = fields[mask[i] & (numbers[i, :, 4].bool() == stable)]
            query = encoder.field_queries[j] + encoder.field_query(type_state[i])
            logits = (values * query).sum(-1) / values.shape[-1] ** 0.5
            pooled = (values * logits.softmax(0).unsqueeze(1)).sum(0)
            count = fields.new_tensor([len(values)]).log1p()
            branches.append(encoder.field_norm(pooled + encoder.field_count(count)))
        rows.append(encoder.local_norm(encoder.fusion(torch.cat(branches))))
    expected = torch.stack(rows)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    scale = torch.randn_like(expected)
    weights = (encoder.field_queries, encoder.field_query.weight, encoder.field_count.weight)
    gradients = torch.autograd.grad((actual * scale).sum(), weights)
    reference = torch.autograd.grad((expected * scale).sum(), weights)
    for grad, ref in zip(gradients, reference, strict=True):
        torch.testing.assert_close(grad, ref, atol=1e-5, rtol=1e-4)


def test_map_keeps_the_current_node_and_its_frontier():
    obs = observation(map_frame())
    assert {ref for ref in obs.refs if ref.startswith("map:")} == {"map:0:0", "map:0:1", "map:1:1"}
    assert len(obs.tokens) == 1 + 1 + 3 + 15 + 2 + 2  # global, player, map, unknown history, moves
    sizes = {ref: len(rule_program(obs, ref).nodes) for ref, index in obs.refs.items() if ref.startswith("map:")}
    # Each frontier node carries itself, its branch and the boss; the current node carries no map.
    assert sizes == {"map:0:0": 1, "map:0:1": 3, "map:1:1": 3}
    roles = {(i, j): role for i, j, role in obs.edges}
    current, frontier = obs.refs["map:0:0"], obs.refs["map:0:1"]
    assert roles[current, frontier] == "map_edge" and roles[frontier, current] == "reverse_map_edge"


def test_frontier_program_describes_the_reachable_map():
    obs = observation(map_frame())
    program = rule_program(obs, "map:1:1")
    contents = [next(f.symbol for f in row if f.name == "content_id") for row in program.nodes]
    assert contents[0] == "content_id=Elite" and sorted(contents[1:]) == ["content_id=Boss", "content_id=Treasure"]
    depths = sorted(next(f.number[0] for f in row if f.name == "depth") for row in program.nodes)
    assert depths == [0, 1, 2]
    relation = {(i, j): role for i, j, role in program.edges}
    boss = contents.index("content_id=Boss")
    treasure = contents.index("content_id=Treasure")
    assert relation[0, treasure] == "map_forward_direct" and relation[0, boss] == "map_forward_indirect"
    assert relation[boss, 0] == "map_reverse_indirect" and relation[0, 0] == "map_self"


def test_only_the_reachable_map_reaches_the_model():
    base, dead, ahead = map_frame(), map_frame(("map:2:1", "Elite")), map_frame(("map:1:2", "Elite"))
    assert observation(base).digest == observation(dead).digest
    assert observation(base).digest != observation(ahead).digest
    model, vocabulary = build([base, dead, ahead])
    a, b, c = logits(model, vocabulary, [base, dead, ahead])
    assert torch.equal(a, b)
    # The changed room lies behind map:1:1 only, and that move's score follows it.
    assert (a - c).abs().max() > 1e-4


def test_the_boss_of_the_act_reaches_the_model():
    def named(boss):
        result = map_frame()
        next(e for e in result["public"]["entities"] if e.get("content_id") == "Boss")["encounter"] = boss
        return result
    unnamed, fysh, giant = map_frame(), named("ENCOUNTER.SOUL_FYSH_BOSS"), named("ENCOUNTER.WATERFALL_GIANT_BOSS")
    assert len({observation(f).digest for f in (unnamed, fysh, giant)}) == 3
    # Every branch ends at the boss, so every frontier node carries who it is.
    obs = observation(fysh)
    for ref in ("map:0:1", "map:1:1"):
        symbols = {f.symbol for row in rule_program(obs, ref).nodes for f in row}
        assert "encounter=ENCOUNTER.SOUL_FYSH_BOSS" in symbols
    # The static catalog registers every encounter, also the ones no frame has shown yet.
    catalog = frame([{"entity_type": "encounter", "content_id": "ENCOUNTER." + name}
                     for name in ("SOUL_FYSH_BOSS", "WATERFALL_GIANT_BOSS")], [action("a")])
    model, vocabulary = build([catalog, unnamed])
    known = {vocabulary.encode("encounter=ENCOUNTER." + name) for name in ("SOUL_FYSH_BOSS", "WATERFALL_GIANT_BOSS")}
    assert len(known) == 2 and 1 not in known  # 1 is <unknown>
    a, b = logits(model, vocabulary, [fysh, giant])
    assert (a - b).abs().max() > 1e-4 and not vocabulary.unregistered()


def test_a_map_node_an_action_refers_to_stays_an_entity():
    jump = map_frame()
    jump["legal"]["candidates"].append(action("move:map:2:1", "MOVE_TO_NODE", source=["map:2:1"]))
    obs = observation(jump)
    assert "map:2:1" in obs.refs and len(rule_program(obs, "map:2:1").nodes) == 3


def test_the_card_being_played_is_an_entity_of_its_zone():
    # A card that opens a selection while it resolves stays in the play pile (public-state-v7).
    player = {"ref": "player", "entity_type": "player", "hp": 60, "max_hp": 80}
    played = {"ref": "card:0", "entity_type": "card", "content_id": "CARD.HEADBUTT", "zone": "play",
              "position": 0, "owner_ref": "player"}
    offered = [{"ref": f"card:{i}", "entity_type": "card", "content_id": content, "zone": "discard_pile",
                "owner_ref": "player"} for i, content in ((1, "CARD.STRIKE_IRONCLAD"), (2, "CARD.BASH"))]
    selection = frame([player, played, *offered],
                      [action(f"card:{i}", "SELECT_ONE", source=[f"card:{i}"]) for i in (1, 2)],
                      phase="card_select")
    selection["public"]["selection_context"] = {
        "mode": "buffered", "operation": "unknown", "source": "discard_pile", "destination": "unknown",
        "selected_refs": [], "selected_count": 0, "min_total": 1, "max_total": 1, "remaining_required": 1,
        "can_finish": False, "can_skip": False, "can_cancel": False, "repetition_allowed": False,
        "order_matters": True,
        "known_masks": {"operation": False, "source": True, "destination": False, "order_matters": False}}
    model, vocabulary = build([selection])
    logits(model, vocabulary, [selection])
    assert not vocabulary.unregistered()
    # A schema symbol: a checkpoint's table saved without it gains it when expanded.
    assert "zone=play" in Vocabulary.from_frames([], ModelConfig.tiny()).lookup
    assert any(f.symbol == "zone=play" for row in observation(selection).tokens for f in row)


def test_entity_order_is_not_an_input():
    base = map_frame()
    shuffled = copy.deepcopy(base)
    shuffled["public"]["entities"].reverse()
    shuffled["public"]["relations"].reverse()
    model, vocabulary = build([base])
    a, b = logits(model, vocabulary, [base, shuffled])
    assert torch.allclose(a, b, atol=1e-5)


def test_combat_and_reward_read_their_own_card_inventory():
    from main.encoding.frames import clean_frame
    from main.play.fights import state

    player = dict(ref="player", entity_type="player")
    permanent = dict(ref="original", entity_type="card", content_id="CARD.BASH", zone="deck")
    deck = [permanent, dict(entity_type="pile_summary", zone="deck", count=1)]
    zones = ["hand", "draw_pile", "discard_pile", "exhaust_pile", "play"]
    cards = [dict(ref=z, zone=z, entity_type="card", content_id="CARD.BASH", cost=i)
             for i, z in enumerate(zones)]
    cards.append(dict(ref="generated", zone="hand", entity_type="card", content_id="CARD.SHIV"))
    battle = frame([player, *deck, *cards], [action("hit", source=["hand"])])
    old = observation(battle, combat_piles_only=False)
    current = observation(battle)
    expected = frame([player, deck[1], *cards], battle["legal"]["candidates"])
    assert current.digest == observation(expected).digest == observation(clean_frame(battle), cleaned=True).digest
    assert current.capacity_tokens < old.capacity_tokens
    summary, = [row for row in current.tokens if any(f.symbol == "zone=deck" for f in row)]
    assert {f.name: f.number[0] for f in summary if f.name in {"count", "pile_count"}} == {"count": 1, "pile_count": 1}
    assert current.slot_refs == old.slot_refs and set(zones + ["generated"]) <= current.refs.keys()
    assert (current.action_indices[0], current.refs["hand"], "source") in current.edges
    assert state(battle)["deck"]["cards"] == 1

    reward = frame([player, *deck], [action("skip", "SKIP")], phase="card_reward")
    assert observation(reward).digest == observation(reward, combat_piles_only=False).digest
    assert "original" in observation(reward).refs


def test_selection_keeps_only_individually_referenced_deck_cards_in_combat():
    refs = ["chosen", "offered", "bound", "unrelated"]
    cards = [dict(ref=r, entity_type="card", zone="deck", content_id="CARD.BASH") for r in refs]
    pick = action("choose", "SELECT_ONE", source=["offered"])
    finish = action("stop", "FINISH_SELECTION")
    raw = frame(cards, [finish], phase="card_select")
    raw["public"].update(selection_context={"selected_refs": ["chosen"]}, decoder_bank=[pick, finish])
    pick["program"] = {"kind": "entity", "ref": "bound"}
    assert set(refs) <= observation(raw).refs.keys()  # Out-of-combat deck choice
    raw["public"]["entities"].append(dict(entity_type="pile_summary", zone="hand", count=0))
    obs = observation(raw)
    assert set(refs) & obs.refs.keys() == {"chosen", "offered", "bound"}
    assert obs.slot_refs == ["choose", "stop"]
    assert any(f.name == "selected" for f in obs.tokens[obs.refs["chosen"]])
    assert (obs.action_indices[0], obs.refs["offered"], "source") in obs.edges
    assert any(ref == "bound" for effect in obs.effects for _, ref, _ in effect.bindings)


def test_older_checkpoint_keeps_full_deck_until_migrated(tmp_path):
    from main.network.checkpoint import load_model, save_checkpoint

    config = ModelConfig.tiny()
    vocab = Vocabulary.from_frames([], config)
    state = vocab.state()
    del state["combat_piles_only"]
    old = Vocabulary.from_state(state, config)
    assert old.digest != vocab.digest and old.expanded().digest == vocab.digest
    path = tmp_path / "legacy"
    save_checkpoint(path, PolicyNetwork(config), old)
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["vocabulary"]["combat_piles_only"]
    manifest_path.write_text(json.dumps(manifest))
    _, loaded, _ = load_model(path)
    assert loaded.digest == old.digest and not loaded.reading["combat_piles_only"]


def duel(owner):
    enemies = [{"ref": ref, "entity_type": "enemy", "content_id": "MONSTER.CULTIST", "hp": 40, "block": 0}
               for ref in ("enemy:0", "enemy:1")]
    power = {"ref": "power:0", "entity_type": "power", "content_id": "POWER.VULNERABLE", "stacks": 2,
             "owner_ref": owner}
    card = {"ref": "card:0", "entity_type": "card", "content_id": "CARD.STRIKE", "zone": "hand", "cost": 1}
    attacks = [action(f"play:{ref}", source=["card:0"], target=[ref]) for ref in ("enemy:0", "enemy:1")]
    return frame(enemies + [power, card], attacks)


def test_identical_entities_differ_through_their_relations():
    """Two enemies with equal fields: only the power's owner tells the attacks apart."""
    first, second = duel("enemy:0"), duel("enemy:1")
    model, vocabulary = build([first, second])
    with torch.no_grad():
        attacks = model.encode([observation(first)], vocabulary)[0].actions
    # The residual branches start small, so the difference does too: far above rounding.
    assert (attacks[0] - attacks[1]).abs().max() > 1e-5
    a, b = logits(model, vocabulary, [first, second])
    # Moving the power to the other enemy mirrors the two scores, which differ.
    assert torch.allclose(a, b.flip(0), atol=1e-6, rtol=0)
    assert not torch.allclose(a, b, atol=1e-6, rtol=0)


def test_batched_encoding_matches_single_encoding():
    frames = [map_frame(), duel("enemy:0"), map_frame(("map:1:2", "Elite"))]
    model, vocabulary = build(frames)
    together = logits(model, vocabulary, frames)
    for f, expected in zip(frames, together):
        assert torch.allclose(logits(model, vocabulary, [f])[0], expected, atol=1e-5)


def test_free_travel_reaches_every_node_of_the_next_floor():
    walk, fly = map_frame(), map_frame()
    fly["public"]["entities"][0]["free_travel"] = True
    assert "map:2:1" not in observation(walk).refs
    obs = observation(fly)
    assert {ref for ref in obs.refs if ref.startswith("map:")} == {"map:0:0", "map:0:1", "map:1:1", "map:2:1"}
    # From map:0:1 both rooms of the next floor are one move away, one of them only by flight.
    program = rule_program(obs, "map:0:1")
    contents = [next(f.symbol for f in row if f.name == "content_id") for row in program.nodes]
    assert sorted(contents[1:]) == ["content_id=Boss", "content_id=RestSite", "content_id=Treasure"]
    relation = {(i, j): role for i, j, role in program.edges}
    rest, treasure = contents.index("content_id=RestSite"), contents.index("content_id=Treasure")
    assert relation[0, rest] == "map_forward_direct"
    assert relation[0, treasure] == "map_free_direct" and relation[treasure, 0] == "map_free_reverse"


def test_a_cleaned_frame_copies_what_it_keeps_of_the_engines_frame():
    from main.encoding.frames import clean_frame, clean_public
    from main.env.protocol import execution_command
    from main.play.testing import SyntheticEngine

    engine = SyntheticEngine()
    frame = engine.reset()
    seen = 0
    while frame["boundary"] != "terminal":
        kept = copy.deepcopy(frame)
        cleaned = clean_frame(frame)
        # As a copy of the whole frame with the model's fields cleaned would be, key order included.
        whole = copy.deepcopy(frame)
        whole["public"] = clean_public(frame["public"])
        whole["legal"] = {"candidates": [clean_public({"decoder_bank": [c]})["decoder_bank"][0]
                                         for c in frame["legal"]["candidates"]]}
        assert json.dumps(cleaned) == json.dumps(whole)
        assert frame == kept
        assert all(cleaned[key] is not value for key, value in frame.items() if isinstance(value, (dict, list)))
        seen += 1
        frame = engine.send(execution_command(frame, frame["legal"]["candidates"][0]["candidate_ref"]))
    assert seen > 1


def observed(obs):
    """What an observation hands the batch, comparable."""
    return ([[(f.name, f.symbol, f.number) for f in row] for row in obs.tokens], [e.digest for e in obs.effects],
            obs.refs, obs.action_indices, obs.slot_refs, obs.edges, obs.context)


def test_a_cleaned_frame_is_observed_without_cleaning_it_again_as_it_was_with():
    from main.encoding.frames import clean_frame
    from main.env.protocol import execution_command
    from main.play.testing import SyntheticEngine
    from main.tests.test_rules import event_frame, naming_frame

    frames = [event_frame(), naming_frame("ENCHANTMENT.SHARP"), map_frame(), duel("enemy:0")]
    engine = SyntheticEngine()
    frame = engine.reset()
    while frame["boundary"] != "terminal":
        frames.append(frame)
        frame = engine.send(execution_command(frame, frame["legal"]["candidates"][-1]["candidate_ref"]))
    for frame in map(clean_frame, frames):
        kept = copy.deepcopy(frame)
        # Cleaning a cleaned frame changes nothing, so it need not be cleaned again.
        assert json.dumps(clean_frame(frame)) == json.dumps(frame)
        expected = observation(frame, cleaned=True)
        assert observed(expected) == observed(observation(frame))
        # Nothing the observation binds or marks is written back to the frame.
        assert frame == kept
        for single_stack in (False, True):
            fresh = copy.deepcopy(frame)
            expected = observation(frame, cleaned=True, mutate=False, single_stack=single_stack)
            actual = observation(fresh, cleaned=True, mutate=True, single_stack=single_stack)
            assert actual == expected
            assert actual.digest == expected.digest
            assert frame == kept


@pytest.mark.parametrize("flag", [True, False])
def test_entity_fields_distinguishes_booleans_from_integers(flag):
    for value in (int(flag), flag, int(flag)):
        assert entity_fields({"hp": value}) == fields_of({"hp": value})


def test_map_cache_reuses_frontier_without_sharing_frame_state(monkeypatch):
    from main.encoding import maps

    public = map_frame()["public"]
    entities = public["entities"]
    entities[0]["free_travel"] = True
    entities.extend([dict(entity_type="relic", owner_ref="player", content_id="RELIC.WINGED_BOOTS", counter=2),
                     dict(entity_type="relic", owner_ref="player", content_id="RELIC.FUR_COAT")])
    elite = next(e for e in entities if e.get("content_id") == "Elite")
    elite["quest_marker"] = True

    def compress():
        return maps.compress_map(entities, [effect_tree(None)] * len(entities), public["relations"], [], summary=True)

    maps.forget()
    expected = compress()
    with monkeypatch.context() as m:
        m.setattr(maps, "_map_key", lambda *a, **kw: pytest.fail("rebuilt cached frontier"))
        assert compress() == expected
    assert "marker_source" not in elite
    assert next(e for e in expected[0] if e.get("ref") == elite["ref"])["marker_source"] == "RELIC.FUR_COAT"
    entities.pop()
    entities[-1]["counter"] = 1
    changed = compress()
    assert changed[3] != expected[3]
    maps.forget()
    assert compress() == changed
