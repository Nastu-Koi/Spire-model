from copy import deepcopy

from scripts.frozen_teacher_view import teacher_frame


def test_teacher_projects_both_action_banks_and_preserves_student_input():
    attack = dict(candidate_ref="c1", decoder_slot_ref="a1", verb="PLAY_CARD",
                  source_refs=["hand"], target_refs=["enemy"], hits=2,
                  public_previews=[dict(damage=6, target_refs=["enemy"])])
    frame = dict(public=dict(phase="combat", entities=[
        dict(entity_type="enemy", ref="enemy", position=1, hp=12),
        dict(entity_type="power", owner_ref="enemy", counter=3, stacks=3),
        dict(entity_type="relic", ref="relic", counter=2),
        dict(entity_type="card", ref="hand", zone="hand", position=0),
        dict(entity_type="card", ref="played", zone="play"),
    ], relations=[dict(source="played", target="enemy", role="target")], decoder_bank=[attack]),
                 legal=dict(candidates=[attack]))
    original = deepcopy(frame)
    view = teacher_frame(frame)
    assert frame == original
    bank = view["public"]["decoder_bank"]
    assert bank == view["legal"]["candidates"] == [
        {k: v for k, v in attack.items() if k not in ("public_previews", "hits")}
    ]
    enemy, power, relic, hand, _ = view["public"]["entities"]
    assert "position" not in enemy and enemy["hp"] == 12
    assert "counter" not in power and power["stacks"] == 3
    assert relic["counter"] == 2 and hand["position"] == 0
    assert not view["public"]["relations"]


def test_teacher_preserves_historical_reward_and_exact_draw_relations():
    entities = [
        dict(entity_type="reward", ref="reward:0"), dict(entity_type="reward", ref="reward:active"),
        dict(entity_type="card", ref="a"), dict(entity_type="card", ref="b"),
        dict(entity_type="card", ref="c"), dict(entity_type="reward_alternative", ref="alt"),
    ]
    memory = [dict(entity_type="known_draw_position", owner_ref=ref, known=True, **fields)
              for ref, fields in (("a", {"position": 0}), ("b", {"min_position": 1, "max_position": 2}),
                                  ("c", {"position": 3}))]
    keep = dict(source="reward:0", target="a", role="offers")
    edges = [keep, dict(source="reward:active", target="a", role="offers"),
             dict(source="reward:0", target="alt", role="offers"),
             dict(source="a", target="b", role="known_draw_before"),
             dict(source="b", target="c", role="known_draw_before")]
    public = dict(phase="card_select", entities=entities, memory=memory, relations=edges,
                  selection_context=dict(operation="transform", destination="deck",
                                         known_masks={"destination": True}))
    view = teacher_frame(dict(public=public, legal={"candidates": []}))["public"]
    assert [row["ref"] for row in view["entities"]] == ["reward:0", "a", "b", "c", "alt"]
    assert [row["owner_ref"] for row in view["memory"]] == ["a", "c"]
    assert view["relations"] == [keep, dict(source="a", target="c", role="known_draw_before")]
    assert view["selection_context"]["destination"] == "unknown"
    assert not view["selection_context"]["known_masks"]["destination"]
