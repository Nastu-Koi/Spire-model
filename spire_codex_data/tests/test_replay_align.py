"""Failure boundaries for recorded actions, restoration and whole-fight alignment."""

import pytest

from spire_codex_data.replay_align import confirm_node_hp, fights
from spire_codex_data.replay_combat import Battle, generated_in_hand
from spire_codex_data.replay_entry import Mismatch, native_card, player_items, rng_at


def test_rng_matches_xoshiro_transition_and_inverts_all_words():
    first = dict(counter=0, s0=1, s1=2, s2=3, s3=4)
    second = dict(counter=1, s0=7, s1=0, s2=262146, s3=211106232532992)
    assert rng_at(first, 1) == second
    assert rng_at(rng_at(second, 173), 0) == first
    with pytest.raises(Mismatch, match='negative_rng_counter'):
        rng_at(first, -1)


def test_room_retries_and_interrupted_fights_are_never_combined():
    start = dict(t='combat_start', act=1, floor=9, combat_id='1.9:X_ELITE', attempt_id=0, encounter='X_ELITE')
    again = dict(start, attempt_id=1)
    won = dict(again, t='combat_end', result='victory')
    assert [issue for _, _, issue in fights([start, dict(t='resume'), again, won])] == [
        'repeated_room_attempt'
    ] * 2
    assert list(fights([start, dict(t='end'), won]))[0][2] == 'incomplete_attempt'
    assert list(fights([start, won]))[0][2] == 'incomplete_attempt'
    assert list(fights([again, won])) == [(0, 1, None)]


def test_potion_slots_resolve_only_from_evidence():
    snap = dict(t='header', relics=[], potions=[dict(slot=0, id='A'), dict(slot=1, id='A')])
    drink = dict(t='potion_used', id='A')
    with pytest.raises(Mismatch, match='ambiguous_potion_slot'):
        player_items([snap, drink])
    assert player_items([snap, drink, drink]) == ([], (None, None))
    fixed = dict(t='resume', relics=[], potions=[dict(slot=0), dict(slot=1, id='A')])
    assert player_items([snap, drink, fixed]) == ([], (None, 'A'))


def test_generated_card_needs_independent_hand_evidence():
    rows = [
        dict(t='generate', s=2, c=11),
        dict(t='generate', s=3, c=12),
        dict(t='generate', s=4, c=13),
        dict(t='draw', s=5, c=12),
        dict(t='pick', s=6, cards=[dict(c=13)]),
        dict(t='flush', s=7, flushed_c=[11, 12, 13], retained_c=[]),
    ]
    assert generated_in_hand(rows) == {2}


def test_entry_card_keeps_persistent_enum_and_enchantment():
    card = dict(
        id='MAD_SCIENCE',
        up=1,
        added_floor=3,
        enchantment='STEADY',
        amount=2,
        state=dict(tinker_time_rider='Energized', tinker_time_type='Skill'),
    )
    result = native_card(card)
    assert result['enchantment'] == dict(id='ENCHANTMENT.STEADY', amount=2)
    assert {p['name']: p['value'] for p in result['props']['ints']} == {
        'TinkerTimeRider': 4,
        'TinkerTimeType': 2,
    }
    with pytest.raises(Mismatch, match='unknown_mad_science_enum'):
        native_card(dict(card, state=dict(tinker_time_type='invalid')))


def test_ambiguous_legal_action_never_reaches_native_execution():
    battle = Battle.__new__(Battle)
    with pytest.raises(Mismatch, match='missing_or_ambiguous_legal_SELECT_ONE'):
        battle.execute(dict(s=1), [{'candidate_ref': 'c0'}, {'candidate_ref': 'c1'}], 'SELECT_ONE')


def test_hp_is_checked_against_summary_after_recorded_reward():
    won = dict(t='combat_end', floor=9)
    heal = dict(t='hp', floor=9, dst='player', d=7, hp=54)
    node = dict(player_stats=[dict(current_hp=54)])
    confirm_node_hp(47, [won, heal], 0, node)
    with pytest.raises(Mismatch, match='postcombat_hp_delta_mismatch'):
        confirm_node_hp(48, [won, heal], 0, node)
    with pytest.raises(Mismatch, match='summary_exit_hp_mismatch'):
        confirm_node_hp(47, [won, dict(t='room_exit'), heal], 0, node)
