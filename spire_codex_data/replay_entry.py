"""Rebuild a v0.114.0 Fool map-room entry from a Codex journal and its run history."""

from collections import Counter
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import re

from main.env.protocol import execution_command, validate_frame


class Mismatch(ValueError):
    """A recorded fact is missing, ambiguous, or disagrees with the native game."""


def require(test, reason):
    if not test:
        raise Mismatch(reason)


# These v0.114.0 relics serialize properties across rooms. A displayed counter need
# not equal its saved property. Never silently install their constructor defaults.
PERSISTENT = set("""
ARCHAIC_TOOTH BATH_ROBES BONE_TEA BOOK_OF_FIVE_RINGS BYRDINE BYRDPIP DUSTY_TOME
EMBER_TEA FAKE_HAPPY_FLOWER FAKE_VENERABLE_TEA_SET FISHING_ROD FUR_COAT GALACTIC_DUST
GIRYA GOLDEN_COMPASS HAPPY_FLOWER IRON_CLUB JOSS_PAPER LASTING_CANDY LAVA_LAMP
LAVA_ROCK LIZARD_TAIL MAW_BANK NUNCHAKU PAELS_LEGION PAELS_TOOTH PAELS_WING PENDULUM
PEN_NIB POLLINOUS_CORE PUMPKIN_CANDLE SEA_GLASS SILKEN_TRESS SILVER_CRUCIBLE
SWORD_OF_STONE TEA_OF_DISCOURTESY TOUCH_OF_OROBAS TOY_BOX TUNING_FORK VENERABLE_TEA_SET
WINGED_BOOTS WONGOS_MYSTERY_TICKET WUPPY
""".split())
MASK = (1 << 64) - 1


def rng_at(stream, counter):
    """Advance or reverse the four xoshiro256** state words of this same-seed stream."""
    require(counter >= 0, 'negative_rng_counter')
    a, b, c, d = (stream[f's{i}'] for i in range(4))
    for _ in range(stream['counter'], counter):
        shift = (b << 17) & MASK
        c ^= a
        d ^= b
        b ^= c
        a ^= d
        c ^= shift
        d = (d << 45 & MASK) | (d >> 19)
    for _ in range(counter, stream['counter']):
        d = (d >> 45) | (d << 19 & MASK)
        a ^= d
        mixed = b ^ c
        old_b = mixed ^ ((mixed << 17) & MASK) ^ ((mixed << 34) & MASK) ^ ((mixed << 51) & MASK)
        c = b ^ old_b ^ a
        b = old_b
        d ^= b
    return dict(counter=counter, s0=a, s1=b, s2=c, s3=d)


def streams(save):
    for prefix, owner in [('', save), ('player_', save['players'][0])]:
        for key, stream in owner['rng']['rngs'].items():
            yield prefix + key, owner['rng']['rngs'], key, stream


def native_template(engine, header):
    """Only the seed-specific serialization scaffold is needed from the opening."""
    frame = validate_frame(engine.reset('Fool', header['seed'], header['ascension']))
    for _ in range(8):
        if frame['public']['phase'] == 'map':
            return engine.checkpoint()
        options = frame['legal']['candidates']
        frame = validate_frame(engine.send(execution_command(frame, options[0]['candidate_ref'])))
    raise Mismatch('native_seed_template_unavailable')


def coord(value):
    col, row = map(int, value.split(','))
    return dict(col=col, row=row)


def native_map(record):
    points = {
        p['coord']: dict(
            coord=coord(p['coord']),
            can_modify=True,
            type='rest_site' if p['kind'] == 'restsite' else p['kind'],
            children=[coord(q) for q in p['children']],
        )
        for p in record['nodes']
    }
    start = points.pop(record['ancient_coord'])
    boss = points.pop(record['boss_coord'])
    second = points.pop(record['boss2_coord']) if 'boss2_coord' in record else None
    result = dict(
        width=7,
        height=boss['coord']['row'],
        points=list(points.values()),
        start=start,
        boss=boss,
        start_coords=start['children'],
    )
    if second:
        result['second_boss'] = second
    return result


def native_card(card):
    result = dict(
        id='CARD.' + card['id'], floor_added_to_deck=card['added_floor'], current_upgrade_level=card['up']
    )
    if card.get('enchantment'):
        result['enchantment'] = dict(id='ENCHANTMENT.' + card['enchantment'], amount=card['amount'])
    if card.get('state'):
        values = dict(card['state'])
        if card['id'] == 'MAD_SCIENCE':
            enums = {
                'tinker_time_type': ['None', 'Attack', 'Skill', 'Power', 'Status', 'Curse', 'Quest'],
                'tinker_time_rider': [
                    'None',
                    'Sapping',
                    'Violence',
                    'Choking',
                    'Energized',
                    'Wisdom',
                    'Chaos',
                    'Expertise',
                    'Curious',
                    'Improvement',
                ],
            }
            require(all(v in enums.get(k, []) for k, v in values.items()), 'unknown_mad_science_enum')
            values = {k: enums[k].index(v) for k, v in values.items()}
        require(all(type(v) is int for v in values.values()), 'unsupported_card_saved_property')
        result['props'] = dict(
            ints=[
                dict(name=''.join(part.title() for part in k.split('_')), value=v) for k, v in values.items()
            ]
        )
    return result


def player_items(prefix):
    """Fold item changes since the last recorder snapshot (which rolls back reloads)."""
    last = max(i for i, x in enumerate(prefix) if x['t'] in ('header', 'resume'))
    snap = prefix[last]
    belt = sorted(snap['potions'], key=lambda v: v['slot'])
    require([p['slot'] for p in belt] == list(range(len(belt))), 'potion_slots_missing')
    belts = {tuple(p.get('id') for p in belt)}
    relics = [v['id'] for v in snap['relics']]
    capacities = {'POTION_BELT': 2, 'ALCHEMICAL_COFFER': 4, 'PHIAL_HOLSTER': 1}
    for x in prefix[last + 1 :]:
        tag = x['t']
        if tag == 'relic':
            relics.append(x['id'])
            belts = {b + (None,) * capacities.get(x['id'], 0) for b in belts}
        elif tag == 'relic_lost':
            require(x['id'] in relics, 'relic_removal_unknown')
            relics.remove(x['id'])
        elif tag in ('potion_used', 'potion_dropped'):
            belts = {b[:i] + (None,) + b[i + 1 :] for b in belts for i, v in enumerate(b) if v == x['id']}
            require(belts, 'potion_removal_unknown')
        elif tag == 'potion_got':
            belts = {b[: b.index(None)] + (x['id'],) + b[b.index(None) + 1 :] for b in belts if None in b}
            require(belts, 'potion_belt_overflow')
    require(len(belts) == 1, 'ambiguous_potion_slot')
    return relics, next(iter(belts))


@lru_cache(maxsize=1)
def card_types():
    # The alpha build decompiles this pinned assembly. Unknown constructor shapes
    # cannot establish an attack/skill counter and are left unsupported.
    folder = (
        Path(__file__).resolve().parents[1] / 'build/alpha-native/decompiled/MegaCrit.Sts2.Core.Models.Cards'
    )
    result = {}
    for path in folder.glob('*.cs'):
        match = re.search(r': base\([^,]+, CardType\.(\w+),', path.read_text())
        if match and path.stem != 'MadScience':
            key = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', path.stem).upper()
            result[key] = match[1]
    return result


def relic_props(rid, prefix):
    """Use the most recent exact snapshot/acquisition and only its subsequent events."""
    if rid not in PERSISTENT:
        return {}
    for i in range(len(prefix) - 1, -1, -1):
        x = prefix[i]
        if x['t'] in ('header', 'resume'):
            held = next((r for r in x['relics'] if r['id'] == rid), None)
            require(held is not None, 'missing_relic_snapshot:' + rid)
            state = held.get('state', {})
            break
        if x['t'] == 'relic' and x['id'] == rid:
            state = {}
            break
    events = prefix[i + 1 :]
    turns = sum(e['t'] == 'turn' and e['side'] == 'player' for e in events)

    def prop(field, value, kind='ints'):
        return {'props': {kind: [dict(name=field, value=value)]}}

    if rid in ('HAPPY_FLOWER', 'FAKE_HAPPY_FLOWER', 'PENDULUM'):
        period = 5 if rid == 'FAKE_HAPPY_FLOWER' else 3
        return prop('TurnsSeen', (state.get('turns_seen', 0) + turns) % period)
    if rid in ('VENERABLE_TEA_SET', 'FAKE_VENERABLE_TEA_SET'):
        charged = state.get('gain_energy_in_next_combat', False)
        for e in events:
            if e['t'] == 'room' and e['room_type'] == 'restsite':
                charged = True
            elif e['t'] == 'energy' and e.get('src') == 'turn':
                charged = False
        return prop('GainEnergyInNextCombat', charged, 'bools')
    if rid == 'SWORD_OF_STONE':
        wins = sum(
            e['t'] == 'combat_end' and e['result'] == 'victory' and e['combat_id'].endswith('_ELITE')
            for e in events
        )
        return prop('ElitesDefeated', state.get('elites_defeated', 0) + wins)
    if rid == 'TEA_OF_DISCOURTESY':
        starts = sum(e['t'] == 'combat_start' for e in events)
        return prop('CombatsLeft', max(0, state.get('combats_left', 1) - starts))
    if rid == 'BOOK_OF_FIVE_RINGS':
        count = state.get('cards_added', 0)
        fighting = False
        for e in events:
            if e['t'] == 'combat_start':
                fighting = True
            elif e['t'] == 'combat_end':
                fighting = False
            elif not fighting and e['t'] in ('acquire', 'transform'):
                count += 1
        return prop('CardsAdded', count)
    if rid in ('PEN_NIB', 'NUNCHAKU', 'TUNING_FORK'):
        skill = rid == 'TUNING_FORK'
        count = state.get('skills_played' if skill else 'attacks_played', 0)
        for e in events:
            if e['t'] == 'play':
                typ = card_types().get(e['id'])
                require(typ is not None, 'unknown_card_type:' + e['id'])
                count += typ == ('Skill' if skill else 'Attack')
        return prop('SkillsPlayed' if skill else 'AttacksPlayed', count if rid == 'NUNCHAKU' else count % 10)
    if rid == 'WINGED_BOOTS':
        if not any(e['t'] == 'room' for e in events):
            return prop('TimesUsed', state.get('times_used', 0))
    if rid == 'TOUCH_OF_OROBAS' and state.get('starter_relic') and state.get('upgraded_relic'):
        return {
            'props': {
                'model_ids': [
                    dict(name=field, value='RELIC.' + state[key])
                    for field, key in [('StarterRelic', 'starter_relic'), ('UpgradedRelic', 'upgraded_relic')]
                ]
            }
        }
    raise Mismatch('unresolved_relic_state:' + rid)


def build_entry(template, summary, journal, start_index):
    start = journal[start_index]
    act, floor, encounter = start['act'], start['floor'], start['encounter']
    hist = summary['map_point_history']
    local = floor - sum(map(len, hist[: act - 1]))
    require(1 < local <= len(hist[act - 1]), 'summary_floor_missing')
    node = hist[act - 1][local - 1]
    require(
        len(node['rooms']) == 1 and node['rooms'][0].get('model_id') == 'ENCOUNTER.' + encounter,
        'summary_encounter_mismatch',
    )
    previous = hist[act - 1][local - 2]['player_stats'][0]
    room_idx = next((i for i in range(start_index - 1, -1, -1) if journal[i]['t'] == 'room'), None)
    require(room_idx is not None, 'missing_room')
    room = journal[room_idx]
    require(
        room.get('id') == encounter
        and room['floor'] == floor
        and room.get('point_type') in ('elite', 'boss'),
        'unsupported_room_entry',
    )
    prefix = journal[:room_idx]
    header = next(x for x in reversed(prefix) if x['t'] == 'header')
    deck = next((x['cards'] for x in reversed(prefix) if x['t'] == 'deck'), None)
    require(deck is not None and len({c['c'] for c in deck}) == len(deck), 'missing_deck_snapshot')
    relics, slots = player_items(prefix)
    save = deepcopy(template)
    # The opening was used to serialize the native type, not as evidence for this room.
    save.pop('spire_public_history', None)
    save['map_point_history'] = deepcopy(hist[: act - 1] + [hist[act - 1][: local - 1]])
    past_nodes = [n for group in save['map_point_history'] for n in group]
    save['events_seen'] = [
        r['model_id'] for n in past_nodes for r in n['rooms'] if r.get('model_id', '').startswith('EVENT.')
    ]
    save['num_reloads'] = header['reloads']
    save['current_act_index'] = act - 1
    rooms = [x for x in prefix if x['t'] == 'room' and x['act'] == act and x['floor'] < floor]
    positions = {x['floor']: coord(x['coord']) for x in rooms if x.get('coord')}
    require(len(positions) == local - 1, 'missing_route_coordinates')
    save['visited_map_coords'] = [positions[k] for k in sorted(positions)]
    save['spire_alpha'].update(floor=local - 1, **coord(room['coord']))
    # spire_alpha.row is the destination; floor is the prior act floor.
    for a in range(act):
        board = next((x for x in reversed(prefix) if x['t'] == 'map' and x['act'] == a + 1), None)
        require(board is not None, 'missing_recorded_map')
        native = save['acts'][a]
        native.update(id=summary['acts'][a], saved_map=native_map(board))
        bank = native['rooms']
        bank.update(ancient_id='EVENT.' + board['ancient'], boss_id='ENCOUNTER.' + board['boss'])
        if board.get('boss2'):
            bank['second_boss_id'] = 'ENCOUNTER.' + board['boss2']
        else:
            bank.pop('second_boss_id', None)
    bank = save['acts'][act - 1]['rooms']
    prior = hist[act - 1][: local - 1]
    visited = Counter(r['room_type'] for n in prior for r in n['rooms'])
    if room['point_type'] == 'elite':
        bank['elite_encounter_ids'] = [
            r['model_id'] for n in prior for r in n['rooms'] if r['room_type'] == 'elite'
        ] + ['ENCOUNTER.' + encounter]
    bank['elite_encounters_visited'] = visited['elite']
    bank['boss_encounters_visited'] = visited['boss']
    acquired = {'SONG_BOW': 1}
    for i, n in enumerate(past_nodes, 1):
        stats = n['player_stats'][0]
        for rid in [r['choice'] for r in stats.get('relic_choices', []) if r['was_picked']] + stats.get(
            'bought_relics', []
        ):
            acquired[rid.removeprefix('RELIC.')] = i
        for rid in stats.get('relics_removed', []):
            acquired.pop(rid.removeprefix('RELIC.'), None)
    require(set(relics) == set(acquired) and len(relics) == len(acquired), 'summary_relic_inventory_mismatch')
    p = save['players'][0]
    p.update(
        deck=[native_card(c) for c in deck],
        current_hp=previous['current_hp'],
        max_hp=previous['max_hp'],
        gold=previous['current_gold'],
        max_energy=3,
        max_potion_slot_count=len(slots),
        relics=[
            dict(id='RELIC.' + rid, floor_added_to_deck=acquired[rid], **relic_props(rid, prefix))
            for rid in relics
        ],
        potions=[dict(id='POTION.' + v, slot_index=i) for i, v in enumerate(slots) if v],
        unlock_state=header['unlock_state'],
        extra_fields={},
    )
    p['discovered_potions'] = []
    p['discovered_relics'] = []
    return save, deck, node, room_idx
