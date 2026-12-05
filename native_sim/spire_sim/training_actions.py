"""Build the public-state-v7 action section from independent state and instance references."""
import json
from dataclasses import dataclass, field


class MissingActionData(ValueError):
    """The current state projection cannot establish the requested native observation."""


@dataclass
class ActionIndex:
    """One decision's instance links. Card-selection option numbers refer to their original list."""
    hand: dict = field(default_factory=dict)
    enemies: dict = field(default_factory=dict)
    potion_target: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    map_points: dict = field(default_factory=dict)
    selection_by_option: dict = field(default_factory=dict)
    selection_by_deck: dict = field(default_factory=dict)
    selection_bank: list | None = None
    selection_cancelable: bool | None = None

    @classmethod
    def from_projection(cls, frame, card_catalog, *, inputs=None, entities=(), selection=None, deck_snapshot=None, combat_snapshot=None):
        index = cls()
        combat = frame.get('combat')
        deck = frame.get('deck', ())
        # BuildPublicSnapshot adds the permanent deck, then each distinct combat hand object in position order.
        for pos, card in enumerate((combat or {}).get('hand', ())):
            data = card_catalog.get(card['id'], {})
            index.hand[pos] = dict(ref=f'card:{len(deck) + pos}', card_type=data.get('type'),
                                   target_type=data.get('target'))
        inputs = inputs or {}
        for row in inputs.get('hand', ()):
            index.hand[row['position']] = row
        index.enemies.update(enumerate(inputs.get('enemy_refs', ())))
        for item in inputs.get('potion_targets', ()):
            index.potion_target[item['slot']] = item['target_type']
        if combat:
            for pos, enemy in enumerate(combat['enemies']):
                if 'ref' in enemy:
                    index.enemies[pos] = enemy['ref']
            for item in combat.get('potion_targets', ()):
                index.potion_target[item['slot']] = item['target_type']
        # When the independently generated entity view exists, it is authoritative for instance routing,
        # previews incl. empty arrays for hittable-target exclusions, and combat potion target modes.
        for e in entities:
            if 'ref' not in e:
                continue
            if e.get('entity_type') == 'card' and e.get('zone') == 'hand':
                index.hand[e['position']] = e
            elif e.get('entity_type') == 'enemy':
                index.enemies[e['position']] = e['ref']
            elif e.get('entity_type') == 'potion' and e.get('owner_ref') == 'player' and 'target_type' in e:
                index.potion_target[e['slot']] = e['target_type']
            elif e.get('entity_type') == 'map_node':
                index.map_points[(e['col'], e['floor'])] = e['ref']

        if selection is None:
            selection = inputs.get('selection')
        if selection and 'instances' in selection and combat_snapshot is not None:
            references = combat_snapshot['uid_refs']
            faces = {row['ref']:row for row in combat_snapshot['entities'] if 'ref' in row}
            options = selection['instances']
            entries = []
            for i, option in enumerate(options):
                ref = references.get(option['uid'])
                if ref is None:
                    # Synthetic offers (such as an attack potion) are first observed in the chooser.
                    if option['source'] != 'None':
                        break
                    face = {'content_id':option['id'],'upgraded':option['upgraded']}
                    if any(o['id']==option['id'] and o['upgraded']!=option['upgraded'] for o in options):
                        break
                else:
                    face = faces[ref]
                entries.append((selection_sort_key(face),i,ref))
            else:
                by_option, bank = {}, []
                next_ref = len(deck) + len(references)
                for _,i,ref in sorted(entries):
                    if ref is None:
                        ref=f'card:{next_ref}'
                        next_ref+=1
                    by_option[i]=ref
                    bank.append(ref)
                selection = dict(by_option=by_option, bank=bank,cancelable=selection['cancelable'])
        if selection and 'deck_options' in selection and deck_snapshot is not None:
            refs = deck_snapshot['deck_refs']
            faces = {row['ref']:row for row in deck_snapshot['entities'] if 'ref' in row}
            ordinals = selection['deck_options']
            chosen = [refs[i] for i in ordinals]
            selection = dict(by_option=chosen, by_deck=dict(zip(ordinals,chosen)),
                             bank=sorted(chosen,key=lambda ref:selection_sort_key(faces[ref])),
                             cancelable=selection['cancelable'])
        if selection and 'new_cards' in selection:
            offered = selection['new_cards']
            # All are newly instantiated and get their first snapshot refs in selection sort order.
            # Equal IDs with differing properties require a full per-instance face.
            keys = {}
            for _, face in offered:
                existing = keys.setdefault(face['id'],face)
                if existing != face:
                    break
            else:
                ordered = sorted(offered, key=lambda item:item[1]['id'])
                by_option = {i:f'card:{len(deck)+n}' for n,(i,_) in enumerate(ordered)}
                selection = dict(by_option=by_option, bank=list(by_option.values()),cancelable=selection['cancelable'])
        if selection is not None:
            options = selection.get('by_option', {})
            index.selection_by_option = dict(enumerate(options)) if isinstance(options, list) else options
            index.selection_by_deck = selection.get('by_deck', {})
            index.selection_bank = selection.get('bank')
            index.selection_cancelable = selection.get('cancelable')
        # During a room reward decision the combat piles are gone. Native adds new card-reward instances
        # after the permanent deck, in the offered groups' order. A claimed group allocates no refs.
        if frame['phase'] == 'rewards' and not combat:
            next_card = len(deck)
            for a in frame.get('legal', ()):
                if isinstance(a, dict) and 'reward' in a and 'card' in a:
                    index.groups[(a['reward'], a['card'])] = f'card:{next_card}'
                    next_card += 1
        return index


# PublicSelectionCard serializes this prefix in declaration order. The deck face includes
# extra observation fields after this prefix which must not affect selection tie-breakers.
SELECTION_FIELDS = ('entity_type','content_id','cost','card_type','rarity','upgraded','upgrade_level',
    'x_cost','star_cost','base_star_cost','stars_x','retain','exhaust_on_next_play','rider_effect',
    'keywords','stats','enchantment','enchantment_amount','affliction','affliction_amount','target_type',
    'effect_coverage','semantic_program','turn_end_in_hand','card_family','melodies')


def selection_sort_key(face):
    return json.dumps({k:face[k] for k in SELECTION_FIELDS if k in face},separators=(',',':'))


def required(table, key, name):
    if key not in table:
        raise MissingActionData(f'Missing {name} for {key!r}')
    return table[key]


def candidate(verb, slot, source=None, target=None):
    return dict(verb=verb, decoder_slot_ref=slot, source_refs=[] if source is None else [source],
                target_refs=[] if target is None else [target], effect_coverage='opaque')


CONTROLS = {
    'end_turn': ('END_TURN','end_turn'), 'confirm': ('FINISH_SELECTION','stop'),
    'cancel': ('CANCEL','cancel'), 'collect_treasure': ('OPEN_CHEST','open'),
    'leave_rewards': ('LEAVE_REWARDS','leave_rewards'), 'leave_room': ('LEAVE_ROOM','leave'),
    'leave_shop': ('LEAVE_ROOM','leave'), 'skip_relic': ('LEAVE_ROOM','leave'),
}


def from_action(action, position, frame, index):
    if frame['phase'] == 'card_reward':
        if isinstance(action, dict) and 'reward_card' in action:
            if action['reward_card'] is not None:
                ref = f"card:{len(frame['deck']) + action['reward_card']}"
                return candidate('TAKE_CARD_REWARD', 'take:' + ref, ref)
            ref = 'reward:alternative:Skip'
            return candidate('CHOOSE_REWARD_ALTERNATIVE', ref, ref)
        if action == 'sacrifice_card_reward':
            ref = 'reward:alternative:SACRIFICE'
            return candidate('CHOOSE_REWARD_ALTERNATIVE', ref, ref)
    if isinstance(action, str):
        if action == 'buy_removal':
            ref = f'shop:{position}'
            return candidate('BUY_ITEM', 'buy:' + ref, ref)
        if action not in CONTROLS:
            raise MissingActionData(f'Unmapped control {action!r}')
        return candidate(*CONTROLS[action])
    if 'play' in action:
        card = required(index.hand, action['play'], 'hand card')
        target = None if action['target'] is None else required(index.enemies, action['target'], 'enemy ref')
        source = card['ref']
        row = candidate('PLAY_CARD', f'play:{source}:{target or "none"}', source, target)
        if not card.get('card_type'):
            raise MissingActionData(f'Missing card type for {source}')
        if card['card_type'] == 'Attack':
            if 'public_previews' not in card or 'target_type' not in card:
                raise MissingActionData(f'Missing live attack preview or target type for {source}')
            previews = []
            for orig in card['public_previews']:
                if target is not None and orig['target_refs'] != [target]:
                    continue
                p = dict(orig)
                if card['target_type'] == 'RandomEnemy':
                    hits = p.pop('hits',None)
                    if hits is not None:
                        row['hits'] = hits
                previews.append(p)
            row['public_previews'] = previews
        return row
    if 'bundle' in action:
        ref = f"bundle:{action['bundle']}"
        return candidate('SELECT_BUNDLE', ref, ref)
    if 'divine' in action:
        tool, x, y = action['divine']
        if tool not in ('Small', 'Big'):
            raise MissingActionData(f'Unknown divination tool {tool!r}')
        source, target = 'tool:' + tool, f'cell:{x}:{y}'
        return candidate('DIVINE_CELL', f'{tool}:{target}', source, target)
    if 'move' in action:
        # A native map room's successors lie on its next row. The game numbers floor 1
        # on row 0 (the act's Ancient); at the new act's floor 0 its only target is row 0.
        col = action['move']
        target_row = action.get('row', frame['floor'])
        ref = index.map_points.get((col, target_row), f'map:{col}:{target_row}')
        return candidate('MOVE_TO_NODE', 'move:' + ref, ref)
    if 'event' in action:
        ref = f'option:{position}'
        return candidate('CHOOSE_EVENT_OPTION', 'event:' + ref, ref)
    if 'rest' in action:
        ref = f'rest:{position}'
        return candidate('CHOOSE_REST_OPTION', ref, ref)
    if 'use_potion' in action or 'discard_potion' in action:
        if 'discard_potion' in action:
            ref = f'potion:{action["discard_potion"]}'
            return candidate('DISCARD_POTION', 'discard:' + ref, ref)
        slot = action['use_potion']
        ref = f'potion:{slot}'
        target = None
        if action.get('target') is not None:
            target = required(index.enemies, action['target'], 'potion target enemy ref')
        elif frame['phase'] == 'combat':
            mode = required(index.potion_target, slot, 'potion target mode')
            if mode in ('Self','SelfOnly'):
                target = 'player'
            elif mode not in ('AnyEnemy','AllEnemies','None','RandomEnemy'):
                raise MissingActionData(f'Unsupported combat potion target mode {mode!r}')
        return candidate('USE_POTION', f'use:{ref}:{target or "none"}', ref, target)
    if 'reward' in action:
        group = action['reward']
        ref = f'reward:{group}'
        if 'alternative' in action:
            ref += ':alternative:' + action['alternative']
            return candidate('CHOOSE_REWARD_ALTERNATIVE', ref, ref)
        if 'card' in action:
            card = required(index.groups, (group, action['card']), 'reward card ref')
            return candidate('TAKE_CARD_REWARD', f'take:{ref}:{card}', card)
        return candidate('TAKE_REWARD', 'take:' + ref, ref)
    if 'chest_relic' in action:
        ref = f'treasure:{position}'
        return candidate('TAKE_TREASURE_RELIC', 'take:' + ref, ref)
    if any(k in action for k in ('item','buy_card','buy_potion','buy_relic')):
        ref = f'shop:{position}'
        return candidate('BUY_ITEM', 'buy:' + ref, ref)
    if 'deck_index' in action:
        ref = required(index.selection_by_deck, action['deck_index'], 'selected deck instance')
    else:
        key = next((k for k in ('choose','grant','smith','reward_card') if k in action), None)
        if key is None:
            raise MissingActionData(f'Unmapped candidate {action!r}')
        ref = required(index.selection_by_option, action[key], 'selection option ref')
    return candidate('SELECT_ONE', ref, ref)


def actions(frame, index):
    """Return legal and decoder_bank sections, raising on unresolved fields. Terminal has no decoder_bank."""
    if frame['phase'] == 'terminal':
        return {'legal': {'candidates': []}}
    rows = []
    for i, a in enumerate(frame['legal']):
        row = from_action(a, i, frame, index)
        row['candidate_ref'] = f'c{i}'
        rows.append(row)
    if not rows:
        raise MissingActionData('Independent decision has no legal actions')
    bank = None
    if frame['phase'] == 'card_select':
        if index.selection_bank is None or index.selection_cancelable is None:
            raise MissingActionData('Missing complete independently ordered selection decoder bank or cancelability')
        bank = [candidate('SELECT_ONE', r, r) for r in index.selection_bank]
        bank.append(candidate('FINISH_SELECTION','stop'))
        if index.selection_cancelable:
            bank.append(candidate('CANCEL','cancel'))
        slots = {b['decoder_slot_ref']: b for b in bank}
        if len(slots) != len(bank) or any(slots.get(r['decoder_slot_ref']) !=
                {k:v for k,v in r.items() if k != 'candidate_ref'} for r in rows):
            raise MissingActionData('Selection decoder bank does not uniquely cover offered actions')
    if len({r['decoder_slot_ref'] for r in rows}) != len(rows):
        raise MissingActionData('Ambiguous decoder slots')
    return {'legal': {'candidates': rows}, 'public': {'decoder_bank': bank}}


def decision_index(engine, frame, card_catalog=None, *, inputs=None, deck_snapshot=None, combat_snapshot=None):
    """Bind an independent frame to its live instance references. Supplied snapshots are reused."""
    if inputs is None:
        inputs = engine.request('action_inputs')
    chooser = inputs.get('selection') or {}
    if 'deck_options' in chooser and deck_snapshot is None:
        deck_snapshot = engine.public_deck()
    if 'instances' in chooser and combat_snapshot is None:
        combat_snapshot = engine.public_combat_piles(len(frame['deck']), inputs.get('hand', ()))
    return ActionIndex.from_projection(frame, card_catalog or {}, inputs=inputs,
                                       deck_snapshot=deck_snapshot, combat_snapshot=combat_snapshot)


def training_actions(engine, frame, **snapshots):
    """Publish the decision's legal.candidates and public.decoder_bank from the running campaign."""
    return actions(frame, decision_index(engine, frame, **snapshots))


def decision_sections(engine, frame, *, inputs=None, deck_snapshot=None, combat_snapshot=None):
    """Publish legal, decoder bank and selection context from one independent snapshot."""
    from .selection import selection_context
    if inputs is None:
        inputs = engine.request('action_inputs')
    index = decision_index(engine,frame,inputs=inputs,deck_snapshot=deck_snapshot,combat_snapshot=combat_snapshot)
    result = actions(frame,index)
    if frame['phase'] != 'terminal':
        result['public']['selection_context'] = selection_context(frame,index,inputs)
    return result
