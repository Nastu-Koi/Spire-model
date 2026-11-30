"""Match recorded Fool combat actions to current native public decision frames."""

from collections import Counter
from main.env.control import is_policy_frame
from main.env.protocol import execution_command, validate_frame
from .replay_entry import require, Mismatch


def entities(frame, kind, zone=None):
    return [
        e
        for e in frame['public'].get('entities', [])
        if e['entity_type'] == kind and (zone is None or e.get('zone') == zone)
    ]


def name(obj):
    return obj['content_id'].split('.')[-1]


def icon(value):
    return value.replace('_', '').lower()


def generated_in_hand(rows):
    """Record later journal evidence that a generated instance went directly to hand.

    An intervening draw, physical pick, transform or pile removal breaks the inference.
    This pass only validates reconstruction. The exported observation comes from the game.
    """
    next_use = {}
    confirmed = set()
    for row in reversed(rows):
        tag = row['t']
        if tag == 'generate':
            if next_use.pop(row['c'], False):
                confirmed.add(row['s'])
        elif tag == 'flush':
            for cid in row['flushed_c'] + row['retained_c']:
                next_use[cid] = True
        elif tag in ('draw', 'play', 'exhaust', 'discard'):
            next_use[row['c']] = (
                tag == 'play' and not row.get('auto') or tag == 'exhaust' and row.get('ethereal')
            )
        elif tag == 'pick':
            for card in row['cards']:
                next_use[card['c']] = False
        elif tag == 'transform':
            next_use[row['from_c']] = next_use[row['to_c']] = False
    return confirmed


class Battle:
    def __init__(self, engine, frame, start, deck, player, setup):
        self.engine = engine
        self.frame = frame
        self.enemies = {e['cid']: dict(e) for e in start['enemies']}
        self.block = Counter()
        self.hp = player['current_hp']
        self.max_hp = player['max_hp']
        self.gold = player['gold']
        self.belt = [None] * player['max_potion_slot_count']
        for potion in player['potions']:
            self.belt[potion['slot_index']] = potion['id'].removeprefix('POTION.')
        self.capacity = None
        self.consuming = None
        self.encounter_id = next(
            e['encounter_id'] for e in frame['events'] if e['type'] == 'encounter_started'
        )
        self.energy = self.arrows = self.round = None
        self.hand = []
        self.cards = {}
        self.deck = {c['c']: c for c in deck}
        self.steps = []
        self.resolving = None
        self.powers = {}
        self.copies = {}
        self.hand_generation = set()
        self.end_state_sequence = None
        self.intents = {}
        self.turn_ended = False
        self.loss = 0
        for x in setup:
            self.effect(x)

    def effect(self, row):
        tag = row['t']
        if tag == 'draw_order':
            require(
                len(row['order_c']) == len(row['order_deck_c']) == len(set(row['order_c'])),
                'opening_instance_map_mismatch',
            )
            self.copies = dict(zip(row['order_c'], row['order_deck_c']))
        elif (
            tag == 'generate'
            and row['c'] not in self.hand
            and (
                row['s'] in self.hand_generation
                or row['id']
                in {
                    'VITRIOL': {'SADNESS'},
                    'SORROWFUL_STRIKE': {'SADNESS'},
                    'BRIGHTEN_UP': {'SADNESS', 'JOY'},
                }.get(self.resolving, ())
            )
        ):
            if len(self.hand) < 10:
                self.hand.append(row['c'])
                self.cards[row['c']] = (row['id'], row.get('deck_c'))
        elif tag in ('power', 'power_lost') and row['id'] in {
            'AIM_POWER',
            'STRENGTH_POWER',
            'DEXTERITY_POWER',
            'VULNERABLE_POWER',
            'WEAK_POWER',
            'FRAIL_POWER',
        }:
            owner = row.get('tgt_cid', 'player' if row['tgt'] == 'FOOL' else None)
            self.powers[owner, row['id']] = row.get('amount', 0)
        elif tag == 'draw':
            cid = row['c']
            require(cid not in self.hand, 'duplicate_hand_instance')
            if cid in self.copies:
                require(row.get('deck_c') == self.copies[cid], 'draw_instance_mismatch')
            self.hand.append(cid)
            self.cards[cid] = (row['id'], row.get('deck_c'))
        elif tag in ('exhaust', 'discard'):
            if row['c'] in self.hand:
                self.hand.remove(row['c'])
        elif tag == 'transform' and row['from_c'] in self.hand:
            idx = self.hand.index(row['from_c'])
            self.hand[idx] = row['to_c']
            self.cards[row['to_c']] = (row['to_id'], None)
        elif tag == 'energy':
            self.energy = row['energy']
        elif tag == 'arrow' and 'slots' in row:
            self.arrows = row['slots'].count('retrieved')
            self.capacity = len(row['slots'])
        elif tag == 'block':
            self.block[row.get('src_cid', 'player')] = row['left']
        elif tag == 'potion_got':
            require(None in self.belt, 'combat_potion_belt_overflow')
            self.belt[self.belt.index(None)] = row['id']
        elif tag == 'potion_used' and self.consuming == row['id']:
            self.consuming = None
        elif tag == 'potion_used':
            require(self.belt.count(row['id']) == 1, 'combat_potion_slot_unknown')
            self.belt[self.belt.index(row['id'])] = None
        elif tag == 'gold':
            self.gold = row['gold']
        elif tag == 'hp' and row['dst'] == 'player':
            self.hp = row['hp']
        elif tag in ('hp', 'max_hp') and row.get('dst_cid') in self.enemies:
            foe = self.enemies[row['dst_cid']]
            foe['hp'] = row['hp']
            if tag == 'max_hp':
                foe['max_hp'] = row['max_hp']
        elif tag == 'hit':
            dst = row.get('dst_cid', 'player' if row['dst'] == 'player' else None)
            require(dst == 'player' or dst in self.enemies, 'unknown_hit_target')
            # Recorder emits block.broken before the hit for a fully consumed block.
            self.block[dst] = max(0, self.block[dst] - row.get('blocked', 0))
            if dst == 'player':
                self.hp = max(0, self.hp - row['dmg'])
                self.loss += row['dmg']
            else:
                foe = self.enemies[dst]
                foe['hp'] = 0 if row.get('killed') else max(0, foe['hp'] - row['dmg'])
        elif tag == 'hp_loss':
            # The absolute hp event, when supplied, supersedes this value.
            self.hp -= row['dmg']
            self.loss += row['dmg']
        elif tag == 'spawn':
            require(row['side'] == 'enemy' and row['cid'] not in self.enemies, 'unsupported_spawn')
            self.enemies[row['cid']] = dict(row)
        elif tag == 'intent' and row.get('at') in ('turn_start', 'set', 'roll'):
            self.intents[row['src_cid']] = row
        elif tag == 'max_hp' and row['dst'] == 'player':
            self.max_hp = row['max_hp']
            self.hp = row['hp']

    def state(self):
        f = self.frame
        require(
            f['boundary'] == 'decision' and f['public']['phase'] in ('combat', 'card_select'),
            'combat_phase_mismatch',
        )
        (player,) = entities(f, 'player')
        for prop, value in [
            ('hp', self.hp),
            ('round', self.round),
            ('block', self.block['player']),
            ('energy', self.energy),
            ('available_arrows', self.arrows),
            ('arrow_capacity', self.capacity),
            ('gold', self.gold),
            ('max_hp', self.max_hp),
            ('capacity', len(self.belt)),
        ]:
            require(value is not None and player[prop] == value, 'player_' + prop + '_mismatch')
        require(
            {p['slot']: name(p) for p in entities(f, 'potion')}
            == {i: v for i, v in enumerate(self.belt) if v},
            'potion_inventory_mismatch',
        )
        native = sorted((e for e in entities(f, 'enemy') if e.get('hp') != 0), key=lambda e: e['position'])
        live = [e for e in self.enemies.values() if e['hp'] > 0]
        require(
            [(name(e), e['hp'], e['max_hp']) for e in native]
            == [(e['id'], e['hp'], e['max_hp']) for e in live],
            'enemy_state_mismatch',
        )
        enemies = {}
        for foil, obs in zip(live, native):
            cid = foil['cid']
            enemies[cid] = obs['ref']
            require(obs['block'] == self.block[cid], 'enemy_block_mismatch')
            if cid in self.intents:
                recorded = self.intents[cid]
                icons = [e for e in entities(f, 'intent') if e['owner_ref'] == obs['ref']]
                require(
                    [icon(e['intent']) for e in icons] == list(map(icon, recorded['intents'])),
                    'enemy_intent_mismatch',
                )
                if 'dmg' in recorded:
                    require(
                        any(
                            e.get('damage') == recorded['dmg'] and e.get('hits') == recorded['hits']
                            for e in icons
                        ),
                        'enemy_intent_damage_mismatch',
                    )
        known_powers = {(e['owner_ref'], name(e)): e['stacks'] for e in entities(f, 'power')}
        for (cid, power), amount in self.powers.items():
            ref = 'player' if cid == 'player' else enemies.get(cid)
            if ref is not None:
                require(known_powers.get((ref, power), 0) == amount, 'power_mismatch:' + power)
        hand = sorted(entities(f, 'card', 'hand'), key=lambda e: e['position'])
        require([name(c) for c in hand] == [self.cards[c][0] for c in self.hand], 'hand_order_mismatch')
        for cid, card in zip(self.hand, hand):
            original = self.cards[cid][1]
            if original is not None:
                require(original in self.deck, 'unknown_deck_instance')
                source = self.deck[original]
                require(
                    card['upgrade_level'] == source['up']
                    and (card.get('enchantment') or '').split('.')[-1] == source.get('enchantment', '')
                    and (card.get('enchantment_amount') or 0) == source.get('amount', 0),
                    'hand_card_properties_mismatch',
                )
        return dict(zip(self.hand, hand)), enemies

    def take(self, row, verb):
        if verb == 'END_TURN' and self.end_state_sequence is not None:
            cards, enemies = {}, {}
        else:
            cards, enemies = self.state()
        self.intents.clear()
        opts = [c for c in self.frame['legal']['candidates'] if c['verb'] == verb]
        if verb != 'END_TURN':
            if verb == 'PLAY_CARD':
                card = cards.get(row['c'])
                require(
                    card
                    and name(card) == row['id']
                    and card['upgrade_level'] == row['up']
                    and self.cards[row['c']][1] == row.get('deck_c'),
                    'played_card_instance_mismatch',
                )
                sources = [card['ref']]
            else:
                sources = [p['ref'] for p in entities(self.frame, 'potion') if name(p) == row['id']]
                require(len(sources) == 1, 'ambiguous_potion_slot')
            target = row.get('target_cid')
            if target is not None:
                require(
                    target in enemies and self.enemies[target]['id'] == row.get('target'),
                    'unknown_action_target',
                )
                targets = [[enemies[target]]]
            elif row.get('target') in ('FOOL', 'player'):
                targets = [[], ['player']]
            else:
                require(not row.get('target'), 'target_instance_missing')
                targets = [[]]
            opts = [c for c in opts if c['source_refs'] == sources and c['target_refs'] in targets]
        self.execute(row, opts, verb)

    def execute(self, row, opts, verb):
        require(len(opts) == 1, 'missing_or_ambiguous_legal_' + verb)
        (chosen,) = opts
        before = self.frame
        self.frame = validate_frame(self.engine.send(execution_command(before, chosen['candidate_ref'])))
        evidence = (
            self.end_state_sequence
            if verb == 'END_TURN' and self.end_state_sequence is not None
            else row['s']
        )
        self.end_state_sequence = None
        self.steps.append(
            dict(
                frame=before,
                candidate_ref=chosen['candidate_ref'],
                sequence=row['s'],
                state_sequence=evidence,
                forced=not is_policy_frame(before),
            )
        )

    def pick(self, row):
        prompted = self.frame['public']['phase'] == 'card_select'
        to_hand = self.resolving in ('KI_CHANT', 'LOCKED_IN', 'DROPLET_OF_PRECOGNITION')
        require(
            prompted or (to_hand and self.frame['public']['phase'] == 'combat'), 'native_selection_missing'
        )
        hand = {}
        selection = self.frame['routing'].get('selection_id')
        if prompted:
            hand, _ = self.state()
            self.intents.clear()
        require(row['n_picked'] == len(row['cards']), 'incomplete_recorded_pick')
        for picked in (row['cards'] if prompted else []):
            require(self.frame['routing'].get('selection_id') == selection, 'selection_boundary_mismatch')
            by_ref = {c['ref']: c for c in entities(self.frame, 'card')}
            opts = [
                a
                for a in self.frame['legal']['candidates']
                if a['verb'] == 'SELECT_ONE'
                and name(by_ref[a['source_refs'][0]]) == picked['id']
                and by_ref[a['source_refs'][0]]['upgrade_level'] == picked['up']
                and (picked['c'] not in hand or a['source_refs'] == [hand[picked['c']]['ref']])
            ]
            self.execute(row, opts, 'SELECT_ONE')
        if prompted and self.frame['routing'].get('selection_id') == selection:
            opts = [a for a in self.frame['legal']['candidates'] if a['verb'] == 'FINISH_SELECTION']
            self.execute(row, opts, 'FINISH_SELECTION')
        if to_hand:
            for picked in row['cards']:
                cid = picked['c']
                require(cid in self.copies and cid not in self.hand, 'unresolved_selected_instance')
                self.cards[cid] = (picked['id'], self.copies[cid])
                if len(self.hand) < 10:
                    self.hand.append(cid)
            if not prompted:
                self.state()  # Native autoselection returned these exact instances to the hand.

    def end_hook(self, row):
        if row['t'] == 'intent':
            return row.get('at') == 'turn_end'
        if (
            row['t'] != 'block'
            or row.get('src') != 'player'
            or row.get('reason') != 'gained'
            or row.get('card')
        ):
            return False
        # Both relics have a native BeforeSideTurnEnd trigger. Check its public
        # preconditions and amount before treating a block event as button evidence.
        (player,) = entities(self.frame, 'player')
        for relic in entities(self.frame, 'relic'):
            if name(relic) == 'CLOAK_CLASP' and row['n'] == len(self.hand) * relic['stats']['Block']:
                return True
            if (
                name(relic) == 'RIPPLE_BASIN'
                and player['attacks_played_this_turn'] == 0
                and row['n'] == relic['stats']['Block']
            ):
                return True
        return False

    def run(self, rows, end, node):
        self.hand_generation = generated_in_hand(rows)
        # An end-turn hook can change block, HP or piles before the recorder logs
        # flush/end_turn. Test journal boundaries only in the interval with END_TURN
        # as its next input. Keep evidence tied to this exact native decision.
        end_interval = set()
        ending = False
        for event in reversed(rows):
            if event['t'] == 'end_turn':
                ending = event['side'] == 'player'
            if ending:
                end_interval.add(event['s'])
            if (
                event['t'] in ('turn', 'pick', 'decision', 'potion_start')
                or event['t'] == 'play'
                and not event.get('auto')
            ):
                ending = False
        for i, row in enumerate(rows):
            self.sequence = row['s']
            tag = row['t']
            if (
                row['s'] in end_interval
                and not self.turn_ended
                and self.frame['public']['phase'] == 'combat'
                and self.end_hook(row)
            ):
                try:
                    self.state()
                except Mismatch:
                    pass
                else:
                    self.end_state_sequence = row['s']
            if tag == 'turn' and row['side'] == 'player':
                self.resolving = None
                self.round = row['round']
                self.turn_ended = False
            elif (
                tag == 'energy'
                and row['d'] < 0
                and i + 1 < len(rows)
                and rows[i + 1]['t'] == 'play'
                and (-row['d'] == rows[i + 1]['cost_paid'] and self.energy == row['energy'] - row['d'])
            ):
                # Some recorder builds serialize payment immediately before the play hook.
                continue
            elif tag == 'hp_loss' and i and rows[i - 1]['t'] == 'hp' and rows[i - 1].get('d') == -row['dmg']:
                self.loss += row['dmg']
            elif tag == 'pick':
                self.pick(row)
            elif tag == 'play':
                self.resolving = row['id']
                if not row.get('auto') and row.get('play_index', 0) == 0:
                    self.take(row, 'PLAY_CARD')
                    self.hand.remove(row['c'])
                    self.energy -= row['cost_paid']
                    if row['result_pile'] == 'hand':
                        self.hand.append(row['c'])
                elif row['c'] in self.hand:
                    self.hand.remove(row['c'])
            elif tag == 'potion_start':
                self.resolving = row['id']
                self.take(row, 'USE_POTION')
                require(
                    self.consuming is None and self.belt.count(row['id']) == 1, 'combat_potion_slot_unknown'
                )
                self.belt[self.belt.index(row['id'])] = None
                self.consuming = row['id']
            elif (
                tag == 'end_turn'
                and row['side'] == 'player'
                or tag == 'flush'
                or tag == 'exhaust'
                and row.get('ethereal')
            ):
                if not self.turn_ended:
                    boundary = next(
                        (e for e in rows[i:] if e['t'] in ('end_turn', 'play', 'potion_start', 'decision')),
                        None,
                    )
                    require(
                        boundary and boundary['t'] == 'end_turn' and boundary['side'] == 'player',
                        'end_turn_trigger_unknown',
                    )
                    self.take(boundary, 'END_TURN')
                    self.turn_ended = True
                    self.resolving = None
                if tag == 'flush':
                    require(
                        set(row['retained_c'] + row['flushed_c']) == set(self.hand), 'hand_flush_mismatch'
                    )
                    self.hand[:] = row['retained_c']
                else:
                    self.effect(row)
            elif tag in (
                'decision',
                'escape',
                'play_blocked',
                'potion_dropped',
                'room',
                'header',
                'resume',
                'end',
            ):
                raise Mismatch('unsupported_combat_event:' + tag)
            else:
                self.effect(row)
        self.sequence = end['s']
        require(
            end['result'] == 'victory'
            and any(
                e['type'] == 'encounter_completed'
                and e.get('encounter_id') == self.encounter_id
                and e.get('result') == 'victory'
                for e in self.frame['events']
            ),
            'native_result_mismatch',
        )
        require(self.round == end['rounds'] == node['rooms'][0]['turns_taken'], 'outgoing_round_mismatch')
        require(self.loss == end['hp_lost_total'], 'hp_lost_total_mismatch')
        public = self.frame['public']
        hp = (
            public['outcome']['hp']
            if self.frame['boundary'] == 'terminal'
            else entities(self.frame, 'player')[0]['hp']
        )
        require(self.hp == hp, 'outgoing_hp_mismatch')
        return hp
