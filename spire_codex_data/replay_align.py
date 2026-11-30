"""Align selected Spire Codex elite/boss journals against the v0.114.0 native engine."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import orjson
from main.env.engine import AlphaEngine
from main.env.protocol import ALPHA_GAME, ProtocolError, validate_frame
from main.env.saves import resume_fields
from .replay_combat import Battle, entities, name
from .replay_entry import Mismatch, build_entry, native_template, require, rng_at, streams


def fights(journal):
    starts = [
        (i, x)
        for i, x in enumerate(journal)
        if x['t'] == 'combat_start' and x['encounter'].endswith(('_ELITE', '_BOSS'))
    ]
    seen = Counter((x['act'], x['floor'], x['encounter']) for _, x in starts)
    for i, x in starts:
        end = next(
            (
                j
                for j in range(i + 1, len(journal))
                if journal[j]['t'] in ('combat_end', 'end', 'header', 'resume', 'combat_start', 'room_exit')
            ),
            None,
        )
        issue = None
        if seen[x['act'], x['floor'], x['encounter']] != 1:
            issue = 'repeated_room_attempt'
        elif (
            end is None
            or journal[end]['t'] != 'combat_end'
            or any(journal[end].get(k) != x.get(k) for k in ('combat_id', 'attempt_id', 'floor', 'act'))
        ):
            issue = 'incomplete_attempt'
        elif journal[end]['result'] != 'victory':
            issue = 'recorded_defeat'
        yield i, end, issue


def enter(engine, save, start):
    frame = engine.send(
        dict(
            cmd='resume_fight',
            encounter='ENCOUNTER.' + start['encounter'],
            value_boundaries=True,
            **resume_fields(save),
        )
    )
    if frame.get('type') == 'error':
        raise Mismatch('native_entry_error:' + frame['message'])
    validate_frame(frame)
    require(
        any(
            e['type'] == 'encounter_started'
            and e.get('encounter') == 'ENCOUNTER.' + start['encounter']
            and e['act'] == start['act']
            for e in frame['events']
        ),
        'native_encounter_mismatch',
    )
    receipt = engine.send(dict(cmd='fight_value_boundary', died=True))
    require(receipt.get('type') == 'fight_value_boundary', 'native_rng_snapshot_missing')
    return frame, {k: v for k, _, __, v in streams(receipt['context'])}


def align_entry(engine, save, start):
    counters = start['rng_state']
    base = {k: v for k, _, __, v in streams(save)}
    require(set(counters) == set(base), 'rng_stream_set_mismatch')
    before = dict(counters)
    for _ in range(3):
        for k, owner, key, _stream in streams(save):
            owner[key] = rng_at(base[k], before[k])
        frame, observed = enter(engine, save, start)
        delta = {k: v - observed[k]['counter'] for k, v in counters.items() if v != observed[k]['counter']}
        if not delta:
            require(
                all(observed[k] == rng_at(base[k], v) for k, v in counters.items()),
                'native_rng_words_mismatch',
            )
            return frame
        for k, diff in delta.items():
            before[k] += diff
    raise Mismatch('native_rng_boundary_mismatch')


def confirm_node_hp(exit_hp, journal, end, node):
    """The summary closes after rewards, which can heal. Account for recorded deltas."""
    hp = exit_hp
    for row in journal[end + 1 :]:
        if row['t'] in ('room_exit', 'end', 'header', 'room') or row.get('floor') != journal[end]['floor']:
            break
        if row['t'] == 'hp' and row['dst'] == 'player':
            require(
                row['hp'] - row['d'] == hp or row['hp'] == hp and row.get('overheal'),
                'postcombat_hp_delta_mismatch',
            )
            hp = row['hp']
        elif row['t'] == 'max_hp' and row['dst'] == 'player':
            hp = min(row['max_hp'], hp)
    require(hp == node['player_stats'][0]['current_hp'], 'summary_exit_hp_mismatch')


def confirm_entry(frame, deck, player):
    # Permanent deck is a multiset in the public frame. Ordered hand instances are
    # checked separately at player inputs, including their upgrade/enchantment.
    actual = Counter(
        (
            name(c),
            c['upgrade_level'],
            (c.get('enchantment') or '').split('.')[-1],
            c.get('enchantment_amount') or 0,
        )
        for c in entities(frame, 'card', 'deck')
    )
    wanted = Counter((c['id'], c['up'], c.get('enchantment', ''), c.get('amount', 0)) for c in deck)
    require(actual == wanted, 'native_permanent_deck_mismatch')
    require(
        Counter(name(r) for r in entities(frame, 'relic') if r.get('owner_ref') == 'player')
        == Counter(r['id'].removeprefix('RELIC.') for r in player['relics']),
        'native_relic_inventory_mismatch',
    )


def verify_run(job):
    root, scratch, record = job
    key = record['key']
    raw = gzip.decompress((root / (key + '.replay.jsonl.gz')).read_bytes())
    require(hashlib.sha256(raw).hexdigest() == record['sha256'], 'journal_digest_mismatch')
    journal = [orjson.loads(line) for line in raw.splitlines() if line.strip()]
    source = (root / (key + '.run.json')).read_bytes()
    summary = orjson.loads(source)
    head = journal[0]
    require(all(r['s'] == i for i, r in enumerate(journal)), 'journal_sequence_gap')
    require(
        all(
            h.get('seed') == record['seed']
            and h.get('build_id') == 'v0.114.0'
            and h.get('ascension') == record['ascension']
            and h.get('character') == 'FOOL'
            and h.get('player_count') == 1
            and h.get('replay_version') == 9
            and h.get('game_mode') == 'standard'
            and h.get('modifiers') == []
            for h in journal
            if h['t'] == 'header'
        ),
        'journal_identity_mismatch',
    )
    require(
        head.get('floor') == 0
        and summary['start_time'] == head['start_time']
        and summary['seed'] == head['seed']
        and summary['ascension'] == head['ascension']
        and summary['build_id'] == head['build_id']
        and len(summary['players']) == 1
        and summary['players'][0]['character'] == 'CHARACTER.FOOL'
        and head['t'] == 'header',
        'summary_identity_mismatch',
    )
    require(
        not any(x['t'] == 'console' for x in journal)
        and all(
            isinstance(x.get('mods'), list) and all(m.get('affects_gameplay') is False for m in x['mods'])
            for x in journal
            if x['t'] == 'header'
        ),
        'journal_integrity_mismatch',
    )
    report = dict(
        run=key,
        seed=head['seed'],
        split=record['split'],
        ascension=head['ascension'],
        journal_sha256=record['sha256'],
        summary_sha256=hashlib.sha256(source).hexdigest(),
        fights=[],
    )
    with AlphaEngine() as engine, gzip.open(scratch / (key + '.gz'), 'wb', compresslevel=2) as out:
        template = native_template(engine, head)
        for i, j, issue in fights(journal):
            x = journal[i]
            item = dict(
                act=x['act'],
                floor=x['floor'],
                kind='boss' if x['encounter'].endswith('_BOSS') else 'elite',
                encounter=x['encounter'],
                combat_id=x['combat_id'],
                attempt_id=x['attempt_id'],
                start=x['s'],
                status='rejected',
                matched_steps=0,
            )
            report['fights'].append(item)
            if issue:
                item['reason'] = issue
                continue
            item['end'] = journal[j]['s']
            battle = None
            try:
                save, deck, node, room = build_entry(template, summary, journal, i)
                require(not x['allies'], 'unsupported_allied_creature')
                actions = journal[i + 1 : j]
                require(
                    all(e.get('floor') == x['floor'] and e.get('act') == x['act'] for e in actions),
                    'fight_floor_changed',
                )
                order = next((e for e in actions if e['t'] == 'draw_order'), None)
                require(
                    order and Counter(order['order_deck_c']) == Counter(c['c'] for c in deck),
                    'deck_instance_set_mismatch',
                )
                player = save['players'][0]
                hp = player['current_hp']
                frame = align_entry(engine, save, x)
                confirm_entry(frame, deck, player)
                battle = Battle(engine, frame, x, deck, player, journal[room + 1 : i])
                exit_hp = battle.run(actions, journal[j], node)
                confirm_node_hp(exit_hp, journal, j, node)
                # Replay the identical save in a separate process. Compare all public entities,
                # relations, memory, legal candidates and chosen refs. Session routing IDs differ.
                with AlphaEngine() as second:
                    other_frame, _ = enter(second, save, x)
                    other = Battle(second, other_frame, x, deck, player, journal[room + 1 : i])
                    require(other.run(actions, journal[j], node) == exit_hp, 'second_run_outcome_mismatch')
                    require(
                        len(battle.steps) == len(other.steps)
                        and all(
                            a['frame']['public'] == b['frame']['public']
                            and a['frame']['legal'] == b['frame']['legal']
                            and a['candidate_ref'] == b['candidate_ref']
                            for a, b in zip(battle.steps, other.steps)
                        ),
                        'second_run_decisions_mismatch',
                    )
                require(battle.steps, 'no_recorded_actions')
                item.update(
                    status='verified',
                    matched_steps=len(battle.steps),
                    entry_hp=hp,
                    exit_hp=exit_hp,
                    adapter_sha256=frame['contract']['adapter_assembly_sha256'],
                    rounds=journal[j]['rounds'],
                    policy_steps=sum(not s['forced'] for s in battle.steps),
                )
                for s in battle.steps:
                    require('privileged' not in s['frame'], 'private_frame')
                    out.write(
                        orjson.dumps(
                            dict(
                                run=key,
                                split=record['split'],
                                combat_id=item['combat_id'],
                                attempt_id=x['attempt_id'],
                                kind=item['kind'],
                                label_source='human_replay',
                                **s,
                            ),
                            option=orjson.OPT_APPEND_NEWLINE,
                        )
                    )
            except (Mismatch, ProtocolError, KeyError) as exc:
                reason = 'missing_field:' + str(exc) if isinstance(exc, KeyError) else str(exc)
                item.update(
                    reason=reason,
                    matched_steps=len(battle.steps) if battle else 0,
                    stopped_at=getattr(battle, 'sequence', x['s']),
                )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--manifest',
        required=True,
        type=Path,
        help='Audited runs with key, seed, ascension, split and replay SHA-256',
    )
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    records = json.loads(args.manifest.read_bytes())['runs']
    require(args.workers > 0 and records, 'empty_selection_or_workers')
    for field in ('key', 'seed'):
        require(len({r[field] for r in records}) == len(records), 'duplicate_' + field)
    require(
        all(
            re.fullmatch('[0-9a-f]{16,64}', r['key']) and r['split'] in ('train', 'validation')
            for r in records
        ),
        'invalid_manifest',
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temp, ProcessPoolExecutor(max_workers=args.workers) as pool:
        stage = Path(temp)
        reports = []
        for report in pool.map(verify_run, [(args.raw, stage, r) for r in records]):
            reports.append(report)
            print(report['run'], dict(Counter(f['status'] for f in report['fights'])), flush=True)
        for split in ('train', 'validation'):
            dst = stage / (split + '.jsonl.gz')
            # Gzip members concatenate losslessly, including empty runs.
            with dst.open('wb') as out:
                for r in reports:
                    if r['split'] == split:
                        out.write((stage / (r['run'] + '.gz')).read_bytes())
                if not out.tell():
                    out.write(gzip.compress(b'', mtime=0))
        totals = {}
        for split in ('train', 'validation'):
            totals[split] = {}
            for kind in ('elite', 'boss'):
                rows = [f for r in reports if r['split'] == split for f in r['fights'] if f['kind'] == kind]
                full = [f for f in rows if f['status'] == 'verified']
                totals[split][kind] = dict(
                    attempts=len(rows),
                    verified=len(full),
                    steps=sum(f['matched_steps'] for f in full),
                    policy_steps=sum(f['policy_steps'] for f in full),
                )
        result = dict(
            version='codex-fool-native-combat-v1',
            game_sha256=ALPHA_GAME,
            manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            totals=totals,
            exports={
                split: hashlib.sha256((stage / (split + '.jsonl.gz')).read_bytes()).hexdigest()
                for split in ('train', 'validation')
            },
            runs=reports,
        )
        (stage / 'report.json').write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2))
        for file in ('train.jsonl.gz', 'validation.jsonl.gz', 'report.json'):
            (stage / file).replace(args.output / file)


if __name__ == '__main__':
    main()
