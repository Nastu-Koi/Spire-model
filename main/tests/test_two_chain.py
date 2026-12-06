import pytest

from main.learn.gae import normalize, trajectory


def test_rewards_between_combat_and_map_are_folded_and_terminal_masks_bootstrap():
    def m(phase, fight, reward, value):
        return dict(act=1, phase=phase, fight=fight, reward=reward, sampled_value=value)
    macros = [m("map", None, 1, .1), m("combat", 0, 2, .2), m("combat", 0, 3, .3),
              m("rewards", None, 4, .4), m("map", None, 5, .5)]
    rows = trajectory(macros)
    assert rows[-1].target == 5
    assert rows[2].target == 3 + 4 + .5
    assert rows[1].target == pytest.approx(2 + .3 + .95 * (7.5 - .3))
    assert rows[3].target == pytest.approx(4 + .5 + .95 * 4.5)
    assert rows[0].target == pytest.approx(6 + .4 + .95 * (rows[3].target - .4))
    assert trajectory(macros[:-1], bootstrap=.5)[2].target == rows[2].target
    targets = [r.target for r in rows]
    practice = trajectory(macros, practice=True)
    stats = normalize({"run": rows, "practice": practice})
    assert stats["last_combat_offset"][1] == pytest.approx(7.2)
    assert [r.target for r in rows] == pytest.approx([targets[0], targets[1] - .95*7.2,
                                                    targets[2] - 7.2, *targets[3:]])
    assert [r.target for r in practice] == targets
    for combat in (True, False):
        phase = [r.advantage for r in rows + practice if r.combat == combat]
        assert sum(phase) == pytest.approx(0)
        assert sum(x*x for x in phase) == pytest.approx(len(phase))


def test_public_preview_stun_and_unknown_hp_do_not_consult_draw_or_move():
    from main.encoding.turn_preview import compute

    rows = [dict(entity_type="player", ref="player", hp=31, block=3, energy=2),
            dict(entity_type="enemy", ref="foe", content_id="MONSTER.TERROR_EEL", hp=80, block=1),
            dict(entity_type="intent", owner_ref="foe", intent="Attack", total_damage=12),
            dict(entity_type="power", owner_ref="foe", content_id="POWER.SHRIEK_POWER", stacks=75),
            dict(entity_type="card", ref="strike", content_id="CARD.STRIKE_FOOL", zone="hand", cost=1, turn_end_in_hand=False)]
    card = dict(verb="PLAY_CARD", source_refs=["strike"], target_refs=["foe"],
                public_previews=[dict(damage=6, hits=1, hit_scope="guaranteed", target_refs=["foe"])])
    now, (played,) = compute({"entities": rows}, [card])
    assert (now["end_hp"], now["end_hp_loss"], played["target_killed"], played["remaining_energy"]) == (22, 9, False, 1)
    rows[1]["hp"] = 81
    assert compute({"entities": rows}, [card])[0]["end_hp"] == 22
    rows[1]["hp_display"] = "InfiniteWithoutNumbers"
    assert compute({"entities": rows}, [card])[1][0].get("target_killed") is None


def test_public_turn_applies_orichalcum_plating_orbs_and_hand_damage_in_native_order():
    from main.encoding.turn_preview import compute

    rows = [
        dict(ref="player", entity_type="player", hp=20, block=0, energy=2),
        dict(ref="foe", entity_type="enemy", content_id="MONSTER.SEAPUNK", hp=40, block=0),
        dict(entity_type="intent", owner_ref="foe", intent="Attack", damage=5, hits=3, total_damage=15),
        dict(entity_type="relic", owner_ref="player", content_id="RELIC.ORICHALCUM", stats={"Block": 6}),
        dict(entity_type="power", owner_ref="player", content_id="POWER.PLATING_POWER", stacks=2),
        dict(entity_type="orb", content_id="ORB.FROST_ORB", stats={"passive": 3}),
        dict(ref="burn", entity_type="card", zone="hand", content_id="CARD.BURN", turn_end_in_hand=True,
             stats={"Damage": 2}),
        dict(ref="block", entity_type="card", zone="hand", content_id="CARD.DEFEND_DEFECT",
             displayed_block=5, cost=1, turn_end_in_hand=False),
    ]
    now, (play,) = compute({"entities": rows}, [dict(verb="PLAY_CARD", source_refs=["block"], target_refs=[])])
    assert (now["end_block_before_attacks"], now["end_hp"]) == (9, 14)
    assert play["block_gained"] == 5


def test_public_turn_redirects_each_hit_and_prices_only_unblocked_hp_loss():
    from main.encoding.turn_preview import compute

    rows = [
        dict(ref="player", entity_type="player", hp=30, block=2),
        dict(ref="foe", entity_type="enemy", content_id="MONSTER.TOADPOLE", hp=40, block=0),
        dict(entity_type="intent", owner_ref="foe", intent="Attack", damage=4, hits=5, total_damage=20),
        dict(ref="dog", entity_type="summon", content_id="MONSTER.WUPPY", hp=3),
        dict(entity_type="power", owner_ref="dog", content_id="POWER.WUPPYS_LOYALTY_POWER", stacks=1),
        dict(ref="osty", entity_type="summon", content_id="MONSTER.OSTY", hp=3),
        dict(entity_type="power", owner_ref="osty", content_id="POWER.DIE_FOR_YOU_POWER", stacks=1),
        dict(entity_type="relic", owner_ref="player", content_id="RELIC.TUNGSTEN_ROD", stats={"HpLossReduction": 1}),
        dict(entity_type="power", owner_ref="player", content_id="POWER.BUFFER_POWER", stacks=1),
    ]
    # First two hits consume the two pets and player block. Buffer cancels the third.
    assert compute({"entities": rows}, [])[0]["end_hp"] == 24


def test_state_lightning_reweights_after_a_kill_and_guard_shows_only_direct_block():
    from main.encoding.turn_preview import compute

    rows = [
        dict(entity_type="player", ref="player", hp=20, max_hp=40, block=0, energy=1),
        dict(entity_type="enemy", ref="a", content_id="MONSTER.TOADPOLE", hp=2, block=0),
        dict(entity_type="enemy", ref="b", content_id="MONSTER.SEAPUNK", hp=6, block=0),
        dict(entity_type="intent", owner_ref="a", intent="Attack", damage=8, hits=1),
        dict(entity_type="intent", owner_ref="b", intent="Attack", damage=3, hits=1),
        dict(entity_type="orb", content_id="ORB.LIGHTNING_ORB", stats={"passive": 3}),
        dict(entity_type="orb", content_id="ORB.LIGHTNING_ORB", stats={"passive": 3}),
        dict(entity_type="card", ref="guard", content_id="CARD.DEFEND_DEFECT", zone="hand",
             cost=1, displayed_block=4, turn_end_in_hand=False),
    ]
    bank = [dict(verb="END_TURN"), dict(verb="PLAY_CARD", source_refs=["guard"])]
    now, (end, guard) = compute({"entities": rows}, bank)

    def bounds(row):
        return row["end_hp_min"], row["end_hp_max"], row["end_hp_mean"]

    # Killing a first removes it from the second roll. Only b,b (1/4) leaves a attacking.
    assert bounds(now) == (12, 17, 15.75)
    assert end == bank[0] and guard["block_gained"] == 4
    assert now["end_hp"] is now["end_hp_loss"] is None
    assert now["end_block_before_attacks"] == 0
    # A glass orb follows the random hit. One branch wins and heals, the other takes 3.
    rows[2]["hp"] = 4
    rows[6].update(content_id="ORB.GLASS_ORB", stats={"passive": 2})
    rows.append(dict(entity_type="relic", owner_ref="player", content_id="RELIC.BURNING_BLOOD", stats={"Heal": 6}))
    now = compute({"entities": rows}, bank)[0]
    assert bounds(now) == (17, 26, 21.5)
    assert now["end_block_before_attacks"] is None
    rows.append(dict(entity_type="relic", owner_ref="player", content_id="RELIC.PAELS_TOOTH"))
    assert bounds(compute({"entities": rows}, bank)[0]) == (None, None, None)


def test_zap_dualcast_and_gold_plated_cables_use_the_current_front_orb():
    from main.encoding.turn_preview import compute
    rows = [
        dict(entity_type="player", ref="p", character="DEFECT", hp=30, block=0, energy=2),
        dict(entity_type="enemy", ref="a", content_id="MONSTER.TOADPOLE", hp=6, block=0),
        dict(entity_type="enemy", ref="b", content_id="MONSTER.SEAPUNK", hp=20, block=0),
        dict(entity_type="intent", owner_ref="a", intent="Attack", damage=8, hits=1),
        dict(entity_type="intent", owner_ref="b", intent="Defend"),
        dict(entity_type="orb_slots", capacity=2),
        dict(entity_type="orb", content_id="ORB.LIGHTNING_ORB", stats={"passive": 3, "evoke": 8}),
        dict(entity_type="relic", owner_ref="p", content_id="RELIC.GOLD_PLATED_CABLES"),
        dict(entity_type="card", ref="zap", content_id="CARD.ZAP", cost=1, zone="hand", turn_end_in_hand=False),
        dict(entity_type="card", ref="dual", content_id="CARD.DUALCAST", cost=1, zone="hand", turn_end_in_hand=False),
    ]
    bank = [dict(verb="PLAY_CARD", source_refs=[ref]) for ref in ("zap", "dual")]
    now, (zap, dual) = compute({"entities": rows}, bank)
    assert now["end_hp_mean"] == 24
    assert zap["remaining_energy"] == dual["remaining_energy"] == 1
    rows[6].update(content_id="ORB.PLASMA_ORB", stats={"evoke": 2})
    _, (zap, dual) = compute({"entities": rows}, bank)
    assert (zap["remaining_energy"], dual["remaining_energy"]) == (1, 5)
    rows[5]["capacity"] = 1
    assert compute({"entities": rows}, bank)[1][0]["remaining_energy"] == 3


def test_potions_expose_immediate_heal_block_energy_and_lethal():
    from main.encoding.turn_preview import compute

    rows = [
        dict(entity_type="player", ref="p", hp=9, max_hp=29, block=0, energy=1),
        dict(entity_type="enemy", ref="foe", content_id="MONSTER.SEAPUNK", hp=10, block=3),
        dict(entity_type="intent", owner_ref="foe", intent="Attack", damage=5, hits=2),
        dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal": 6}),
    ]
    potions = {"FIRE_POTION": {"Damage": 20}, "BLOCK_POTION": {"Block": 12},
               "ENERGY_POTION": {"Energy": 2}, "BLOOD_POTION": {"HealPercent": 20}}
    rows.extend(dict(entity_type="potion", ref=name, owner_ref="p", content_id="POTION."+name, stats=stats)
                for name, stats in potions.items())
    moves = [dict(verb="USE_POTION", source_refs=[name], target_refs=["foe" if name == "FIRE_POTION" else "p"])
             for name in potions]
    now, (fire, guard, energy, blood) = compute({"entities": rows}, moves)
    assert now["end_hp"] == 0
    assert fire["target_killed"]
    assert guard["block_gained"] == 12 and energy["remaining_energy"] == 3
    assert blood["hp_healed"] == 5
    rows.append(dict(entity_type="potion", ref="fairy", owner_ref="p", content_id="POTION.FAIRY_IN_A_BOTTLE"))
    now, (discard,) = compute({"entities": rows}, [dict(verb="DISCARD_POTION", source_refs=["fairy"])])
    assert now["end_hp"] == 8 and "end_hp" not in discard


def test_native_side_boundaries_for_shell_poison_and_multiple_bombs():
    from main.encoding.turn_preview import compute
    rows = [
        dict(entity_type="player", ref="p", hp=11, max_hp=40, block=0),
        dict(entity_type="enemy", ref="m", content_id="MONSTER.SKULKING_COLONY", hp=7, block=3,
             hp_display="InfiniteWithNumbers"),
        dict(entity_type="intent", owner_ref="m", intent="Attack", hits=1, damage=8),
        dict(entity_type="power", owner_ref="m", content_id="POWER.HARDENED_SHELL_POWER", stacks=6, counter=0),
        dict(entity_type="power", owner_ref="m", content_id="POWER.POISON_POWER", stacks=4),
        dict(entity_type="power", owner_ref="p", content_id="POWER.ACCELERANT_POWER", stacks=1),
        dict(entity_type="power", owner_ref="p", content_id="POWER.THE_BOMB_POWER", stacks=1, stats={"Damage": 5}),
        dict(entity_type="card", ref="b", content_id="CARD.BURN", zone="hand", turn_end_in_hand=True, stats={"Damage": 2}),
        dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal": 6}),
    ]
    # Bomb breaks block, shell prevents HP loss until the next side starts. Poison 4+3 is capped at 6.
    assert compute({"entities": rows}, [])[0]["end_hp"] == 1
    rows[1]["hp"] = 6
    assert compute({"entities": rows}, [])[0]["end_hp"] == 15  # Burn, poison victory, then heal.
    rows[3]["counter"] = 4
    rows[1]["hp"] = 3
    rows.append(dict(entity_type="power", owner_ref="p", content_id="POWER.THE_BOMB_POWER", stacks=1, stats={"Damage": 1}))
    assert compute({"entities": rows}, [])[0]["end_hp"] == 17  # Both bomb instances finish before Burn.


def test_hailstorm_tunneler_block_break_and_fairy_between_hits():
    from main.encoding.turn_preview import compute
    rows = [
        dict(entity_type="player", ref="p", hp=4, max_hp=29, block=0),
        dict(entity_type="enemy", ref="m", content_id="MONSTER.TUNNELER", hp=20, block=3),
        dict(entity_type="intent", owner_ref="m", intent="Attack", hits=2, damage=5),
        dict(entity_type="power", owner_ref="m", content_id="POWER.BURROWED_POWER", stacks=1),
        dict(entity_type="power", owner_ref="p", content_id="POWER.HAILSTORM_POWER", stacks=3),
        dict(entity_type="potion", owner_ref="p", content_id="POTION.FAIRY_IN_A_BOTTLE"),
    ]
    assert compute({"entities": rows}, [])[0]["end_hp"] == 3  # Revive to eight after the first hit.
    rows.append(dict(entity_type="orb", content_id="ORB.FROST_ORB", stats={"passive": 2}))
    assert compute({"entities": rows}, [])[0]["end_hp"] == 4  # Hail breaks exactly three block and stuns.


def test_active_stone_calendar_kills_before_a_hand_burn_or_enemy_attack():
    from main.encoding.turn_preview import compute

    calendar = dict(entity_type="relic", owner_ref="p", content_id="RELIC.STONE_CALENDAR",
                    stats={"Damage": 52, "DamageTurn": 7})
    rows = [
        dict(entity_type="player", ref="p", hp=10, max_hp=65, block=0),
        dict(entity_type="enemy", ref="e", content_id="MONSTER.SEAPUNK", hp=51, block=1),
        dict(entity_type="intent", owner_ref="e", intent="Attack", damage=5, hits=1),
        dict(entity_type="card", ref="burn", zone="hand", content_id="CARD.BURN",
             turn_end_in_hand=True, stats={"Damage": 2}), calendar,
    ]
    assert compute({"entities": rows}, [])[0]["end_hp"] is None
    calendar["relic_status"] = "Normal"
    assert compute({"entities": rows}, [])[0]["end_hp"] == 3
    calendar["relic_status"] = "Active"
    assert compute({"entities": rows}, [])[0]["end_hp"] == 10


def test_survivor_discard_keeps_burn_in_hand_until_its_own_candidate_removes_it():
    from main.encoding.turn_preview import compute
    rows = [
        dict(entity_type="player", ref="p", hp=20, block=8, energy=0),
        dict(entity_type="enemy", ref="e", content_id="MONSTER.SEAPUNK", hp=30, block=0),
        dict(entity_type="intent", owner_ref="e", intent="Attack", damage=8, hits=1),
        dict(entity_type="card", ref="played", content_id="CARD.SURVIVOR", zone="play", turn_end_in_hand=False),
        dict(entity_type="card", ref="burn", content_id="CARD.BURN", zone="hand", turn_end_in_hand=True, stats={"Damage": 2}),
        dict(entity_type="card", ref="strike", content_id="CARD.STRIKE_SILENT", zone="hand", turn_end_in_hand=False),
    ]
    context = dict(operation="discard", source="hand", min_total=1, max_total=1, selected_refs=[])
    pub = dict(phase="card_select", entities=rows, selection_context=context)
    bank = [dict(verb="SELECT_ONE", source_refs=[ref]) for ref in ("burn", "strike")]
    bank.append(dict(verb="FINISH_SELECTION", source_refs=[]))
    now, (burn, strike, finish) = compute(pub, bank)
    assert now["end_hp_loss"] == 2
    assert (burn["source_refs"], strike["source_refs"]) == (["burn"], ["strike"]) and "end_hp" not in finish
    context["selected_refs"] = ["burn"]
    buffered, choices = compute(pub, bank)
    assert buffered["end_hp_loss"] == 0 and "end_hp_loss" not in choices[-1]
    # A different discard effect may continue by drawing or playing a card.
    rows[3]["content_id"] = "CARD.CALCULATED_GAMBLE"
    assert compute(pub, bank) == ({}, bank)
    rows[3].update(content_id="CARD.SURVIVOR", zone="hand", cost=1, displayed_block=8)
    rows[0].update(block=0, energy=1)
    play = dict(verb="PLAY_CARD", source_refs=["played"])
    candidate = compute(dict(phase="combat", entities=rows), [play])[1][0]
    assert candidate["pending_discard"] and candidate["block_gained"] == 8
    rows.pop()  # A lone Burn is automatically discarded without opening a choice.
    forced = compute(dict(phase="combat", entities=rows), [play])[1][0]
    assert forced["pending_discard"] is False and forced["block_gained"] == 8


def test_fool_multi_block_and_rod_keep_real_hand_size_and_draw_caps():
    from main.encoding.turn_preview import compute

    rows = [
        dict(ref="player", entity_type="player", hp=18, block=0, energy=2),
        dict(ref="enemy", entity_type="enemy", content_id="MONSTER.TERROR_EEL", hp=57, block=0),
        dict(entity_type="intent", owner_ref="enemy", intent="Attack", damage=7, hits=1, total_damage=7),
        dict(ref="limbs", entity_type="card", zone="hand", content_id="CARD.CHO_LIMBS",
             turn_end_in_hand=False, displayed_block=3, cost=1),
        dict(ref="draw", entity_type="card", zone="hand", content_id="CARD.BACKFLIP",
             turn_end_in_hand=False, displayed_block=4, stats={"Cards": 2}, cost=1),
        dict(ref="deck", entity_type="card", zone="draw_pile", content_id="CARD.STRIKE_FOOL"),
    ]
    _, (limbs, draw) = compute({"entities": rows}, [dict(verb="PLAY_CARD", source_refs=[ref]) for ref in ("limbs", "draw")])
    assert limbs["block_gained"] == 6
    assert (draw["cards_drawn"], draw["remaining_energy"], draw["block_gained"]) == (1, 1, 4)


@pytest.mark.parametrize(("hp", "expected"), [(39, 57), (41, 47), (78, 80)])
def test_public_last_enemy_direct_or_orb_kill_includes_automatic_victory_heals(hp, expected):
    from main.encoding.turn_preview import compute

    rows = [
        dict(entity_type="player", ref="player", hp=hp, max_hp=80, energy=2, block=0),
        dict(entity_type="enemy", ref="enemy", content_id="MONSTER.SEAPUNK", hp=3, block=0),
        dict(entity_type="intent", owner_ref="enemy", intent="Attack", damage=4, hits=2, total_damage=8),
        dict(entity_type="relic", owner_ref="player", content_id="RELIC.BURNING_BLOOD", stats={"Heal": 6}),
        dict(entity_type="relic", owner_ref="player", content_id="RELIC.MEAT_ON_THE_BONE", stats={"HpThreshold": 50, "Heal": 12}),
        dict(entity_type="orb", content_id="ORB.LIGHTNING_ORB", stats={"passive": 3}),
        dict(entity_type="card", ref="strike", zone="hand", content_id="CARD.STRIKE_FOOL", turn_end_in_hand=False, cost=1),
        dict(entity_type="card", ref="burn", zone="hand", content_id="CARD.BURN", turn_end_in_hand=True, stats={"Damage": 2}),
    ]
    card = dict(verb="PLAY_CARD", source_refs=["strike"], public_previews=[
        dict(target_refs=["enemy"], hit_scope="guaranteed", hits=1, damage=5)])
    now, (played,) = compute({"entities": rows}, [card])
    assert now["end_hp"] == expected
    assert now["end_hp_loss"] == hp - expected
    assert now["end_block_before_attacks"] is None
    assert played["target_killed"]
    rows.append(dict(entity_type="relic", owner_ref="player", content_id="RELIC.CHOSEN_CHEESE", stats={"MaxHp": 1}))
    now, (played,) = compute({"entities": rows}, [card])
    assert now["end_hp"] == expected + 1
    # At exactly half HP the max-HP gain moves the player above the new threshold.
    rows[0]["hp"] = 40
    assert compute({"entities": rows}, [card])[0]["end_hp"] == 47


def test_three_round_practice_pool_persists_its_selection_and_second_boss_quota(tmp_path, monkeypatch):
    import json
    from main.learn import practice

    for n in range(1, 5):
        wave = tmp_path / f"round-{n:04d}/runs-000"
        wave.mkdir(parents=True)
        rows = [dict(run_id=f"game-{n}-{i}", fight=i, character="Defect", seed=f"s{n}", act=3, kind="boss",
                     second_boss=i > 0, encounter=("first", "easy", "hard")[i], died=False, public_value=0.,
                     path=f"snapshot-{n}-{i}", public_entry="frame") for i in range(3)]
        (wave / "fights.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        prior = wave.parent / "practice"
        prior.mkdir()
        records = [dict(rows[i], run_id=f"p-{n}-{j}-{i}", died=i==2) for j in range(24) for i in (1,2)]
        (prior / "fights.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    monkeypatch.setattr(practice, "entry_values", lambda model, vocabulary, rows: rows)
    rows, history = practice.recent_entries(tmp_path, 4)
    assert len(rows) == 9 and {r["seed"] for r in rows} == {"s2", "s3", "s4"}
    assert len(history) == 96
    choices = practice.planned_starts(tmp_path, 4, None, None, 100, "same")
    assert len({r["fresh_seed"] for r in choices}) == 100
    assert sum(r["second_boss"] for r in choices) == 10
    assert all(r["encounter"] == "hard" for r in choices if r["second_boss"])
    monkeypatch.setattr(practice, "entry_values", lambda *a: pytest.fail("Resampled an interrupted wave"))
    assert practice.planned_starts(tmp_path, 4, None, None, 100, "same") == choices
    fallback = practice.choose_starts([r for r in rows if not r["second_boss"]], 40, "early")
    assert len(fallback) == 40 and all(r["encounter"] == "first" for r in fallback)


def test_recent_entries_skips_incompatible_ruleset_waves(tmp_path):
    import gzip, json
    from main.learn import practice

    for n, ruleset in [(1, "old-hash"), (2, "old-hash"), (3, "new-hash")]:
        wave = tmp_path / f"round-{n:04d}/runs-000"
        fights_dir = wave / "fights"
        fights_dir.mkdir(parents=True)
        snap = fights_dir / f"Defect-s{n}-001.json.gz"
        with gzip.open(snap, "wt", encoding="utf-8") as stream:
            json.dump({"at": 1, "fight": 1, "save": {"spire_standalone": {"ruleset": ruleset}}}, stream)
        row = dict(run_id=f"game-{n}-1", fight=1, character="Defect", seed=f"s{n}", act=1, kind="monster",
                   second_boss=False, encounter="slime", died=False, public_value=0.,
                   path=str(snap), public_entry="frame")
        (wave / "fights.jsonl").write_text(json.dumps(row) + "\n")
    rows, _ = practice.recent_entries(tmp_path, 3)
    assert {r["seed"] for r in rows} == {"s3"}

    # Once a fourth round shares the new ruleset, both new-ruleset rounds are included.
    wave4 = tmp_path / "round-0004/runs-000"
    (wave4 / "fights").mkdir(parents=True)
    snap4 = wave4 / "fights/Defect-s4-001.json.gz"
    with gzip.open(snap4, "wt", encoding="utf-8") as stream:
        json.dump({"at": 1, "fight": 1, "save": {"spire_standalone": {"ruleset": "new-hash"}}}, stream)
    row4 = dict(run_id="game-4-1", fight=1, character="Defect", seed="s4", act=1, kind="monster",
                second_boss=False, encounter="slime", died=False, public_value=0.,
                path=str(snap4), public_entry="frame")
    (wave4 / "fights.jsonl").write_text(json.dumps(row4) + "\n")
    rows4, _ = practice.recent_entries(tmp_path, 4)
    assert {r["seed"] for r in rows4} == {"s3", "s4"}


def test_equal_entry_values_share_calibration_across_bins():
    from main.learn.practice import calibrate

    rows = [dict(public_value=0.5, died=i < 20) for i in range(40)]
    calibrate(rows)
    assert {row["p_win"] for row in rows} == {.5}


def test_exact_ppo_batch_membership_is_repeatable_and_distinct():
    from main.learn.gae import select_batch

    runs = dict(full=[None] * 27, practice=[None] * 13)
    selected = select_batch(runs, 32, "round")
    assert selected == select_batch(dict(reversed(runs.items())), 32, "round")
    assert len(selected) == 32 and {k for k, _ in selected} == runs.keys()
    with pytest.raises(ValueError, match="distinct"):
        select_batch(runs, 41, "round")


def test_strict_combat_endpoint_and_outside_ledger_at_both_bosses():
    phases = [("map", None), ("combat", 1), ("combat", 1), ("map", None), ("combat", 2)]
    rewards = [0., 0., 0., 0., 1.]
    macros = [dict(phase=phase, act=3, fight=fight, sampled_value=.2, reward=r)
              for (phase, fight), r in zip(phases, rewards, strict=True)]
    assert trajectory(macros, lam=1., fight_targets={1: -.15, 2: .65})[0].target == pytest.approx(1.)
    for practice in (False, True):
        rows = trajectory(macros, fight_targets={1: -.15, 2: .65}, practice=practice)
        assert rows[2].target == pytest.approx(-.15)
        assert rows[1].target == pytest.approx(.2 + .95 * (-.15 - .2))
        assert rows[4].target == pytest.approx(.65)
        assert normalize({"episode": rows})["last_combat_offset"] == {}
        assert rows[2].target == pytest.approx(-.15)
    with pytest.raises(ValueError, match="Non-finite"):
        trajectory(macros, fight_targets={1: float("nan"), 2: .65})


@pytest.mark.parametrize("dense", [False, True])
def test_common_map_replaces_only_resources_and_equal_resources_have_exactly_zero_value(dense):
    from contextlib import ExitStack
    from dataclasses import replace
    from main.env.value_boundaries import entry_map
    from main.learn.combat_targets import FightTargets
    from main.network.config import ModelConfig

    context = dict(floor=9, players=[dict(current_hp=29, potions=["p"], deck=["grown"], state="exit")])
    before = dict(current_hp=30, deck=["seed"])
    record = dict(final=False, died=False, context=context, entry=before)
    assert entry_map(record) == dict(floor=9, players=[dict(current_hp=30, deck=["seed"], state="exit")])
    assert context["players"][0]["potions"] == ["p"]
    from main.tests.journeys import learner
    config = replace(ModelConfig.tiny(), dense_progress_rewards=dense, outside_win_probability=not dense)
    policy = learner(model_config=config)

    class MapReader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def value_map(self, save):
            hp = save["players"][0]["current_hp"]
            return dict(
                contract={},
                public=dict(phase="map", entities=[dict(ref="p", entity_type="player", hp=hp)], relations=[], decoder_bank=[]),
                legal=dict(candidates=[]),
                privileged=[dict(kind="boss", symbol="ENCOUNTER.TEST", order=0, act=3)],
            )

    with ExitStack() as stack:
        scorer = FightTargets(policy.model.eval(), policy.vocabulary, stack, engine_factory=MapReader, workers=2)
        unchanged = dict(final=False, died=False, context=context,
                         entry={k: context["players"][0][k] for k in ("current_hp", "deck", "potions")})
        assert scorer.score(unchanged) == 0.
        assert scorer.engine is None
        entry_val, exit_val = scorer.map_values([
            MapReader().value_map(entry_map(record)),
            MapReader().value_map(context),
        ])
        scored = scorer.score_many([
            unchanged,
            record,
            dict(final=False, died=True, context=context, entry=before),
            dict(final=True, died=False, context=context, entry=before),
            dict(final=True, died=True, context=context, entry=before),
        ])
        assert scored == pytest.approx([
            0.,
            exit_val - entry_val,
            (0. if dense else -1.) - entry_val,
            (3. if dense else 1.) - entry_val,
            (0. if dense else -1.) - entry_val,
        ])
        assert len(scorer.engines) == 2
        assert scored[4] < scored[0] < scored[3]


def _boss_map(save):
    hp = save["players"][0]["current_hp"]
    return dict(contract={}, legal=dict(candidates=[]),
                public=dict(phase="map", entities=[dict(ref="p", entity_type="player", hp=hp)],
                            relations=[], decoder_bank=[]),
                privileged=[dict(kind="boss", symbol="ENCOUNTER.TEST", order=0, act=3)])


def _boundary(entry_hp, exit_hp, *, died=False, final=False):
    context = dict(floor=9, players=[dict(current_hp=exit_hp, deck=["a"], state="exit")])
    return dict(final=final, died=died, context=context, entry=dict(current_hp=entry_hp, deck=["a"]))


def test_fight_values_read_a_parts_saves_before_the_next_part_and_equal_one_batch():
    from contextlib import ExitStack
    import threading
    from main.learn.combat_targets import FightTargets
    from main.tests.journeys import learner

    policy = learner()
    read = threading.Event()

    class MapReader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def value_map(self, save):
            read.set()
            return _boss_map(save)

    first = [_boundary(30, 20), _boundary(30, 30), _boundary(25, 10, died=True)]
    second = [_boundary(40, 5), _boundary(12, 12, final=True), _boundary(33, 31)]

    def parts():
        yield first
        assert read.wait(10), "the first part's saves are read while the next part is still coming"
        yield []
        yield second

    with ExitStack() as stack:
        scorer = FightTargets(policy.model.eval(), policy.vocabulary, stack, engine_factory=MapReader, workers=2)
        scored = scorer.score_parts(parts())
        assert len(scorer.engines) == 2
    with ExitStack() as stack:
        scorer = FightTargets(policy.model.eval(), policy.vocabulary, stack, engine_factory=MapReader, workers=1)
        assert scored == scorer.score_many(first + second)
    assert scored[1] == 0. and len(scored) == 6


def test_engines_started_ahead_are_taken_by_the_first_read_or_closed_with_the_stack():
    from contextlib import ExitStack
    import threading
    from main.learn.combat_targets import FightTargets
    from main.tests.journeys import learner

    policy = learner()
    entered, exited, lock = [], [], threading.Lock()
    broken = []

    class Engine:
        def __enter__(self):
            with lock:
                if broken and len(entered) == broken[0]:
                    broken.clear()
                    raise RuntimeError("engine did not start")
                entered.append(self)
            return self

        def __exit__(self, *_):
            exited.append(self)
            return False

        def value_map(self, save):
            return _boss_map(save)

    def scorer(stack):
        return FightTargets(policy.model.eval(), policy.vocabulary, stack, engine_factory=Engine, workers=3)

    with ExitStack() as stack:
        targets = scorer(stack)
        unchanged = _boundary(30, 30)
        assert targets.score(unchanged) == 0. and not entered
        targets.score_many([unchanged, _boundary(30, 0, died=True), unchanged])
        assert len(entered) == 1
        targets.score(_boundary(30, 20))
        assert len(entered) == 2
        targets.score(_boundary(30, 30, final=True))
        assert len(entered) == 2
    assert sorted(map(id, exited)) == sorted(map(id, entered))

    entered.clear(), exited.clear()
    with ExitStack() as stack:
        targets = scorer(stack)
        targets.start()
        targets.start()
        assert len(targets.score_many([_boundary(30, 20)])) == 1
        assert len(targets.engines) == 3 and len(entered) == 3 and not exited
    assert sorted(map(id, exited)) == sorted(map(id, entered))

    entered.clear(), exited.clear()
    with ExitStack() as stack:
        scorer(stack).start()
    assert len(entered) == 3 and sorted(map(id, exited)) == sorted(map(id, entered))

    entered.clear(), exited.clear()
    broken.append(1)
    with ExitStack() as stack:
        targets = scorer(stack)
        targets.start()
        with pytest.raises(RuntimeError, match="did not start"):
            targets.score_many([_boundary(30, 20)])
        assert not targets.engines
    assert len(entered) == 2 and sorted(map(id, exited)) == sorted(map(id, entered))


def test_price_hands_the_fights_to_the_scorer_shard_by_shard_with_the_same_targets(tmp_path, monkeypatch):
    from main.data.shards import RunShards
    from main.env.rewards import GAE_REWARD_VERSION
    from main.env.value_boundaries import VALUE_TARGET_VERSION
    from main.learn import advantage, gae

    def run(name, exit_hp):
        record = dict(_boundary(40, exit_hp), exit_hp=exit_hp)
        record["entry"]["max_hp"] = 50
        return dict(run_id=name, victory=True, outcome="win", character="Defect", reward_version=GAE_REWARD_VERSION,
                    value_target_version=VALUE_TARGET_VERSION, value_boundaries={"0": record},
                    macros=[dict(phase="combat", act=1, fight=0, reward=0., sampled_value=.25),
                            dict(phase="map", act=1, reward=1., sampled_value=.5)])

    shards = {"one": [run("a", 30), run("b", 12)], "two": [run("c", 40)]}
    monkeypatch.setattr(gae, "DECODE_WORKERS", 1)
    monkeypatch.setattr("main.data.shards.read_index", lambda path: [])
    monkeypatch.setattr(RunShards, "window_names", lambda *args, **kwargs: [["one"], ["two"]])
    monkeypatch.setattr(RunShards, "runs", lambda self, names: iter(shards[names[0]]))

    class Batch:
        def score_many(self, records):
            return [record["exit_hp"] / 100 for record in records]

    class Parts(Batch):
        started, sizes = False, []

        def start(self):
            self.started = True

        def score_parts(self, parts):
            assert self.started
            values = []
            for part in parts:
                self.sizes.append(len(part))
                values += self.score_many(part)
            return values

    priced = {}
    for name, scorer in (("batch", Batch()), ("parts", Parts())):
        directory = tmp_path / name
        directory.mkdir()
        gae._price({"wave": directory}, None, None, scorer)
        priced[name] = advantage.read([directory]), advantage.read_targets(directory), advantage.read_aux(directory)
    assert Parts.sizes == [2, 1]
    assert priced["parts"] == priced["batch"] and len(priced["parts"][1]) == 6


def test_relic_block_checks_and_separate_unblockable_hand_loss():
    from main.encoding.turn_preview import compute

    def relic(name, block, **extra):
        return dict(entity_type="relic", content_id="RELIC." + name, owner_ref="p", stats={"Block": block}, **extra)
    def card(name, **stats):
        return dict(entity_type="card", ref=name, content_id="CARD." + name, zone="hand",
                    turn_end_in_hand=True, stats=stats)
    rows = [dict(entity_type="player", ref="p", hp=40, max_hp=40, block=0, energy=3),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.TERROR_EEL", hp=90, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=10, hits=1),
            relic("ORICHALCUM", 6), relic("FAKE_ORICHALCUM", 3), relic("CLOAK_CLASP", 1),
            relic("RIPPLE_BASIN", 4, relic_status="Active"),
            card("TOXIC", Damage=5), card("WITHER", Damage=3), card("INFECTION", Damage=3),
            card("BAD_LUCK", HpLoss=13), card("BECKON", HpLoss=6)]
    now, _ = compute({"entities": rows}, [])
    assert (now["end_hp"], now["end_block_before_attacks"]) == (18, 7)
    rows[6]["relic_status"] = "Normal"
    assert compute({"entities": rows}, [])[0]["end_hp"] == 14


def test_segment_values_score_actionless_maps_and_require_private_state():
    from contextlib import ExitStack
    from main.learn.combat_targets import FightTargets
    from main.tests.journeys import learner

    agent = learner()
    frame = {"contract": {}, "public": {"phase": "map", "entities": [], "relations": [], "decoder_bank": []},
             "legal": {"candidates": []},
             "privileged": [dict(kind="boss", symbol="ENCOUNTER.TEST", order=0, act=1)]}
    with ExitStack() as stack:
        scorer = FightTargets(agent.model.eval(), agent.vocabulary, stack)
        single, = scorer.map_values([frame])
        assert scorer.map_values([frame, frame]) == pytest.approx([single, single], abs=1e-6)
        with pytest.raises(ValueError, match="privileged map"):
            scorer.map_values([dict(frame, privileged=[])])


def test_price_truncated_segment_requires_map_and_terminal_does_not_bootstrap(tmp_path, monkeypatch):
    from main.data.shards import RunShards
    from main.env.rewards import GAE_REWARD_VERSION
    from main.env.value_boundaries import VALUE_TARGET_VERSION
    from main.learn import gae
    from main.learn.advantage import read_targets

    run = dict(run_id="cut", victory=None, outcome="reached", reward_version=GAE_REWARD_VERSION,
               value_target_version=VALUE_TARGET_VERSION, macros=[dict(phase="map", act=1, reward=0., sampled_value=.25)])
    monkeypatch.setattr("main.data.shards.read_index", lambda path: [])
    monkeypatch.setattr(RunShards, "window_names", lambda *args, **kwargs: [["fixture"]])
    monkeypatch.setattr(RunShards, "runs", lambda self, names: iter([run]))

    class Scorer:
        def map_values(self, frames):
            assert frames == [{"map": 2}]
            return [-.375]

    scorer = Scorer()
    with pytest.raises(ValueError, match="next map"):
        gae._price({"wave": tmp_path}, None, None, scorer)
    run["bootstrap_frame"] = {"map": 2}
    gae._price({"wave": tmp_path}, None, None, scorer)
    assert read_targets(tmp_path)["cut", 0] == -.375
    run.update(victory=False, outcome="loss")
    run["macros"][0]["reward"] = -1
    gae._price({"wave": tmp_path}, None, None, scorer)
    assert read_targets(tmp_path)["cut", 0] == -1


def test_ppo_fit_epoch_splits_batch_by_step_size_and_updates_ema(tmp_path):
    import torch
    from main.learn import gae
    from main.play.groups import WaveWriter
    from main.play.rollout import RolloutRunner, SEGMENTS
    from main.play.sampling import _handed
    from main.tests.journeys import engine, learner

    agent = learner(
        ppo_batch_size=8,
        ppo_step_size=4,
        ppo_epochs=2,
        logical_batch_size=4,
        microbatch_size=2,
        ema_decay=0.5,
        head_lr=1e-3,
        critic_lr=1e-3,
        backbone_lr=1e-3,
    )
    wave = tmp_path / "wave"
    runner = RolloutRunner(
        agent.model,
        agent.vocabulary,
        precision="no",
        version=0,
        ascension=0,
        max_steps=50,
        temperatures=agent.config.temperatures,
        two_chain=True,
        value_boundaries=True,
        iteration=1,
    )
    writer = WaveWriter(wave, resume=False, fight_entries=False)
    try:
        for idx in range(2):
            with engine() as eng:
                run = runner.run(eng, "Defect", f"ppo-step-{idx}", group=f"g{idx}", until_act=4, sample=True, combat_frames=True, packed=True)
            writer.add(_handed(run, SEGMENTS))
    finally:
        writer.close_files()
    gae.price({"wave": wave}, size=8, seed="ppo", model=agent.model, vocabulary=agent.vocabulary)
    ema_before = {k: v.clone() for k, v in agent.model.ema.items()}
    report = gae.fit_epoch(agent, {"wave": wave}, clip=0.2, window_shards=1)
    assert report["distinct_decisions"] == 8
    assert report["optimizer_steps"] == 2
    assert agent.updates == 2
    assert any(not torch.equal(agent.model.ema[k], ema_before[k]) for k in ema_before if ema_before[k].is_floating_point())


def test_late_orb_evoke_uses_public_power_order_and_thunder_hits_same_surviving_foe():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=50, block=0),
            dict(entity_type="enemy", ref="a", hp=11, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="enemy", ref="b", hp=100, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="a", intent="Attack", damage=10, hits=1),
            dict(entity_type="intent", owner_ref="b", intent="Defend"),
            dict(entity_type="orb", content_id="ORB.LIGHTNING_ORB", stats={"passive": 3, "evoke": 8}),
            dict(entity_type="power", owner_ref="p", content_id="POWER.CONSUMING_SHADOW_POWER", stacks=1),
            dict(entity_type="power", owner_ref="p", content_id="POWER.THUNDER_POWER", stacks=3)]
    now, _ = compute(dict(entities=rows), [])
    assert (now["end_hp_min"], now["end_hp_max"], now["end_hp_mean"]) == (10, 20, 15)
    rows[1]["hp"] = 2
    rows.append(dict(entity_type="power", owner_ref="a", content_id="POWER.INTANGIBLE_POWER", stacks=1))
    # Two distinct evoke hits, each capped to one. A passive hit never triggers Thunder.
    assert compute(dict(entities=rows), [])[0]["end_hp_mean"] == 15
    rows[5].update(content_id="ORB.FROST_ORB", stats={"passive": 4, "evoke": 7})
    rows.extend([dict(entity_type="power", owner_ref="p", content_id="POWER.FOCUS_POWER", stacks=2),
                 dict(entity_type="power", owner_ref="p", content_id="POWER.HOTFIX_POWER", stacks=2),
                 dict(entity_type="card", ref="burn", zone="hand", content_id="CARD.BURN", turn_end_in_hand=True,
                      stats={"Damage": 6})])
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 15
    rows[6], rows[-2] = rows[-2], rows[6]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 13


def test_ethereal_exhaust_block_and_juggernaut_can_finish_before_burn():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=30, max_hp=40, block=0),
            dict(entity_type="enemy", ref="e", hp=5, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=15, hits=1),
            dict(entity_type="power", owner_ref="p", content_id="POWER.FEEL_NO_PAIN_POWER", stacks=3),
            dict(entity_type="power", owner_ref="p", content_id="POWER.JUGGERNAUT_POWER", stacks=2),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.CHARONS_ASHES", stats={"Damage": 3}),
            dict(entity_type="card", ref="curse", zone="hand", content_id="CARD.ASCENDERS_BANE",
                 keywords=["Ethereal"], turn_end_in_hand=False),
            dict(entity_type="card", ref="burn", zone="hand", content_id="CARD.BURN", turn_end_in_hand=True,
                 stats={"Damage": 4})]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 30
    rows[1]["hp"] = 6
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 14


def test_hologram_uses_current_hand_until_a_choice_or_forced_retrieval():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=50, block=0, energy=2),
            dict(entity_type="enemy", ref="e", hp=20, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=9, hits=1),
            dict(entity_type="card", ref="h", zone="hand", content_id="CARD.HOLOGRAM", displayed_block=3,
                 cost=1, turn_end_in_hand=False, keywords=["Exhaust"]),
            dict(entity_type="card", ref="b", zone="discard_pile", content_id="CARD.BURN",
                 turn_end_in_hand=True, stats={"Damage": 2}),
            dict(entity_type="card", ref="t", zone="discard_pile", content_id="CARD.TOXIC",
                 turn_end_in_hand=True, stats={"Damage": 5})]
    play = dict(verb="PLAY_CARD", source_refs=["h"])
    _, (multi,) = compute(dict(entities=rows), [play])
    _, (one,) = compute(dict(entities=rows[:-1]), [play])
    assert (multi["block_gained"], multi["cards_drawn"], multi["remaining_energy"], one["block_gained"]) == (3, 0, 1, 3)

    rows[3]["zone"] = "play"
    rows[0].update(energy=1, block=3)
    context = dict(operation="move", source="discard_pile", destination="hand", min_total=1, max_total=1)
    public = dict(entities=rows, phase="card_select", selection_context=context)
    now, actions = compute(public, [dict(verb="SELECT_ONE", source_refs=[ref]) for ref in ("b", "t")])
    assert now["end_hp"] == 14
    assert [a["source_refs"] for a in actions] == [["b"], ["t"]]
    context["selected_refs"] = ["t"]
    now, (finish,) = compute(public, [dict(verb="FINISH_SELECTION")])
    assert now["end_hp"] == 9 and "end_hp" not in finish


def test_retaliation_interrupts_remaining_hits_and_doom_executes_after_enemy_attack():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=40, block=5),
            dict(entity_type="enemy", ref="e", hp=7, block=10, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=6, hits=3),
            dict(entity_type="power", owner_ref="p", content_id="POWER.REFLECT_POWER", stacks=1),
            dict(entity_type="power", owner_ref="p", content_id="POWER.FLAME_BARRIER_POWER", stacks=2),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal":6})]
    # Enemy block clears first. After its first hit 5 reflected damage and 2 flame damage kill it.
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 25
    rows[1]["hp"] = 25
    rows.append(dict(entity_type="power", owner_ref="e", content_id="POWER.DOOM_POWER", stacks=14))
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 13


def test_escape_plan_only_claims_block_when_public_top_types_agree():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, block=0, energy=1),
            dict(entity_type="enemy", ref="e", hp=40, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=9, hits=1),
            dict(entity_type="card", ref="esc", zone="hand", content_id="CARD.ESCAPE_PLAN", displayed_block=3,
                 cost=0, turn_end_in_hand=False, card_type="Skill"),
            dict(entity_type="card", ref="x", zone="draw_pile", content_id="CARD.DEFEND_SILENT", card_type="Skill", turn_end_in_hand=False),
            dict(entity_type="card", ref="y", zone="draw_pile", content_id="CARD.STRIKE_SILENT", card_type="Attack", turn_end_in_hand=False)]
    play = dict(verb="PLAY_CARD", source_refs=["esc"])
    fact = dict(entity_type="known_draw_position", owner_ref="x", min_position=0, max_position=0, known=True)
    def result():
        return compute(dict(entities=rows, memory=[fact] if fact else []), [play])[1][0]
    assert result()["block_gained"] == 3
    rows[-1], rows[-2] = rows[-2], rows[-1]
    assert result()["block_gained"] == 3
    fact["min_position"] = fact["max_position"] = 1
    assert result()["block_gained"] == 0
    fact.clear()
    uncertain = result()
    assert uncertain["block_gained"] is None and uncertain["cards_drawn"] == 1
    for c in rows[-2:]:
        c["zone"] = "discard_pile"
    shuffled = result()
    assert shuffled["block_gained"] is None and shuffled["cards_drawn"] == 1


def test_public_hp_loss_allowance_and_first_self_damage_heal():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=25, block=0),
            dict(entity_type="enemy", ref="e", hp=55, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=9, hits=3),
            dict(entity_type="card", ref="b", zone="hand", content_id="CARD.BURN", turn_end_in_hand=True, stats={"Damage": 2}),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BEATING_REMNANT", remaining=5, stats={"MaxHpLoss": 20}),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.TUNGSTEN_ROD", stats={"HpLossReduction": 1}),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.DEMON_TONGUE", remaining=1),
            dict(entity_type="power", owner_ref="p", content_id="POWER.CRIMSON_MANTLE_POWER", stacks=1, stats={"SelfDamage": 3})]
    def remaining():
        return compute(dict(entities=rows), [])[0]["end_hp"]
    # Burn heals its own 1 HP while spending one point of the allowance. The rod then
    # leaves the last point unspent. Next turn's Crimson Mantle starts with fresh relics.
    assert remaining() == 22
    rows[4], rows[5] = rows[5], rows[4]
    assert remaining() == 21
    rows[6]["remaining"] = 0
    assert remaining() == 20
    rows[5].pop("remaining")
    assert remaining() is None


def test_simpleton_weights_copies_without_replacement_and_stampede_selects_attacks():
    from main.encoding.turn_preview import compute
    block = dict(entity_type="card", content_id="CARD.DEFEND_FOOL", zone="hand", cost=1, card_type="Skill",
                 displayed_block=5, turn_end_in_hand=False)
    power = dict(entity_type="power", owner_ref="p", content_id="POWER.SIMPLETON_POWER", stacks=1)
    rows = [dict(entity_type="player", ref="p", hp=20, block=0), power,
            dict(entity_type="enemy", ref="e", hp=4, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=15, hits=1),
            dict(block, ref="d1"), dict(block, ref="d2"),
            dict(entity_type="card", ref="a", content_id="CARD.STRIKE_FOOL", zone="hand", card_type="Attack",
                 cost=1, turn_end_in_hand=False, target_type="AnyEnemy",
                 public_previews=[dict(target_refs=["e"], hit_scope="guaranteed", damage=6, hits=1)])]
    def state():
        return compute(dict(entities=rows), [])[0]
    assert (state()["end_hp_min"], state()["end_hp_max"], state()["end_hp_mean"]) == pytest.approx((10, 20, 40 / 3))
    power["stacks"] = 2
    assert state()["end_hp_mean"] == pytest.approx(55 / 3)
    power.update(content_id="POWER.STAMPEDE_POWER", stacks=1)
    assert state()["end_hp"] == 20


def test_one_invincible_uses_public_top_and_other_cards_position_bounds():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, block=0),
            dict(entity_type="enemy", ref="e", hp=20, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=12, hits=1),
            dict(entity_type="card", ref="i", content_id="CARD.I_AM_INVINCIBLE", zone="draw_pile", displayed_block=10)]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 18
    for name in ("s", "d"):
        rows.append(dict(entity_type="card", ref=name, content_id="CARD.DEFEND_FOOL", zone="draw_pile",
                         min_position=0, max_position=1))
    # The other two cards occupy the top two places in either order.
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 8
    rows.reverse()
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 8


def test_uncertain_invincible_counts_physical_copies_and_rechecks_the_next_position():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=40, block=0),
            dict(entity_type="enemy", ref="e", hp=40, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=25, hits=1)]
    def card(ref, name, **fields):
        return dict(entity_type="card", content_id="CARD."+name, ref=ref, zone="draw_pile", **fields)
    rows.extend([card("i", "I_AM_INVINCIBLE", displayed_block=10, card_type="Skill"),
                 card("a", "DEFEND_FOOL"), card("b", "DEFEND_FOOL")])
    def outcome(memory=()):
        state = compute(dict(entities=rows, memory=memory), [])[0]
        return state["end_hp_min"], state["end_hp_max"], state["end_hp_mean"]
    assert outcome() == pytest.approx((15, 25, 55/3))
    rows[-1] = card("j", "I_AM_INVINCIBLE", displayed_block=13, card_type="Skill")
    assert outcome() == pytest.approx((15, 38, (15*2 + 25 + 28 + 38*2)/6))
    rows.reverse()
    fixed = [dict(entity_type="known_draw_position", known=True, owner_ref="a", position=2)]
    assert outcome(fixed) == (38, 38, 38)
    next(c for c in rows if c.get("ref") == "j").pop("displayed_block")
    assert outcome() == (None, None, None)


def test_extra_turn_resolves_held_burn_player_doom_and_skips_enemy_doom():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=40, block=0),
            dict(entity_type="enemy", ref="e", hp=3, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=9, hits=1),
            dict(entity_type="card", ref="burn", zone="hand", content_id="CARD.BURN", turn_end_in_hand=True, stats={"Damage":2}),
            dict(entity_type="power", owner_ref="e", content_id="POWER.DOOM_POWER", stacks=3),
            dict(entity_type="power", owner_ref="p", content_id="POWER.EXTRA_TURN_POWER", stacks=1),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal":6})]
    def state():
        return compute(dict(entities=rows), [])[0]
    assert (state()["end_hp"], state()["end_block_before_attacks"]) == (18, None)
    rows.append(dict(entity_type="power", owner_ref="p", content_id="POWER.DOOM_POWER", stacks=18))
    assert state()["end_hp"] == 0
    rows.append(dict(entity_type="potion", ref="fairy", content_id="POTION.FAIRY_IN_A_BOTTLE"))
    assert state()["end_hp"] == 12


def test_direct_draw_counts_across_shuffle_without_resolving_invincible():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, block=0, energy=2),
            dict(entity_type="enemy", ref="e", hp=40, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=14, hits=1),
            dict(entity_type="card", ref="f", zone="hand", content_id="CARD.BACKFLIP", cost=1,
                 card_type="Skill", displayed_block=5, stats={"Cards":2}, turn_end_in_hand=False),
            dict(entity_type="card", ref="b", zone="draw_pile", content_id="CARD.BURN",
                 card_type="Status", stats={"Damage":2}, turn_end_in_hand=True),
            dict(entity_type="card", ref="i", zone="discard_pile", content_id="CARD.I_AM_INVINCIBLE",
                 displayed_block=10, card_type="Skill", turn_end_in_hand=False),
            dict(entity_type="card", ref="s", zone="discard_pile", content_id="CARD.STRIKE_REGENT",
                 card_type="Attack", turn_end_in_hand=False)]
    _, (action,) = compute(dict(entities=rows), [dict(verb="PLAY_CARD", source_refs=["f"])])
    assert (action["block_gained"], action["cards_drawn"]) == (5, 2)


def test_adroit_is_an_independent_block_gain_and_old_frames_withhold_missing_amount():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=40, block=0),
            dict(entity_type="enemy", ref="e", hp=4, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=12, hits=1),
            dict(entity_type="power", owner_ref="p", content_id="POWER.JUGGERNAUT_POWER", stacks=2),
            dict(entity_type="card", ref="b", zone="hand", content_id="CARD.DEFEND_FOOL", card_type="Skill",
                 turn_end_in_hand=False, displayed_block=5, enchantment="ENCHANTMENT.ADROIT", enchantment_block=3)]
    def action():
        return compute(dict(entities=rows), [dict(verb="PLAY_CARD", source_refs=["b"])])[1][0]
    assert action()["block_gained"] == 8
    rows[-1]["enchantment_block"] = 0
    assert action()["block_gained"] == 5
    del rows[-1]["enchantment_block"]
    assert action()["block_gained"] is None


def test_swift_draws_only_while_its_public_status_is_normal():
    from main.encoding.turn_preview import compute
    card = dict(entity_type="card", ref="c", zone="hand", content_id="CARD.DEFEND_REGENT", displayed_block=5,
                card_type="Skill", cost=1, enchantment="ENCHANTMENT.SWIFT", enchantment_amount=1, enchantment_status="Normal")
    rows = [dict(entity_type="player", ref="p", hp=20, block=0, energy=2),
            dict(entity_type="enemy", ref="e", hp=40, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=9, hits=1), card,
            dict(entity_type="card", ref="b", zone="draw_pile", content_id="CARD.BURN",
                 card_type="Status", turn_end_in_hand=True, stats={"Damage":2})]
    def outcome():
        _, (action,) = compute(dict(entities=rows), [dict(verb="PLAY_CARD", source_refs=["c"])])
        return action["cards_drawn"], action["block_gained"]
    assert outcome() == (1, 5)
    card["enchantment_status"] = "Disabled"
    assert outcome() == (0, 5)
    del card["enchantment_status"]
    assert outcome() == (None, 5)


@pytest.mark.parametrize("veto", [
    dict(entity_type="power", content_id="POWER.NO_DRAW_POWER", stacks=1),
    dict(entity_type="relic", content_id="RELIC.FIDDLE"),
])
def test_blocked_escape_plan_leaves_invincible_on_top(veto):
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, block=0, energy=1),
            dict(entity_type="enemy", ref="e", hp=40, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=12, hits=1),
            dict(entity_type="card", ref="esc", zone="hand", content_id="CARD.ESCAPE_PLAN", displayed_block=3,
                 cost=0, turn_end_in_hand=False, card_type="Skill"),
            dict(entity_type="card", ref="inv", zone="draw_pile", content_id="CARD.I_AM_INVINCIBLE",
                 displayed_block=10, turn_end_in_hand=False, card_type="Skill"), dict(veto, owner_ref="p")]
    now, (action,) = compute(dict(entities=rows), [dict(verb="PLAY_CARD", source_refs=["esc"])])
    assert now["end_hp"] == 18 and action["block_gained"] == 0
    assert action["cards_drawn"] == 0
    rows.pop()
    play = dict(verb="PLAY_CARD", source_refs=["esc"])
    now, (action,) = compute(dict(entities=rows), [play])
    assert (now["end_hp"], action["block_gained"], action["cards_drawn"]) == (18, 3, 1)
    rows.append(dict(entity_type="card", ref="s", zone="draw_pile", content_id="CARD.STRIKE_SILENT",
                     card_type="Attack", turn_end_in_hand=False))
    memory = [dict(entity_type="known_draw_position", known=True, owner_ref="s", position=0)]
    now, (action,) = compute(dict(entities=rows, memory=memory), [play])
    assert (now["end_hp"], action["block_gained"], action["cards_drawn"]) == (8, 0, 1)


def test_swift_selection_shuffles_after_the_actual_move_and_keeps_the_resolving_card_out():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, block=5, energy=2),
            dict(entity_type="enemy", ref="e", hp=40, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=9, hits=1),
            dict(entity_type="card", ref="s", zone="play", content_id="CARD.SURVIVOR", card_type="Skill",
                 enchantment="ENCHANTMENT.SWIFT", enchantment_status="Normal", enchantment_amount=1),
            dict(entity_type="card", ref="b", zone="hand", content_id="CARD.BURN",
                 card_type="Status", turn_end_in_hand=True, stats={"Damage":2}),
            dict(entity_type="card", ref="d", zone="hand", content_id="CARD.DEFEND_FOOL",
                 card_type="Skill", turn_end_in_hand=False)]
    context = dict(operation="discard", source="hand", min_total=1, max_total=1)
    public = dict(phase="card_select", entities=rows, selection_context=context)
    moves = [dict(verb="SELECT_ONE", source_refs=[r]) for r in ("b", "d")]
    now, options = compute(public, moves)
    assert now["end_hp"] == 14
    assert all("cards_drawn" not in a for a in options)
    context["selected_refs"] = ["b"]
    _, (confirm,) = compute(public, [dict(verb="FINISH_SELECTION")])
    assert confirm["cards_drawn"] == 1
    context.pop("selected_refs")
    rows[3]["content_id"] = "CARD.HOLOGRAM"
    for c in rows[-2:]:
        c["zone"] = "discard_pile"
    context.update(operation="move", source="discard_pile", destination="hand")
    now, options = compute(public, moves)
    assert (now["end_hp_min"], now["end_hp_max"], now["end_hp_mean"]) == (14, 16, 15)
    assert all("cards_drawn" not in a for a in options)
    context["selected_refs"] = ["b"]
    _, (confirm,) = compute(public, [dict(verb="FINISH_SELECTION")])
    assert confirm["cards_drawn"] == 1
    context.pop("selected_refs")
    rows.pop()
    _, (forced,) = compute(public, [dict(verb="FINISH_SELECTION")])
    assert forced["cards_drawn"] == 0


def test_post_play_selection_resumes_only_the_remaining_triggers():
    from main.encoding.turn_preview import compute
    active = dict(entity_type="card", ref="s", zone="play", content_id="CARD.SURVIVOR", card_type="Skill",
                  resolving_post_play=True, remaining_auto_plays=1)
    rows = [dict(entity_type="player", ref="p", hp=20, block=8, energy=0),
            dict(entity_type="enemy", ref="e", hp=4, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=12, hits=1),
            dict(entity_type="power", owner_ref="p", content_id="POWER.SIMPLETON_POWER", stacks=1),
            dict(entity_type="power", owner_ref="p", content_id="POWER.STAMPEDE_POWER", stacks=1), active,
            dict(entity_type="card", ref="b", zone="hand", content_id="CARD.BURN", card_type="Status",
                 keywords=["Unplayable"], turn_end_in_hand=True, stats={"Damage":2}),
            dict(entity_type="card", ref="a", zone="hand", content_id="CARD.STRIKE_FOOL", card_type="Attack",
                 cost=1, target_type="AnyEnemy", public_previews=[dict(target_refs=["e"], hit_scope="guaranteed", damage=6, hits=1)],
                 turn_end_in_hand=False)]
    pub = dict(phase="card_select", entities=rows, selection_context=dict(operation="discard", source="hand", min_total=1, max_total=1))
    moves = [dict(verb="SELECT_ONE", source_refs=[ref]) for ref in ("b", "a")]
    def values():
        values = []
        for choice in moves:
            pub["selection_context"]["selected_refs"] = choice["source_refs"]
            values.append(compute(pub, moves)[0]["end_hp"])
        return values
    assert values() == [20, 14]
    active["remaining_auto_plays"] = 0
    assert values() == [16, 14]
    del active["remaining_auto_plays"]
    assert values() == [None, None]


def test_invincible_draws_its_swift_card_after_leaving_the_top():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, block=0),
            dict(entity_type="enemy", ref="e", hp=40, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=12, hits=1),
            dict(entity_type="card", ref="i", zone="draw_pile", content_id="CARD.I_AM_INVINCIBLE", displayed_block=10,
                 card_type="Skill", turn_end_in_hand=False, enchantment="ENCHANTMENT.SWIFT", enchantment_status="Normal", enchantment_amount=1),
            dict(entity_type="card", ref="b", zone="draw_pile", content_id="CARD.BURN",
                 turn_end_in_hand=True, stats={"Damage":2})]
    memory = [dict(entity_type="known_draw_position", known=True, position=0, owner_ref="i")]
    assert compute(dict(entities=rows, memory=memory), [])[0]["end_hp"] == 16
    rows[-1]["zone"] = "discard_pile"
    assert compute(dict(entities=rows, memory=memory), [])[0]["end_hp"] == 16


def test_only_the_current_state_token_contains_hp_forecasts_for_fresh_and_archived_frames(monkeypatch):
    from main.encoding import turn_preview
    from main.encoding.behavior import ALPHA_GAME
    from main.encoding.representation import observation
    from main.tests.test_encoding import frame, action

    rows = [dict(entity_type="player", ref="p", hp=30, max_hp=40, energy=2, block=0),
            dict(entity_type="enemy", ref="e", hp=20, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=8, hits=1),
            dict(entity_type="card", ref="f", content_id="CARD.BACKFLIP", zone="hand",
                 cost=1, displayed_block=5, stats={"Cards": 2}, turn_end_in_hand=False),
            dict(entity_type="card", ref="b", content_id="CARD.BURN", zone="draw_pile", stats={"Damage":2})]
    bank = [action("end", "END_TURN"), action("play", "PLAY_CARD", ["f"])]
    raw = frame(rows, bank)
    raw["contract"] = {"game_assembly_sha256": ALPHA_GAME}

    def unexpected_draw(*args):
        pytest.fail("A candidate enumerated future draws while forecasting a state with no automatic draw")
    monkeypatch.setattr(turn_preview.PreviewPiles, "draw_options", unexpected_draw)
    for stored in (False, True):
        if stored:
            raw["public"]["decoder_bank"] = [dict(a, **dict.fromkeys(turn_preview.ENDING, 999), cards_drawn=999) for a in bank]
        obs = observation(raw, cleaned=stored, single_stack=True)
        current = {field.name: field.number[0] for field in obs.tokens[0]}
        assert current["end_hp_min"] == current["end_hp_max"] == current["end_hp_mean"] == 22
        for index in obs.action_indices:
            assert set(turn_preview.ENDING).isdisjoint(field.name for field in obs.tokens[index])
        play = {field.name: field.number[0] for field in obs.tokens[obs.action_indices[1]]}
        assert (play["block_gained"], play["cards_drawn"], play["remaining_energy"]) == (5, 1, 1)


def test_three_random_targets_with_the_same_final_hp_have_an_exact_mean():
    from main.encoding.turn_preview import compute

    rows = [dict(entity_type="player", ref="p", hp=14, block=0),
            dict(entity_type="orb", content_id="ORB.LIGHTNING_ORB", stats={"passive": 3})]
    for enemy in ("a", "b", "c"):
        rows.extend([dict(entity_type="enemy", ref=enemy, content_id="MONSTER.TOADPOLE", hp=20, block=0),
                     dict(entity_type="intent", owner_ref=enemy, intent="Defend")])
    now, _ = compute(dict(entities=rows), [])
    assert now["end_hp_min"] == now["end_hp_mean"] == now["end_hp_max"] == 14


def test_group_goop_and_self_buffs_preserve_hits_and_unreviewed_group_debuff_stays_unknown():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, block=4),
            dict(entity_type="enemy", ref="a", position=0, content_id="MONSTER.CORPSE_SLUG", hp=40, block=0),
            dict(entity_type="enemy", ref="b", position=1, content_id="MONSTER.TOADPOLE", hp=40, block=0),
            dict(entity_type="intent", owner_ref="a", intent="Debuff"),
            dict(entity_type="intent", owner_ref="b", intent="Attack", damage=5, hits=2)]
    end = dict(verb="END_TURN")
    state, actions = compute(dict(entities=rows), [end])
    assert state["end_hp"] == 14 and actions == [end]
    rows[1]["content_id"] = "MONSTER.TOADPOLE"
    rows[3]["intent"] = "Buff"
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 14
    rows[1]["content_id"] = "MONSTER.TERROR_EEL"
    rows[3]["intent"] = "DebuffStrong"
    assert compute(dict(entities=rows), [])[0]["end_hp"] is None


def test_loop_runs_after_enemy_hits_and_gold_plated_cables_only_repeat_the_end_passive():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=40, block=0),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.SEAPUNK", hp=9, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=7, hits=1),
            dict(entity_type="orb", position=0, content_id="ORB.LIGHTNING_ORB", stats={"passive":3,"evoke":8}),
            dict(entity_type="power", owner_ref="p", content_id="POWER.LOOP_POWER", stacks=1),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal":6}),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.GOLD_PLATED_CABLES")]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 19
    rows[1]["hp"] += 1
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 13
    # Changing the foe's block during its move can change whether the late kill heals.
    rows[2]["intent"] = "Defend"
    assert compute(dict(entities=rows), [])[0]["end_hp"] is None


def test_lightning_rod_evokes_the_front_orb_before_loop_reads_the_new_front():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=40, block=0),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.TOADPOLE", hp=10, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=7, hits=1),
            dict(entity_type="orb_slots", capacity=2),
            dict(entity_type="orb", position=1, content_id="ORB.FROST_ORB", stats={"passive":2,"evoke":5}),
            dict(entity_type="orb", position=0, content_id="ORB.LIGHTNING_ORB", stats={"passive":3,"evoke":8}),
            dict(entity_type="power", owner_ref="p", content_id="POWER.LIGHTNING_ROD_POWER", stacks=2),
            dict(entity_type="power", owner_ref="p", content_id="POWER.LOOP_POWER", stacks=1),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal":6})]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 21
    rows[3]["capacity"] = 3  # A free slot channels without evoking the lightning.
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 15
    del rows[3]["capacity"]
    assert compute(dict(entities=rows), [])[0]["end_hp"] is None


def test_consuming_shadow_uses_a_fresh_orb_queue_for_each_public_draw_branch():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, block=0),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.TOADPOLE", hp=30, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=15, hits=1),
            dict(entity_type="power", owner_ref="p", content_id="POWER.CONSUMING_SHADOW_POWER", stacks=1),
            dict(entity_type="orb", content_id="ORB.FROST_ORB", stats={"passive":2,"evoke":5}),
            dict(entity_type="card", ref="i", zone="draw_pile", content_id="CARD.I_AM_INVINCIBLE",
                 displayed_block=4, turn_end_in_hand=False),
            dict(entity_type="card", ref="s", zone="draw_pile", content_id="CARD.STRIKE_REGENT", turn_end_in_hand=False)]
    for order in (rows, list(reversed(rows))):
        state, _ = compute(dict(entities=order), [])
        assert (state["end_hp_min"], state["end_hp_max"], state["end_hp_mean"]) == (12, 16, 14)


def test_infested_foe_needs_reinforcements_only_if_a_reachable_branch_kills_it():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, block=0),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.PHROG_PARASITE", hp=4, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=4, hits=4),
            dict(entity_type="power", owner_ref="e", content_id="POWER.INFESTED_POWER", stacks=4),
            dict(entity_type="orb", content_id="ORB.LIGHTNING_ORB", stats={"passive":3})]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 4
    rows[1]["hp"] = 3
    assert compute(dict(entities=rows), [])[0]["end_hp"] is None


def test_paper_cuts_updates_max_hp_per_unblocked_hit_before_victory_healing():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=20, block=1),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.SCROLL_OF_BITING", hp=3, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", hits=3, damage=1),
            dict(entity_type="power", owner_ref="e", content_id="POWER.PAPER_CUTS_POWER", stacks=3),
            dict(entity_type="power", owner_ref="p", content_id="POWER.FLAME_BARRIER_POWER", stacks=1),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal":6})]
    # Two penetrating attacks reduce the cap from 20 to 14 before the victory heal.
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 14
    rows[0]["block"] = 3
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 20


def test_gambit_consumes_one_fairy_then_continues_the_multiattack():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=33, max_hp=40, block=4),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.SEAPUNK", hp=40, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", hits=3, damage=4),
            dict(entity_type="power", owner_ref="p", content_id="POWER.THE_GAMBIT_POWER", stacks=1)]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 0
    rows.append(dict(entity_type="potion", content_id="POTION.FAIRY_IN_A_BOTTLE"))
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 8


def test_infused_core_and_conditional_chip_respect_the_start_of_turn_kill_boundary():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=30, max_hp=40, block=0),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.SEAPUNK", hp=9, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", hits=1, damage=5),
            dict(entity_type="orb", content_id="ORB.LIGHTNING_ORB", stats={"passive":4}),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.INFUSED_CORE", stats={"ExtraDamage":1}),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.EMOTION_CHIP"),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal":6})]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 25
    rows[1]["hp"] = 8
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 31
    rows[0]["block"] = 5
    assert compute(dict(entities=rows), [])[0]["end_hp"] is None
    rows[0]["lost_hp_this_turn"] = True
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 36
    rows[0]["block"] = 0
    rows[5] = dict(entity_type="power", owner_ref="p", content_id="POWER.LOOP_POWER", stacks=1)
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 31


def test_sandpit_swallows_after_poison_and_before_hits_even_with_a_fairy():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=30, block=20),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.THE_INSATIABLE", hp=10, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=4, hits=1),
            dict(entity_type="power", owner_ref="e", content_id="POWER.SANDPIT_POWER", stacks=1),
            dict(entity_type="potion", content_id="POTION.FAIRY_IN_A_BOTTLE")]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 0
    extra_turn = dict(entity_type="power", owner_ref="p", content_id="POWER.EXTRA_TURN_POWER", stacks=1)
    assert compute(dict(entities=[*rows, extra_turn]), [])[0]["end_hp"] == 20
    rows.append(dict(entity_type="power", owner_ref="e", content_id="POWER.POISON_POWER", stacks=10))
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 20


def test_next_turn_block_can_trigger_a_victory_heal_after_taking_damage():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=30, block=0),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.SEAPUNK", hp=3, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=7, hits=1),
            dict(entity_type="power", owner_ref="p", content_id="POWER.JUGGERNAUT_POWER", stacks=3),
            dict(entity_type="power", owner_ref="p", content_id="POWER.BLOCK_NEXT_TURN_POWER", stacks=2),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal":6})]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 19


def test_knowledge_curse_stops_after_hand_and_poison_before_enemy_doom_and_next_turn():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=20, max_hp=40, block=0),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.KNOWLEDGE_DEMON", hp=8, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Debuff"),
            dict(entity_type="card", ref="b", zone="hand", content_id="CARD.BURN",
                 turn_end_in_hand=True, stats={"Damage":2}),
            dict(entity_type="power", owner_ref="p", content_id="POWER.DISINTEGRATION_POWER", stacks=3),
            dict(entity_type="power", owner_ref="p", content_id="POWER.CRIMSON_MANTLE_POWER",
                 stacks=5, stats={"SelfDamage":1}),
            dict(entity_type="power", owner_ref="e", content_id="POWER.DOOM_POWER", stacks=8),
            dict(entity_type="power", owner_ref="e", content_id="POWER.POISON_POWER", stacks=2),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal":6})]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 15
    rows[7]["stacks"] = 8  # Lethal poison ends combat before the boss can offer the choice.
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 21
    rows.append(dict(entity_type="power", owner_ref="p", content_id="POWER.EXTRA_TURN_POWER", stacks=1))
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 14


def test_handled_shuffle_visits_each_registered_invincible_once():
    from itertools import permutations
    from main.encoding.turn_preview import compute

    rows = [dict(entity_type="player", ref="p", hp=80, block=0),
            dict(entity_type="enemy", ref="e", hp=80, block=0, content_id="MONSTER.TOADPOLE"),
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=60, hits=1),
            dict(entity_type="power", owner_ref="p", stacks=1, content_id="POWER.SIMPLETON_POWER"),
            dict(entity_type="card", ref="f", content_id="CARD.FINESSE", zone="hand", cost=0,
                 card_type="Skill", displayed_block=2, stats={"Cards": 1}, turn_end_in_hand=False)]
    amounts = {"i": 10, "j": 13, "k": 10}
    for ref, amount in amounts.items():
        rows.append(dict(entity_type="card", content_id="CARD.I_AM_INVINCIBLE", ref=ref, zone="discard_pile",
                         card_type="Skill", displayed_block=amount, turn_end_in_hand=False))
    # Independent oracle: fix both orders, draw one with Finesse, run each listener once.
    outcomes = []
    for listeners in permutations(amounts):
        for deck in permutations(amounts):
            draw = list(deck[1:])
            hp = 22
            for listener in listeners:
                if draw and draw[0] == listener:
                    hp += amounts[draw.pop(0)]
            outcomes.append(hp)
    expected = min(outcomes), max(outcomes), sum(outcomes) / len(outcomes)
    for entities in (rows, list(reversed(rows))):
        preview = compute(dict(entities=entities), [])[0]
        assert tuple(preview[k] for k in ("end_hp_min", "end_hp_max", "end_hp_mean")) == pytest.approx(expected)


def test_stock_replacement_cancels_old_attack_and_clears_old_doom():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=30, max_hp=50, block=0, ascension=10),
            dict(entity_type="enemy", ref="e", content_id="MONSTER.AXEBOT", hp=3, block=0),
            dict(entity_type="intent", owner_ref="e", intent="Attack", hits=2, damage=10),
            dict(entity_type="power", owner_ref="e", content_id="POWER.STOCK_POWER", stacks=1),
            dict(entity_type="power", owner_ref="e", content_id="POWER.DOOM_POWER", stacks=150),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal": 6}),
            dict(entity_type="orb", owner_ref="p", position=0, content_id="ORB.LIGHTNING_ORB", stats={"passive": 3})]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 30
    rows.pop()
    rows.append(dict(entity_type="power", owner_ref="p", content_id="POWER.FLAME_BARRIER_POWER", stacks=3))
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 20
    rows.pop()
    rows.append(dict(entity_type="power", owner_ref="e", content_id="POWER.POISON_POWER", stacks=4))
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 30


def test_death_of_queen_finishes_before_her_minion_and_awards_victory_heal():
    from main.encoding.turn_preview import compute
    rows = [dict(entity_type="player", ref="p", hp=40, max_hp=60, block=0),
            dict(entity_type="enemy", ref="a", content_id="MONSTER.TORCH_HEAD_AMALGAM", position=0, hp=80, block=0),
            dict(entity_type="enemy", ref="q", content_id="MONSTER.QUEEN", position=1, hp=4, block=0),
            dict(entity_type="power", owner_ref="a", content_id="POWER.MINION_POWER", stacks=1),
            dict(entity_type="intent", owner_ref="a", intent="Attack", damage=11, hits=1),
            dict(entity_type="intent", owner_ref="q", intent="Buff"),
            dict(entity_type="intent", owner_ref="q", intent="Defend"),
            dict(entity_type="relic", owner_ref="p", content_id="RELIC.BURNING_BLOOD", stats={"Heal": 6})]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 29
    rows.append(dict(entity_type="power", owner_ref="q", content_id="POWER.POISON_POWER", stacks=4))
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 46


def test_only_verified_move_signatures_and_automatic_effects_receive_an_hp_value():
    from main.encoding.turn_preview import compute
    enemy = dict(entity_type="enemy", ref="e", hp=50, block=0, content_id="MONSTER.MAWLER")
    rows = [dict(entity_type="player", ref="p", hp=25, block=0), enemy,
            dict(entity_type="intent", owner_ref="e", intent="Attack", damage=8, hits=1)]
    assert compute(dict(entities=rows), [])[0]["end_hp"] == 17
    rows[-1]["intent"] = "Buff"
    assert compute(dict(entities=rows), [])[0]["end_hp_max"] is None
    rows[-1]["intent"] = "Attack"
    rows.extend([dict(entity_type="power", owner_ref="p", content_id="POWER.STAMPEDE_POWER", stacks=1),
                 dict(entity_type="card", ref="b", zone="hand", content_id="CARD.BASH", card_type="Attack",
                      cost=2, target_type="AnyEnemy", turn_end_in_hand=False),
                 dict(entity_type="card", ref="h", zone="exhaust_pile", content_id="CARD.HOWL_FROM_BEYOND",
                      stats={"Damage": 10})])
    assert compute(dict(entities=rows), [])[0]["end_hp_mean"] is None


def test_enemy_buffer_preserves_slippery_and_shell_budget_until_damage_is_dealt():
    from main.encoding.turn_preview import hit_foe
    state = [6, 2, 1, 3, 0, 0, 1]
    assert hit_foe(state, 2) == 0 and state[6] == 1
    assert hit_foe(state, 5) == 0 and state == [6, 0, 1, 3, 0, 0, 0]
    assert hit_foe(state, 5) == 1 and state[:4] == [5, 0, 0, 2]
    assert hit_foe(state, 5) == 2 and state[:4] == [3, 0, 0, 0]


def test_hand_attack_previews_bind_each_damage_and_hit_count_to_its_enemy_before_a_card_is_playable():
    from main.encoding.behavior import ALPHA_GAME
    from main.encoding.representation import observation
    from main.tests.test_encoding import frame, action

    rows = [dict(entity_type="player", ref="p", hp=30, block=0, energy=0),
            dict(entity_type="enemy", ref="e0", content_id="MONSTER.TOADPOLE", hp=20, block=0),
            dict(entity_type="enemy", ref="e1", content_id="MONSTER.TOADPOLE", hp=20, block=0),
            dict(entity_type="card", ref="c", content_id="CARD.DISMANTLE", zone="hand", cost=1,
                 public_previews=[dict(target_refs=["e0"], damage=6, hits=1, hit_scope="guaranteed"),
                                  dict(target_refs=["e1"], damage=9, hits=2, hit_scope="guaranteed")])]
    raw = frame(rows, [action("end", "END_TURN")])
    raw["contract"] = {"game_assembly_sha256": ALPHA_GAME}
    obs = observation(raw, single_stack=True)
    for target, damage, hits in (("e0", 6, 1), ("e1", 9, 2)):
        owner_nodes = {i for i, j, role in obs.edges if j == obs.refs["c"] and role == "owner"}
        node, = [i for i, j, role in obs.edges if j == obs.refs[target] and role == "target" and i in owner_nodes]
        numbers = {f.name: f.number[0] for f in obs.tokens[node]}
        assert (numbers["damage"], numbers["hits"]) == (damage, hits)


def test_proven_harmless_random_pulses_do_not_spend_the_branch_budget(monkeypatch):
    from main.encoding import turn_preview
    monkeypatch.setattr(turn_preview, "MAX_BRANCHES", 1)
    rows = [dict(entity_type="player", ref="p", hp=30, block=0)]
    for i in range(3):
        ref = str(i)
        rows.extend([dict(entity_type="enemy", ref=ref, content_id="MONSTER.TOADPOLE", hp=50, block=0),
                     dict(entity_type="intent", owner_ref=ref, intent="Attack", hits=1, damage=2),
                     dict(entity_type="orb", owner_ref="p", position=i, content_id="ORB.LIGHTNING_ORB", stats={"passive": 3})])
    assert turn_preview.compute(dict(entities=rows), [])[0]["end_hp"] == 24
    rows[1]["hp"] = 3  # The first pulse can now prevent a real attack.
    assert turn_preview.compute(dict(entities=rows), [])[0]["end_hp_min"] is None


def test_microbatches_flushes_large_short_bucket_before_longer_bucket():
    from types import SimpleNamespace
    from main.data.shards import microbatches
    from main.network.config import TrainConfig

    cfg = TrainConfig(microbatch_size=512, token_budget=163840, pair_budget=41943040)
    short = [SimpleNamespace(_lengths=((48, 8),)) for _ in range(80)]
    long = [SimpleNamespace(_lengths=((200, 16),)) for _ in range(20)]
    parts = microbatches(long + short, cfg)
    assert [len(part) for part in parts] == [80, 20]


def test_fit_epochs_streams_shards_once_and_replays_cached_batches(tmp_path, monkeypatch):
    from main.learn import gae, loader
    from main.play.groups import WaveWriter
    from main.play.rollout import RolloutRunner, SEGMENTS
    from main.play.sampling import _handed
    from main.tests.journeys import engine, learner

    agent = learner(
        ppo_batch_size=8,
        ppo_step_size=4,
        ppo_epochs=2,
        logical_batch_size=4,
        microbatch_size=2,
        ema_decay=0.5,
        head_lr=1e-3,
        critic_lr=1e-3,
        backbone_lr=1e-3,
    )
    wave = tmp_path / "wave"
    runner = RolloutRunner(
        agent.model,
        agent.vocabulary,
        precision="no",
        version=0,
        ascension=0,
        max_steps=50,
        temperatures=agent.config.temperatures,
        two_chain=True,
        value_boundaries=True,
        iteration=1,
    )
    writer = WaveWriter(wave, resume=False, fight_entries=False)
    try:
        for idx in range(2):
            with engine() as eng:
                run = runner.run(eng, "Defect", f"ppo-ep-{idx}", group=f"g{idx}", until_act=4, sample=True, combat_frames=True, packed=True)
            writer.add(_handed(run, SEGMENTS))
    finally:
        writer.close_files()
    gae.price({"wave": wave}, size=8, seed="ppo", model=agent.model, vocabulary=agent.vocabulary)

    stream_calls = 0
    real_stream = loader.stream

    def counting_stream(*args, **kwargs):
        nonlocal stream_calls
        stream_calls += 1
        return real_stream(*args, **kwargs)

    monkeypatch.setattr(loader, "stream", counting_stream)
    reports = gae.fit_epochs(agent, {"wave": wave}, epochs=2, clip=0.2, window_shards=1, seed="ep")
    assert stream_calls == 1
    assert len(reports) == 2
    assert all(r["distinct_decisions"] == 8 and r["optimizer_steps"] == 2 for r in reports)
    assert agent.updates == 4

    # Above MAX_CACHED_EPOCH_DECISIONS, fit_epochs re-streams each epoch instead of pinning shm tensors.
    stream_calls = 0
    monkeypatch.setattr(gae, "MAX_CACHED_EPOCH_DECISIONS", 4)
    reports_restream = gae.fit_epochs(agent, {"wave": wave}, epochs=2, clip=0.2, window_shards=1, seed="ep2")
    assert stream_calls == 2
    assert len(reports_restream) == 2
    assert all(r["distinct_decisions"] == 8 and r["optimizer_steps"] == 2 for r in reports_restream)
    assert agent.updates == 8


def test_phase_critic_cross_attention_and_aux_combat_head():
    import torch
    from main.network.critic import PhaseCritic, pack_private
    from main.network.model import ValueHead

    critic = PhaseCritic(64, lambda w: ValueHead(w, legacy=False), outside_win_probability=True)
    # Zero-initialized residual projection matches private=None at initialization, even with empty rows.
    state = torch.randn(3, 64, requires_grad=True)
    in_combat = torch.tensor([True, False, True])
    frames = [
        {"privileged": [{"kind": "draw", "symbol": "CARD.STRIKE_DEFECT", "order": 0, "act": 0},
                        {"kind": "selected_move", "symbol": "MOVE.TOADPOLE.ATTACK", "order": 0, "act": 0}]},
        {"privileged": []},
        {"privileged": [{"kind": "boss", "symbol": "ENCOUNTER.DONU_DECA", "order": 1, "act": 2}]},
    ]
    priv = pack_private(frames)
    val_none = critic(state, in_combat, None)
    val_priv, aux = critic(state, in_combat, priv, with_aux=True)
    assert torch.allclose(val_none, val_priv, atol=1e-6)
    assert aux.shape == (3, 2)
    assert torch.allclose(aux, torch.zeros_like(aux), atol=1e-6)

    # After non-zero projection weights, gradients flow cleanly to 2-layer Critic tower, aux head, and public sequence without NaNs.
    public = torch.randn(3, 5, 64, requires_grad=True)
    public_valid = torch.tensor([
        [True, True, True, False, False],
        [True, True, False, False, False],
        [True, True, True, True, True],
    ])
    with torch.no_grad():
        critic.projection.weight.fill_(0.05)
        critic.combat.output.weight.fill_(0.05)
        critic.outside.output.weight.fill_(0.05)
    val_priv2, aux2 = critic(state, in_combat, priv, public=public, public_valid=public_valid, with_aux=True)
    loss = (val_priv2 - 0.3).square().mean() + (aux2 - 0.5).square().mean()
    loss.backward()
    assert torch.isfinite(state.grad).all()
    assert torch.isfinite(public.grad).all() and public.grad.abs().sum() > 0
    assert critic.tower[0].q_proj.weight.grad is not None and torch.isfinite(critic.tower[0].q_proj.weight.grad).all()
    assert critic.q_proj.weight.grad is not None and torch.isfinite(critic.q_proj.weight.grad).all()
    assert critic.k_proj.weight.grad is not None and torch.isfinite(critic.k_proj.weight.grad).all()
    assert critic.aux_combat[-1].weight.grad is not None and critic.aux_combat[-1].weight.grad.abs().sum() > 0


def test_phase_critic_told_whether_any_row_is_in_combat_does_not_ask(monkeypatch):
    """`any_combat` from the host replaces `in_combat.any()`, which would make the host wait
    for the device, and changes no value."""
    import torch
    from main.network.critic import PhaseCritic, pack_private
    from main.network.model import ValueHead

    torch.manual_seed(0)
    critic = PhaseCritic(64, lambda w: ValueHead(w, legacy=False), outside_win_probability=True)
    with torch.no_grad():
        critic.projection.weight.fill_(0.05)
        critic.combat.output.weight.fill_(0.05)
        critic.outside.output.weight.fill_(0.05)
    state = torch.randn(3, 64)
    public = torch.randn(3, 5, 64)
    public_valid = torch.arange(5)[None, :] < torch.tensor([3, 2, 5])[:, None]
    priv = pack_private([{"privileged": [{"kind": "draw", "symbol": "CARD.STRIKE_DEFECT", "order": 0, "act": 0}]}] * 3)

    def refused(*args, **kwargs):
        raise AssertionError("asked the device whether a row is in combat")

    for flags in ([False, False, False], [True, False, True], [True, True, True]):
        in_combat = torch.tensor(flags)
        with torch.no_grad():
            expected = critic(state, in_combat, priv, public=public, public_valid=public_valid)
            with monkeypatch.context() as patched:
                patched.setattr(torch.Tensor, "any", refused)
                told = critic(state, in_combat, priv, public=public, public_valid=public_valid, any_combat=any(flags))
        assert torch.equal(told, expected)


def test_multi_layer_readout_weights_and_phase_routing():
    import torch
    from main.network.config import ModelConfig
    from main.network.model import PolicyNetwork

    cfg = ModelConfig(hidden_size=64, num_heads=4, layers=8, ffn_size=128, local_size=32, local_heads=4, local_layers=1)
    model = PolicyNetwork(cfg)
    weights = model.readout_weights()
    assert weights["layers"] == [2, 4, 6, 8]
    assert abs(sum(weights["combat"]) - 1.0) < 1e-3
    assert abs(sum(weights["outside"]) - 1.0) < 1e-3
    assert weights["combat"][-1] > 0.8 and weights["outside"][-1] > 0.8

    # _global_layers returns [2, B, L, D] stacked combat/outside readouts (CUDA-graph compatible).
    h = torch.randn(2, 6, 64, requires_grad=True)
    valid = torch.ones(2, 6, dtype=torch.bool)
    biases = [torch.zeros(2, 4, 6, 6) for _ in range(8)]
    stacked = model._global_layers(h, valid, biases)
    assert stacked.shape == (2, 2, 6, 64)
    (stacked[0].mean() + 2.0 * stacked[1].mean()).backward()
    assert model.combat_readout.grad is not None and model.outside_readout.grad is not None


def test_phase1_practice_sampling_uses_aux_win_probability():
    from main.learn.practice import choose_starts

    rows = [
        {"path": f"/tmp/s{i}", "seed": i, "character": "Defect", "run_id": f"r{i}", "fight": 1,
         "act": 1, "kind": "monster", "encounter": "e", "second_boss": False, "died": i % 2 == 0,
         "public_value": 1.0 + 0.01 * i, "aux_p_win": 0.5 if i == 10 else 0.01}
        for i in range(20)
    ]
    chosen = choose_starts(rows, 200, "phase1-aux-test", dense_mode=True)
    hits_uncertain = sum(r["run_id"] == "r10" for r in chosen)
    # p=0.5 has ~2,500x higher [p(1-p)]^2 weight than p=0.01, so it dominates the 80% weighted share.
    assert hits_uncertain > 100


def test_target_kl_early_stop_and_online_diagnostics(tmp_path):
    from main.learn import gae
    from main.learn.trainer import Learner
    from main.network.config import ModelConfig, TrainConfig
    from main.play.groups import WaveWriter
    from main.play.rollout import RolloutRunner, SEGMENTS
    from main.play.sampling import _handed
    from main.tests.journeys import engine, learner as make_learner

    agent = make_learner(ppo_batch_size=8, ppo_step_size=4, logical_batch_size=4, loader_workers=0)
    runner = RolloutRunner(agent.model, agent.vocabulary, two_chain=True, value_boundaries=True)
    wave = tmp_path / "wave"
    writer = WaveWriter(wave, async_io=True)
    try:
        for idx in range(2):
            with engine() as eng:
                run = runner.run(eng, "Defect", f"kl-ep-{idx}", group=f"g{idx}", until_act=4, sample=True, combat_frames=True, packed=True)
            writer.add(_handed(run, SEGMENTS))
    finally:
        writer.close_files()
    gae.price({"wave": wave}, size=8, seed="kl", model=agent.model, vocabulary=agent.vocabulary)
    # Extremely tiny target_kl forces early stop right after epoch 1.
    reports = gae.fit_epochs(agent, {"wave": wave}, epochs=2, clip=0.2, window_shards=1, seed="kl", target_kl=1e-12)
    assert len(reports) == 1
    assert reports[0]["early_stopped"] is True
    assert "approx_kl" in reports[0] and "online_ev_by_phase" in reports[0] and "readout_weights" in reports[0]


def test_practice_choose_starts_keeps_mid_winrate_bosses_at_high_normal_wr():
    from main.learn.practice import choose_starts

    # 90% easy normal fights (0% death) + 10% hard boss fights (50% death).
    rows = [
        dict(run_id=f"n{i}", fight=1, character="Fool", seed=f"s{i}", act=1, kind="normal",
             second_boss=False, encounter="easy", died=False, public_value=0.9, path=f"p{i}")
        for i in range(180)
    ] + [
        dict(run_id=f"b{i}", fight=15, character="Fool", seed=f"sb{i}", act=3, kind="boss",
             second_boss=False, encounter="boss3", died=(i % 2 == 0), public_value=0.1, path=f"pb{i}")
        for i in range(20)
    ]
    chosen = choose_starts(rows, 100, "boss-retention-test")
    boss_hits = sum(r["kind"] == "boss" for r in chosen)
    assert boss_hits > 60


def test_normalize_centers_advantages_per_character_and_phase():
    def m(phase, fight, reward, value):
        return dict(act=1, phase=phase, fight=fight, reward=reward, sampled_value=value)

    # Strong character underestimated by shared critic (+bias), weak character overestimated (-bias).
    strong_win = trajectory(
        [m("map", None, 0.0, 0.5), m("combat", 0, 0.0, 0.0), m("rewards", None, 1.0, 0.5)],
        fight_targets={0: 0.2},
        character="Defect",
    )
    strong_win2 = trajectory(
        [m("map", None, 0.0, 0.5), m("combat", 0, 0.0, 0.0), m("rewards", None, 1.0, 0.6)],
        fight_targets={0: 0.1},
        character="Defect",
    )
    weak_loss = trajectory(
        [m("map", None, 0.0, 0.5), m("combat", 0, 0.0, 0.0), m("rewards", None, -1.0, 0.5)],
        fight_targets={0: -0.3},
        character="Fool",
    )
    weak_win = trajectory(
        [m("map", None, 0.0, 0.5), m("combat", 0, 0.0, 0.0), m("rewards", None, 0.0, 0.4)],
        fight_targets={0: -0.1},
        character="Fool",
    )
    runs = {"d1": strong_win, "d2": strong_win2, "f1": weak_loss, "f2": weak_win}
    stats = normalize(runs)
    for char in ("Defect", "Fool"):
        for combat in (True, False):
            vals = [r.advantage for rows in runs.values() for r in rows if r.character == char and r.combat == combat]
            assert vals
            assert sum(vals) / len(vals) == pytest.approx(0.0, abs=1e-6)
    for combat in (True, False):
        phase_vals = [r.advantage for rows in runs.values() for r in rows if r.combat == combat]
        assert sum(x * x for x in phase_vals) == pytest.approx(len(phase_vals), rel=1e-5)
    assert set(stats["phases"]["outside"]["character_means"]) == {"Defect", "Fool"}
    assert set(stats["phases"]["combat"]["character_means"]) == {"Defect", "Fool"}


def test_normalize_isolates_practice_from_regular_combat_and_round_seeds_supports_per_char_counts():
    from main.env.seeds import round_seeds

    def m(phase, fight, reward, value):
        return dict(act=1, phase=phase, fight=fight, reward=reward, sampled_value=value)

    reg1 = trajectory([m("combat", 0, 0.0, 0.0)], fight_targets={0: -0.2}, character="Fool", practice=False)
    reg2 = trajectory([m("combat", 0, 0.0, 0.0)], fight_targets={0: 0.0}, character="Fool", practice=False)
    prac = trajectory([m("combat", 0, 0.0, 0.0)], fight_targets={0: 1.0}, character="Fool", practice=True)
    runs = {"r1": reg1, "r2": reg2, "p1": prac}
    normalize(runs)
    reg_adv = [r.advantage for k in ("r1", "r2") for r in runs[k]]
    prac_adv = [r.advantage for r in runs["p1"]]
    assert sum(reg_adv) / len(reg_adv) == pytest.approx(0.0, abs=1e-6)
    assert sum(prac_adv) / len(prac_adv) == pytest.approx(0.0, abs=1e-6)

    batch = round_seeds("weighted-test", 1, {"Ironclad": 2, "Fool": 5}, characters=["Ironclad", "Fool"])
    assert len(batch["Ironclad"]) == 2 and len(batch["Fool"]) == 5
