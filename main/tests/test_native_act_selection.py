"""The acts a run is dealt, against the native engine (`CliEngine.reset`): the game's
deal (`act_selection` "game": each act drawn among its versions by the seed's
`act_selection` stream, as `StartRunLobby.BeginRunLocally` does for a profile that has
unlocked and seen them all), or every act's first version without it."""

import pytest

from main.env.engine import CliEngine

pytestmark = pytest.mark.engine

SEEDS = [f"act-selection-{number}" for number in range(24)]


def first_act(engine, seed, command=None):
    if command is None:
        engine.reset("Defect", seed, 9)
    else:
        engine.close()
        engine._start()
        assert engine.send(command)["type"] != "error"
    return engine.send({"cmd": "get_map"})["context"]["act_name"]


def start(seed, **fields):
    return dict({"cmd": "start_run", "character": "Defect", "seed": seed, "ascension": 9, "lang": "en",
                 "decision_protocol": True}, **fields)


def test_the_games_deal_gives_either_first_act_by_the_seed():
    engine = CliEngine()
    try:
        dealt = {seed: first_act(engine, seed) for seed in SEEDS}
        assert set(dealt.values()) == {"Overgrowth", "Underdocks"}
        assert min(list(dealt.values()).count(act) for act in ("Overgrowth", "Underdocks")) >= 4
        # The same seed, the same act.
        assert all(first_act(engine, seed) == dealt[seed] for seed in SEEDS[:6])
        underdocks = next(seed for seed, act in dealt.items() if act == "Underdocks")
        # Without the field every act is its first version; a list of acts given stands.
        assert first_act(engine, underdocks, start(underdocks)) == "Overgrowth"
        assert first_act(engine, underdocks, start(underdocks, act_selection="game",
                                                   acts=["OVERGROWTH", "HIVE", "GLORY"])) == "Overgrowth"
    finally:
        engine.close()
