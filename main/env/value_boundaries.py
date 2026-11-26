"""Native persistent player resources at the boundaries used by the combat critic."""
from main.env.protocol import ProtocolError
from main.env.rewards import DENSE_REWARD_VERSION


VALUE_TARGET_VERSION = "signed-win-resource-difference-v4"
DENSE_VALUE_TARGET_VERSION = "dense-return-resource-difference-v2"
PLAYER_RESOURCES = ("current_hp", "max_hp", "gold", "max_energy", "max_potion_slot_count",
                    "base_orb_slot_count", "potions", "deck", "relics")


def value_target_version(reward_version):
    return DENSE_VALUE_TARGET_VERSION if reward_version == DENSE_REWARD_VERSION else VALUE_TARGET_VERSION


class ValueBoundaries:
    def __init__(self, engine):
        if engine.send({"cmd": "enable_value_boundaries"}).get("type") != "ok":
            raise ProtocolError("Training host cannot record persistent combat resources")
        self.engine, self.open, self.records = engine, None, {}

    def arrive(self, entry):
        self.open = entry

    def finish(self, *, died, final_hp=None):
        if self.open is None:
            return
        entry, self.open = self.open, None
        final = entry["kind"] == "boss" and entry["act"] == 3 and entry["second_boss"]
        native = self.engine.send({"cmd": "fight_value_boundary", "died": bool(died or final)})
        if native.get("type") != "fight_value_boundary":
            raise ProtocolError(f"Missing map valuation boundary: {native.get('message')}")
        player = native["entry_player"]
        end_hp = 0 if died else final_hp if final else native["context"]["players"][0]["current_hp"]
        if end_hp is None:
            raise ProtocolError("Missing confirmed exit HP at the final combat boundary")
        self.records[str(entry["fight"])] = dict(
            final=final,
            died=died,
            exit_hp=end_hp,
            context=native["context"],
            entry={k: player[k] for k in PLAYER_RESOURCES if k in player},
        )


def map_frame(engine, save):
    reply = engine.value_map(save)
    if reply.get("public", {}).get("phase") != "map" or not reply.get("privileged"):
        raise ProtocolError(f"Invalid privileged map valuation frame: {reply.get('message')}")
    return dict(reply, episode_mode="run")


def entry_map(record):
    context = record["context"]
    player, = context["players"]
    return dict(context, players=[{**{k: v for k, v in player.items() if k not in PLAYER_RESOURCES},
                                   **record["entry"]}])
