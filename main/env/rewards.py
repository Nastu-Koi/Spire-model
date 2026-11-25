"""Versioned rewards for full runs and isolated combat practice."""

from dataclasses import asdict, dataclass, field

from main.env.protocol import ProtocolError

REWARD_VERSION = "outcome-v1"
GAE_REWARD_VERSION = "a10-terminal-outcome-v3"
PROGRESS_REWARD_VERSION = "a10-two-chain-v2"
DENSE_REWARD_VERSION = "a10-dense-progress-v1"
TWO_CHAIN_REWARD_VERSIONS = (GAE_REWARD_VERSION, DENSE_REWARD_VERSION)


def require_reward_version(version):
    if version not in (REWARD_VERSION, *TWO_CHAIN_REWARD_VERSIONS):
        raise ProtocolError(
            f"Reward version mismatch: unsupported version {version!r}. "
            "Collect fresh runs under this reward contract; old runs are not training data."
        )


def terminal_rewards(version):
    """The victory and death endpoints on this reward scale."""
    return (3., 0.) if version == DENSE_REWARD_VERSION else (1., -1.)


@dataclass
class MilestoneLedger:
    version: str = REWARD_VERSION
    encounters: set[str] = field(default_factory=set)
    bosses: set[int] = field(default_factory=set)
    victory_paid: bool = False
    defeat_paid: bool = False
    components: dict[str, float] = field(
        default_factory=lambda: {"victory": 0.0, "defeat": 0.0}
    )
    last_position: tuple[int, int] | None = None
    third_act_first_boss_paid: bool = False

    def __post_init__(self):
        require_reward_version(self.version)

    @property
    def outcome(self):
        """Whether the run was won, once it has ended; None until then."""
        return True if self.victory_paid else False if self.defeat_paid else None

    def _victory(self):
        if self.defeat_paid:
            raise ProtocolError("A lost run cannot be won")
        if self.victory_paid:
            return 0.0
        self.victory_paid = True
        return self._pay("victory", terminal_rewards(self.version)[0])

    def _defeat(self):
        if self.victory_paid:
            raise ProtocolError("A won run cannot be lost")
        if self.defeat_paid:
            return 0.0
        self.defeat_paid = True
        return self._pay("defeat", terminal_rewards(self.version)[1])

    def _pay(self, component, reward):
        self.components[component] = self.components.get(component, 0.) + reward
        return reward

    def _floor(self, position):
        if position is None or self.outcome is not None:
            return 0.
        previous = self.last_position
        if previous is not None and position <= previous:
            return 0.
        self.last_position = position
        # An act reset at floor zero opens the map. Its first room advances to floor one.
        if previous is None or position[1] < 1:
            return 0.
        return self._pay("floor", .02)

    def finish(self, victory):
        """What is still owed when the terminal state says how the run ended. The engine
        confirms every victory with events, but ends some lost runs without one."""
        if victory:
            if not self.victory_paid:
                raise ProtocolError("Terminal victory was not confirmed by the run's events")
            return 0.0
        return self._defeat()

    def apply(self, events, *, position=None):
        dense = self.version == DENSE_REWARD_VERSION
        total = self._floor(position) if dense else 0.
        for event in events:
            kind = event.get("type")
            if kind == "run_completed":
                if event.get("victory") is True:
                    if event.get("act") != 3 or event.get("final_boss_defeated") is not True:
                        raise ProtocolError(
                            "Victory requires confirmation of the third-act boss"
                        )
                    total += self._victory()
                elif event.get("victory") is False:
                    total += self._defeat()
                else:
                    raise ProtocolError("Run completion does not say whether the run was won")
                continue
            if kind != "encounter_completed" or event.get("result") != "victory":
                continue
            encounter, act = event.get("encounter_id"), event.get("act")
            if not isinstance(encounter, str) or not encounter or type(act) is not int or act not in (1, 2, 3):
                raise ProtocolError("Invalid encounter milestone")
            if encounter in self.encounters:
                continue
            self.encounters.add(encounter)
            encounter_kind = event.get("kind")
            if encounter_kind == "boss":
                if event.get("final_in_act") is not True:
                    if dense and act == 3 and not self.third_act_first_boss_paid and self.outcome is None:
                        self.third_act_first_boss_paid = True
                        total += self._pay("boss", .5)
                    continue
                if act in self.bosses:
                    continue
                self.bosses.add(act)
                # The last act's boss falling is the victory, whichever event says so first.
                if act == 3:
                    reward = self._victory()
                else:
                    reward = self._pay("boss", .5) if dense and self.outcome is None else 0.
            elif encounter_kind in {"normal", "event", "elite"}:
                reward = 0.0
            else:
                raise ProtocolError("Unknown encounter kind")
            total += reward
        return total

    def state_dict(self):
        data = asdict(self)
        data["encounters"] = sorted(self.encounters)
        data["bosses"] = sorted(self.bosses)
        if self.version != DENSE_REWARD_VERSION:
            data.pop("last_position")
            data.pop("third_act_first_boss_paid")
        return data

    @classmethod
    def restore(cls, data):
        data = dict(data)
        require_reward_version(data.get("version"))
        if data["version"] != DENSE_REWARD_VERSION:
            # Older outcome-v1 snapshots shared their schema with the progress ledger.
            data.pop("last_position", None)
            data.pop("third_act_first_boss_paid", None)
        elif data.get("last_position") is not None:
            data["last_position"] = tuple(data["last_position"])
        data["encounters"] = set(data["encounters"])
        data["bosses"] = set(data["bosses"])
        return cls(**data)


def practice_reward(records, won):
    if not records:
        raise ValueError("Practice completed without a combat record")
    first, last = records[0], records[-1]
    hp = last["exit_hp"]
    if hp is None or not first["entry_max_hp"]:
        raise ValueError("Practice combat is missing its confirmed exit HP")
    reward = (1. if won else -1.) + (hp - first["entry_hp"]) / first["entry_max_hp"]
    if first["kind"] == "boss":
        if won:
            reward += .5
        elif last["enemy_peak"]:
            reward += .5 * (1. - min(1., last["enemy_hp"] / last["enemy_peak"]))
    return reward
