"""Process interface to the independent Rust combat kernel."""
import json
from pathlib import Path
import subprocess


try:
    import orjson
except ImportError:
    def _encode(value):
        return json.dumps(value, separators=(",", ":")).encode()
    _decode = json.loads
else:
    _encode = orjson.dumps
    _decode = orjson.loads


class CombatEngine:
    def __init__(self, binary=None):
        path = binary or Path(__file__).resolve().parents[1] / "target/release/spire-simulator"
        self.process = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def request(self, cmd, **args):
        self.process.stdin.write(_encode(dict(cmd=cmd, **args)) + b"\n")
        self.process.stdin.flush()
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError(f"Simulator exited ({self.process.poll()})")
        result = _decode(response)
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def close(self):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class CampaignEngine(CombatEngine):
    """Independent six-character campaign under native differential testing."""

    def __init__(self, binary=None):
        super().__init__(binary or Path(__file__).resolve().parents[1] / "target/campaign/release/spire-campaign")

    def _card_profile(self):
        if not hasattr(self, "_game_profile"):
            self._game_profile = (self.request("info")["game"],
                                  "acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205")
        return self._game_profile

    def public_deck(self):
        """Construct the permanent deck entities and original-instance reference table."""
        from .public_cards import deck
        return deck(self.request("deck_instances"), *self._card_profile())

    def public_combat_piles(self, deck_size=None, hand_bindings=None):
        """Describe the five live combat piles and map arena UIDs to observation references."""
        from .public_cards import combat_piles
        piles = self.request("combat_pile_instances")
        if not piles:
            return {"entities": [], "uid_refs": {}}
        if deck_size is None:
            deck_size = len(self.request("deck_instances"))
        if hand_bindings is None:
            hand_bindings = self.request("action_inputs").get("hand", [])
        return combat_piles(piles, deck_size, *self._card_profile(), hand_bindings)


    def public_memory(self, piles=None):
        from .public_memory import memory_view
        snapshot = self.request("public_memory")
        if piles is None and snapshot.get("known_draw"):
            piles = self.public_combat_piles()
        return memory_view(snapshot, (piles or {}).get("uid_refs", {}))
