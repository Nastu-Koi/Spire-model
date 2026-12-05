"""Read published critic observations for historical, immutable A10 training examples."""
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3

from .protocol import ADAPTER, GAME, DecisionGate, contract


PROFILE = ("native-valuations-v1", GAME, ADAPTER)


def save_key(save):
    encoded = json.dumps(save, ensure_ascii=False, sort_keys=True, separators=(",",":"),
                         allow_nan=False).encode()
    return hashlib.sha256(encoded).digest()


class ValueArchive:
    """Read-only engine_factory for the trainer's FightTargets; no game or simulator process."""
    def __init__(self, path):
        self.connection = sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True,check_same_thread=False)
        try:
            if self.connection.execute("SELECT format, game, adapter FROM profile").fetchall() != [PROFILE]:
                raise ValueError("Unrecognized native valuation archive profile")
        except BaseException:
            self.connection.close()
            raise
        self.gate = DecisionGate()

    def value_map(self, save):
        entry = self.connection.execute("SELECT data FROM frames WHERE key=?", (save_key(save),)).fetchone()
        if entry is None:
            raise KeyError("This save and player-resource combination is absent from the valuation archive")
        view = json.loads(gzip.decompress(entry[0]))
        self.gate.new_episode(initialization="act-resume-v1")
        if view["type"]=="value_map":
            return dict(view,contract=dict(contract(),initialization=self.gate.initialization))
        return self.gate.build(view["public"],view["legal"],[],view["privileged"])

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()
