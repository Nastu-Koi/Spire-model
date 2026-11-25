"""Private native outcomes are encoded independently of the public actor vocabulary."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from main.encoding import behavior
from main.encoding.vocabulary import native_catalog_symbols

KINDS = ("draw", "selected_move", "normal", "elite", "event", "boss", "stun_followup")
# Future intent uses the existing follow-up channel. Ancient events have unique event IDs.
CHANNEL = {"next_roll": "stun_followup", "ancient": "event"}


@lru_cache(maxsize=1)
def private_symbols():
    content = {s.removeprefix("content_id=") for s in native_catalog_symbols() if s.startswith("content_id=")}
    for monster, rule in behavior.catalog(behavior.ALPHA_GAME).items():
        name = monster.removeprefix("MONSTER.")
        content.update(f"MOVE:{name}.{state['id']}" for state in rule["states"] if state["kind"] == "move")
        content.add(f"MOVE:{name}.STUNNED")
    return {symbol: i for i, symbol in enumerate(sorted(content), start=258)}


def encode_private(rows):
    """Encode a single native critic observation before sending it to the collector."""
    symbols = private_symbols()
    tokens = []
    for row in rows:
        kind = KINDS.index(CHANNEL.get(row["kind"], row["kind"])) + 1
        symbol = row["symbol"]
        token = symbols.get(symbol)
        order, act = int(row["order"]) + 1, int(row["act"]) + 1
        if token is not None:
            tokens.append((token, kind, order, act))
        else:
            # Unknown runtime names retain the complete ordered UTF-8 byte sequence.
            tokens.append((1, kind, order, act))
            tokens.extend((byte + 2, kind, order + i + 1, act) for i, byte in enumerate(symbol.encode()))
    return np.asarray(tokens, dtype=np.int64).reshape(-1, 4)


def pad_private(rows):
    """[batch, tokens, (symbol, kind, order+1, act+1)] with zero padding."""
    width = max(map(len, rows), default=0)
    if not width:
        return None
    result = np.zeros((len(rows), width, 4), dtype=np.int64)
    for i, row in enumerate(rows):
        result[i, :len(row)] = row
    return torch.from_numpy(result)


def pack_private(frames):
    return pad_private([encode_private(frame.get("privileged", ())) for frame in frames])


class PhaseCritic(nn.Module):
    def __init__(self, width, head, *, outside_win_probability):
        super().__init__()
        d = 32
        self.symbol = nn.Embedding(len(private_symbols()) + 258, d, padding_idx=0)
        self.kind = nn.Embedding(len(KINDS) + 1, d, padding_idx=0)
        self.projection = nn.Linear(d * len(KINDS), d, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.outside_win_probability = outside_win_probability
        self.combat = head(width + d)
        self.outside = head(width + d)

    def forward(self, state, in_combat=None, private=None):
        with torch.autocast(device_type=state.device.type, enabled=False):
            state = state.float()
            if private is None:
                z = state.new_zeros((state.shape[0], self.projection.out_features))
            else:
                sym, kind, order, act = private.unbind(-1)
                weights = torch.rsqrt(order.clamp_min(1).float()) / act.clamp_min(1)
                tokens = (self.symbol(sym) + self.kind(kind)) * weights.unsqueeze(-1)
                summaries = [((kind == i).unsqueeze(-1) * tokens).sum(1) for i in range(1, len(KINDS) + 1)]
                z = self.projection(torch.cat(summaries, dim=-1))
            inputs = torch.cat((state, z), dim=-1)
            if in_combat is None:
                raise ValueError("Phase-specific values require a public combat flag")
            outside = self.outside(inputs)
            if self.outside_win_probability:
                outside = 2 * torch.sigmoid(outside) - 1
            return torch.where(in_combat, self.combat(inputs), outside)
