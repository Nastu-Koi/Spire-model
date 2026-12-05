"""Private native outcomes are encoded independently of the public actor vocabulary."""
from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from main.encoding import behavior
from main.encoding.vocabulary import native_catalog_symbols

KINDS = ("draw", "selected_move", "normal", "elite", "event", "boss", "stun_followup")
# Future intent uses the existing follow-up channel. Ancient events have unique event IDs.
CHANNEL = {"next_roll": "stun_followup", "ancient": "event"}
_KIND_ID = {
    **{k: i + 1 for i, k in enumerate(KINDS)},
    **{alias: KINDS.index(target) + 1 for alias, target in CHANNEL.items()},
}
_EMPTY_PRIVATE = np.empty((0, 4), dtype=np.int64)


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
    n = len(rows)
    if not n:
        return _EMPTY_PRIVATE
    symbols = private_symbols()
    kind_id = _KIND_ID
    out = np.empty((n, 4), dtype=np.int64)
    for i, row in enumerate(rows):
        token = symbols.get(row["symbol"])
        if token is None:
            # Rare unknown runtime name: expand UTF-8 bytes using dynamic list fallback.
            tokens = out[:i].tolist()
            for r in rows[i:]:
                k = kind_id[r["kind"]]
                sym = r["symbol"]
                tok = symbols.get(sym)
                order, act = int(r["order"]) + 1, int(r["act"]) + 1
                if tok is not None:
                    tokens.append((tok, k, order, act))
                else:
                    tokens.append((1, k, order, act))
                    tokens.extend((byte + 2, k, order + j + 1, act) for j, byte in enumerate(sym.encode()))
            return np.asarray(tokens, dtype=np.int64).reshape(-1, 4)
        out[i, 0] = token
        out[i, 1] = kind_id[row["kind"]]
        out[i, 2] = int(row["order"]) + 1
        out[i, 3] = int(row["act"]) + 1
    return out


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


def _attention(q, k, v, valid):
    mask = None if valid is None else valid[:, None, None, :]
    if q.dtype == torch.bfloat16:
        if mask is None:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        # Give empty rows finite scores on every SDPA backend, then zero their
        # read (and its gradient). Private padding can fill an entire row.
        has_keys = mask.any(-1, keepdim=True)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask | ~has_keys, dropout_p=0.0)
        return attn * has_keys
    # Preserve the FP32 checkpoint evaluator's scaling and reduction order.
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if mask is None:
        weights = scores.softmax(-1)
    else:
        weights = scores.masked_fill(~mask, -1e9).softmax(-1) * mask
    return torch.matmul(weights, v)


class _CriticCrossBlock(nn.Module):
    """One layer of the privileged critic tower: private tokens cross-attend to the
    public entity sequence, followed by a pre-norm feed-forward residual block."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.q_norm = nn.RMSNorm(width)
        self.kv_norm = nn.RMSNorm(width)
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.ffn_norm = nn.RMSNorm(width)
        self.ffn_in = nn.Linear(width, width * 2, bias=False)
        self.ffn_out = nn.Linear(width * 2, width, bias=False)

    def forward(self, priv, priv_valid, public, public_valid):
        bsz, seq, width = priv.shape
        pub_len = public.shape[1]
        q = self.q_proj(self.q_norm(priv.float())).view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv_norm(public.float())
        k = self.k_proj(kv).view(bsz, pub_len, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, pub_len, self.heads, self.head_dim).transpose(1, 2)
        attn = _attention(q, k, v, public_valid).transpose(1, 2).reshape(bsz, seq, width)
        priv = (priv + self.out_proj(attn)) * priv_valid.unsqueeze(-1)
        priv = (priv + self.ffn_out(torch.nn.functional.gelu(self.ffn_in(self.ffn_norm(priv.float()))))) * priv_valid.unsqueeze(-1)
        return priv


class PhaseCritic(nn.Module):
    def __init__(self, width, head, *, outside_win_probability, dense_progress_rewards=False):
        super().__init__()
        embed_dim = 128
        self.heads = max(1, min(6, width // 64))
        while width % self.heads:
            self.heads -= 1
        self.head_dim = width // self.heads
        self.symbol = nn.Embedding(len(private_symbols()) + 258, embed_dim, padding_idx=0)
        self.kind = nn.Embedding(len(KINDS) + 1, embed_dim, padding_idx=0)
        # Continuous order & act positional features: [1/sqrt(order), 1/order, 1/act, log1p(order)/4].
        self.pos_proj = nn.Linear(4, embed_dim, bias=False)
        self.priv_in = nn.Linear(embed_dim, width, bias=False)
        # 2-layer privileged critic tower: lets draw pile & upcoming rooms interact with full public sequence.
        self.tower = nn.ModuleList([_CriticCrossBlock(width, self.heads) for _ in range(2)])
        self.q_norm = nn.RMSNorm(width)
        self.k_norm = nn.RMSNorm(width)
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        # Zero-initialized residual projection back to full backbone width (`width`).
        self.projection = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.outside_win_probability = outside_win_probability
        self.dense_progress_rewards = dense_progress_rewards
        self.combat = head(width)
        self.outside = head(width)
        # Training-only auxiliary combat fight-outcome head: predicts [win_logit, hp_delta_frac].
        self.aux_combat = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, max(32, width // 2)),
            nn.GELU(),
            nn.Linear(max(32, width // 2), 2),
        )
        nn.init.zeros_(self.aux_combat[-1].weight)
        nn.init.zeros_(self.aux_combat[-1].bias)
        self._compile_enabled = False
        self.clear_compiled()

    def clear_compiled(self):
        self._compiled_fused = None
        self._compiled_infer_fused = None

    def _apply(self, fn, recurse=True):
        self.clear_compiled()
        return super()._apply(fn, recurse=recurse)

    def _fused(self, state, private=None, public=None, public_valid=None):
        state = state.float()
        if private is None or private.shape[1] == 0:
            return state
        sym, kind, order, act = private.unbind(-1)
        valid = sym != 0
        ord_f = order.clamp_min(1).float()
        act_f = act.clamp_min(1).float()
        pos = torch.stack((torch.rsqrt(ord_f), 1.0 / ord_f, 1.0 / act_f, torch.log1p(ord_f) * 0.25), dim=-1)
        priv = self.priv_in(self.symbol(sym) + self.kind(kind) + self.pos_proj(pos)).float() * valid.unsqueeze(-1)
        pub_seq = state.unsqueeze(1) if public is None else public.float()
        pub_valid = None if public is None else public_valid
        for block in self.tower:
            priv = block(priv, valid, pub_seq, pub_valid)
        kv = self.k_norm(priv.float())
        bsz, seq = sym.shape
        q = self.q_proj(self.q_norm(state)).view(bsz, self.heads, 1, self.head_dim)
        k = self.k_proj(kv).view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        attn = _attention(q, k, v, valid).transpose(1, 2).reshape(bsz, -1)
        return state + self.projection(attn)

    def _read_private(self, state, private, public, public_valid):
        fused = self._fused
        if (self._compile_enabled and private is not None and private.shape[1] and state.is_cuda
                and torch.is_autocast_enabled("cuda")):
            if self.training and torch.is_grad_enabled():
                if self._compiled_fused is None:
                    self._compiled_fused = torch.compile(fused, dynamic=True, fullgraph=True)
                fused = self._compiled_fused
            elif not torch.is_grad_enabled():
                if self._compiled_infer_fused is None:
                    self._compiled_infer_fused = torch.compile(fused, dynamic=True, fullgraph=True)
                fused = self._compiled_infer_fused
        return fused(state, private, public, public_valid)

    def forward(self, state, in_combat=None, private=None, *, public=None, public_valid=None, with_aux=False,
                any_combat=None, outside_state=None):
        """`any_combat`: whether any row is in combat, where the caller knows it on the host;
        None asks the device, which makes the host wait for the pass so far."""
        if in_combat is None:
            raise ValueError("Phase-specific values require a public combat flag")
        with torch.autocast(device_type=state.device.type, enabled=False):
            state = state.float()
            out_state = state if outside_state is None else outside_state.float()
            outside = self.outside(out_state)
            if self.outside_win_probability:
                outside = 2 * torch.sigmoid(outside) - 1
            elif self.dense_progress_rewards:
                outside = torch.nn.functional.softplus(outside)
        if not with_aux:
            if any_combat is None:
                any_combat = bool(in_combat.any())
            if not any_combat:
                return outside
        inputs = self._read_private(state, private, public, public_valid)
        with torch.autocast(device_type=state.device.type, enabled=False):
            values = torch.where(in_combat, self.combat(inputs), outside)
            if with_aux:
                return values, self.aux_combat(inputs)
            return values
