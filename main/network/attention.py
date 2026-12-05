"""Multi-head attention with an additive bias built from sparse typed relations."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


def relation_bias(table, edges, valid):
    """Scatter relation embeddings into a dense attention bias.

    ``edges`` holds rows of (sequence, query, key, relation bucket); ``table``
    maps a bucket to one scalar per head. Several relations between the same
    pair add up, unrelated pairs receive no bias, and padded keys are excluded.
    The result is [sequences, heads, tokens, tokens].
    """
    sequences, tokens = valid.shape
    flat = table.weight.new_zeros((sequences * tokens * tokens, table.embedding_dim))
    if edges.numel():
        sequence, query, key, role = edges.unbind(-1)
        flat = flat.index_add(
            0, (sequence * tokens + query) * tokens + key, table(role)
        )
    bias = flat.view(sequences, tokens, tokens, -1).permute(0, 3, 1, 2)
    return bias.masked_fill(~valid[:, None, None, :], -float("inf"))


# Elements of bias (pairs x heads x layers) one scatter of `relation_biases` builds at
# most: a quarter of a gigabyte in FP32. A sampling pass (a few thousand pairs) gets
# every layer's bias from one scatter; a training microbatch at its pair budget
# (tens of millions of pairs) goes layer by layer, as `relation_bias` would.
BIAS_ELEMENTS = 1 << 26


def relation_biases(
    tables,
    edges,
    valid,
    *,
    dtype=None,
    sdpa_dtype=None,
    elements=BIAS_ELEMENTS,
    allowed=None,
    out=None,
    summary_links=None,
    weight_cat=None,
):
    """The biases of several layers' tables at once, equal in value to `relation_bias`
    of each: the tables are looked up side by side, so that a pass makes a few
    scatters and fills instead of one of each per layer. Returns a list, one
    [sequences, heads, tokens, tokens] bias per table.

    With `dtype` (the attention's, under autocast) the dense bias is built in that
    dtype from the start, sparing a pass that converts it: a pair with one relation
    gets the same rounded value, one with several has their sum rounded in that dtype
    rather than in FP32, within one unit of its last place.

    `sdpa_dtype` converts the completed chunk to the attention dtype and aligns
    its row strides for CUDA SDPA, preserving the accumulation precision above.

    `allowed` ([sequences, tokens, tokens]) replaces the mask of padded keys: the pairs
    that may attend, every other one −inf (several decisions packed in one sequence,
    `model.pack_rows`). `out` ([tables, sequences, heads, tokens, tokens]) is the buffer to
    build in, whatever it held. `summary_links` carries the flat cells linking
    summaries and their owners, direction indices, and per-layer direction weights.
    These cells are disjoint from the original token relations."""
    sequences, tokens = valid.shape
    pairs = sequences * tokens * tokens
    heads = tables[0].embedding_dim
    chunk = max(1, min(len(tables), elements // max(pairs * heads, 1)))
    if edges.numel():
        sequence, query, key, role = edges.unbind(-1)
        # Scattered straight into the [layer, sequence, head, query, key] layout the
        # layers read, so that no pass over the dense bias is spent rearranging it:
        # an edge's cell in every (layer, head) plane.
        cells = (sequence * heads * tokens + query) * tokens + key
    if summary_links is not None:
        link_pairs, directions, link_weights = summary_links
        pair_width = tokens * tokens
        link_cells = (
            link_pairs // pair_width * heads * pair_width + link_pairs % pair_width
        )
    if edges.numel() or summary_links is not None:
        planes = torch.arange(heads, device=valid.device) * tokens * tokens
    biases = []
    excluded = (
        ~valid[None, :, None, None, :] if allowed is None else ~allowed[None, :, None]
    )
    for start in range(0, len(tables), chunk):
        part = tables[start : start + chunk]
        if weight_cat is not None and start == 0 and len(part) == len(tables):
            weight = weight_cat
        else:
            weight = (
                torch.cat([table.weight for table in part], dim=1)
                if len(part) > 1
                else part[0].weight
            )
        if out is None:
            bias = weight.new_zeros(
                (len(part), sequences, heads, tokens, tokens),
                dtype=dtype or weight.dtype,
            )
        else:
            bias = out[start : start + len(part)].zero_()
        if edges.numel() or summary_links is not None:
            layers = (
                torch.arange(len(part), device=valid.device)
                * sequences
                * heads
                * tokens
                * tokens
            )
        if edges.numel():
            targets = (
                cells[:, None, None] + layers[None, :, None] + planes[None, None, :]
            )
            values = F.embedding(role, weight, padding_idx=0).to(bias.dtype)
            # In place into the fresh buffer: one pass over the dense bias fewer.
            bias.view(-1).index_add_(0, targets.reshape(-1), values.reshape(-1))
        if summary_links is not None:
            targets = (
                link_cells[:, None, None] + layers[None, :, None] + planes[None, None, :]
            )
            values = (
                link_weights[start : start + len(part)]
                .index_select(1, directions)
                .transpose(0, 1)
            )
            bias.view(-1).index_add_(
                0, targets.reshape(-1), values.to(bias.dtype).reshape(-1)
            )
        bias = bias.masked_fill_(excluded, -float("inf"))
        if sdpa_dtype is not None:
            # Round after all relations have been summed. Give SDPA aligned row
            # strides even for odd sequence lengths, without adding visible keys.
            aligned = (tokens + 7) // 8 * 8
            packed = bias.new_empty((*bias.shape[:-1], aligned), dtype=sdpa_dtype)
            bias = packed[..., :tokens].copy_(bias)
        biases.extend(bias.unbind(0))
    return biases


class FlexBias:
    """One global layer's relation bias kept sparse (structure version 4): the relation of
    every (sequence, query, key) pair, 0 where there is none, the layer's table, and the
    mask of padded keys. Its value is that of `relation_bias` with the same table."""

    def __init__(self, relations, table, block_mask):
        self.relations, self.table, self.block_mask = relations, table, block_mask


def flex_relation_biases(tables, edges, valid):
    """`relation_biases` kept sparse: one `FlexBias` per table, all sharing the pairs'
    relations and the key mask. A pair holds at most one relation, which the dense sum
    does not need; a batch with more is refused (one wait for the device per pass: a
    device-side assert would leave the device unusable)."""
    sequences, tokens = valid.shape
    relations = torch.zeros(
        sequences * tokens * tokens, dtype=torch.int32, device=valid.device
    )
    if edges.numel():
        sequence, query, key, role = edges.unbind(-1)
        cells = (sequence * tokens + query) * tokens + key
        counts = torch.zeros_like(relations).index_add_(
            0, cells, torch.ones_like(cells, dtype=torch.int32)
        )
        if int(counts.max()) > 1:
            raise ValueError("A pair of tokens holds more than one relation")
        del counts
        relations[cells] = role.to(torch.int32)
    relations = relations.view(sequences, tokens, tokens)
    lengths = valid.sum(1)

    def key_valid(b, h, q_idx, kv_idx):
        return kv_idx < lengths[b]

    block_mask = create_block_mask(
        key_valid, sequences, None, tokens, tokens, device=valid.device
    )
    return [FlexBias(relations, table, block_mask) for table in tables]


_compiled_flex = None


def _flex(*args, **kwargs):
    """flex attention compiled once, on first use: uncompiled it materializes the scores."""
    global _compiled_flex
    if _compiled_flex is None:
        _compiled_flex = torch.compile(flex_attention, dynamic=False)
    return _compiled_flex(*args, **kwargs)


def _flex_attention(q, k, v, bias):
    rows, heads = q.shape[0], q.shape[1]
    weight = bias.table.weight
    # Row 0 (no relation) is a constant zero, as `padding_idx` keeps it on the dense path:
    # read from the weight, it would take the gradient of every unrelated pair.
    # A copy per sequence, in FP32: the backward adds each score's gradient into the
    # table atomically, and one shared copy of a few hundred cells makes it hundreds of
    # times slower (trial 29); a BF16 copy would sum those gradients in BF16.
    table = torch.cat([weight.new_zeros(1, weight.shape[1]), weight[1:]]).float()
    spread = table.unsqueeze(0).expand(rows, -1, -1).contiguous()
    relations = bias.relations

    def score_mod(score, b, h, q_idx, kv_idx):
        return score + spread[b, relations[b, q_idx, kv_idx], h]

    return _flex(q, k, v, score_mod=score_mod, block_mask=bias.block_mask)


class Attention(nn.Module):
    def __init__(self, width, heads, *, backend="sdpa"):
        super().__init__()
        if width % heads:
            raise ValueError("Attention width must divide evenly across heads")
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        # Normalizing queries and keys per head bounds the attention logits, so a
        # high learning rate cannot drive them to saturation as the model widens.
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.output = nn.Linear(width, width, bias=False)
        self.backend = backend

    def forward(self, x, valid, bias):
        """Attention over [sequences, tokens, width]; padding zeroed by `valid`."""
        batch_size, tokens, width = x.shape
        qkv = (
            self.qkv(x)
            .view(batch_size, tokens, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        if (qkv.is_cuda and qkv.dtype == torch.bfloat16 and torch.is_autocast_enabled("cuda")
                and not torch.is_grad_enabled()):
            # RMSNorm under CUDA autocast reads contiguous FP32 rows. Convert
            # and reorder Q and K together, leaving V in its projected layout.
            q, k = qkv[:2].to(torch.float32, memory_format=torch.contiguous_format).unbind(0)
            v = qkv[2]
        else:
            q, k, v = qkv.unbind(0)
        # Under autocast the norm may return float32; SDPA wants q, k and v alike.
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        out = self._attend(q, k, v, bias, x.device.type)
        out = out.transpose(1, 2).reshape(batch_size, tokens, width)
        return self.output(out) * valid.unsqueeze(-1)

    def _attend(self, q, k, v, bias, device_type):
        if isinstance(bias, FlexBias):
            return _flex_attention(q, k, v, bias)
        if self.backend == "reference":
            exact = torch.promote_types(q.dtype, torch.float32)
            with torch.autocast(device_type=device_type, enabled=False):
                scores = (
                    q.to(exact)
                    @ k.to(exact).transpose(-1, -2)
                    / math.sqrt(self.head_dim)
                )
                return ((scores + bias.to(exact)).softmax(-1) @ v.to(exact)).to(v.dtype)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias.to(q.dtype), dropout_p=0.0
        )
