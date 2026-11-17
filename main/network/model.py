"""Version 6: typed entities, contextual rule reads and a detached value head."""

import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from main.network.attention import Attention, relation_bias, relation_biases
from main.encoding.batch import TableBatch, collate
from main.network.config import ModelConfig
from main.encoding.representation import Observation
from main.env.clock import Laps

NUMERIC_FEATURES = 11


def numeric_features(numbers, frequencies=None):
    value, known, applicable, numeric = (
        numbers[..., 0:1],
        numbers[..., 1:2],
        numbers[..., 2:3],
        numbers[..., 3:4],
    )
    family = numbers[..., 5:6] if numbers.shape[-1] > 5 else torch.zeros_like(value)
    # Exact raw/log channels plus local integer resolution, with linear tails (no clipping).
    return torch.cat(
        [
            value / 100,
            value.sign() * value.abs().log1p(),
            known,
            applicable,
            numeric,
            value / 10,
            torch.relu(value - 1) / 10,
            torch.relu(value - 3) / 10,
            torch.where(family == 2, value, value / 32),
            value.sin() * numeric,
            value.cos() * numeric,
        ],
        dim=-1,
    )


class SwiGLU(nn.Module):
    """SwiGLU feed-forward layer with an explicit intermediate width."""

    def __init__(self, width, intermediate):
        super().__init__()
        self.input = nn.Linear(width, 2 * intermediate, bias=False)
        self.output = nn.Linear(intermediate, width, bias=False)

    def forward(self, x):
        gate, value = self.input(x).chunk(2, dim=-1)
        return self.output(F.silu(gate) * value)


def scale_residual_outputs(blocks):
    """Shrink each block's residual-branch output projections by 1/sqrt(2 * blocks).

    A residual stream summing 2L branches of unit-scale outputs grows like
    sqrt(2L); scaling the branches down at initialization keeps the stream's
    scale, and hence the usable learning rate, independent of depth.
    """
    factor = 1 / math.sqrt(2 * len(blocks))
    with torch.no_grad():
        for block in blocks:
            block.attention.output.weight.mul_(factor)
            block.ffn.output.weight.mul_(factor)


class Block(nn.Module):
    def __init__(self, width, heads, ffn_size, *, backend="sdpa"):
        super().__init__()
        self.norm1 = nn.RMSNorm(width)
        self.attention = Attention(width, heads, backend=backend)
        self.norm2 = nn.RMSNorm(width)
        self.ffn = SwiGLU(width, ffn_size)

    def forward(self, x, valid, bias, slots=None):
        """`x` is [sequences, tokens, width], padding zeroed by `valid`; or, with `slots`,
        only the real tokens ([real tokens, width]), each at its slot of the padded
        [sequences × tokens] layout that attention alone needs (`Attention.forward`)."""
        if slots is not None:
            x = x + self.attention(self.norm1(x), valid, bias, slots)
            return x + self.ffn(self.norm2(x))
        x = x + self.attention(self.norm1(x), valid, bias)
        return (x + self.ffn(self.norm2(x))) * valid.unsqueeze(-1)


class ResidualMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.input = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, x):
        return x + self.output(F.gelu(self.input(self.norm(x))))


class ValueHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.blocks = nn.Sequential(ResidualMLP(width), ResidualMLP(width))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, state):
        return (
            self.output(self.norm(self.blocks(state.detach().float())))
            .squeeze(-1)
            .tanh()
        )


class SharedEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.local_size
        self.symbol = nn.Embedding(config.vocabulary_size, d, padding_idx=0)
        self.field = nn.Embedding(config.field_size, d, padding_idx=0)
        self.numeric = nn.Sequential(
            nn.Linear(d + NUMERIC_FEATURES, d, bias=False),
            nn.GELU(),
            nn.Linear(d, d, bias=False),
        )
        ffn = 8 * math.ceil(d / 3)
        self.field_block = Block(d, config.local_heads, ffn, backend=config.backend)
        self.local_blocks = nn.ModuleList(
            [
                Block(d, config.local_heads, ffn, backend=config.backend)
                for _ in range(config.local_layers)
            ]
        )
        scale_residual_outputs([self.field_block])
        scale_residual_outputs(self.local_blocks)
        self.field_queries = nn.Parameter(torch.randn(2, d) / math.sqrt(d))
        self.field_query = nn.Linear(d, d, bias=False)
        self.field_norm = nn.RMSNorm(d)
        self.field_count = nn.Linear(1, d, bias=False)
        self.fusion = nn.Linear(2 * d, d, bias=False)
        self.program_relation = nn.Embedding(
            config.relation_size, config.local_heads, padding_idx=0
        )
        self.program_binding = nn.Linear(d, d, bias=False)
        self.reference = nn.Linear(d, d, bias=False)
        self.local_norm = nn.RMSNorm(d)
        self.projection = nn.Linear(d, config.hidden_size, bias=False)
        self.rule_projection = nn.Linear(d, config.hidden_size, bias=False)

    def fields(self, packed):
        identity = self.symbol(packed.ids) + self.field(packed.kinds)
        x = identity + self.numeric(
            torch.cat([identity, numeric_features(packed.numbers)], dim=-1)
        )
        valid = packed.mask.bool()
        bias = x.new_zeros((len(x), 1, 1, valid.shape[1])).masked_fill(
            (~valid & valid.any(1, keepdim=True))[:, None, None, :], -float("inf")
        )
        x = self.field_block(x, valid, bias)
        meta = packed.numbers
        stable = meta[..., 4].bool() if meta.shape[-1] > 4 else torch.zeros_like(valid)
        types = meta[..., 6].bool() if meta.shape[-1] > 6 else torch.zeros_like(valid)
        type_state = (identity * types.unsqueeze(-1)).sum(1)
        branches = []
        for i, mask in enumerate((valid & stable, valid & ~stable)):
            query = self.field_queries[i] + self.field_query(type_state)
            logits = (x * query.unsqueeze(1)).sum(-1) / math.sqrt(x.shape[-1])
            logits = logits.masked_fill(~mask, -1e9)
            weights = logits.softmax(-1) * mask
            pooled = (x * weights.unsqueeze(-1)).sum(1)
            pooled = pooled + self.field_count(
                mask.sum(-1, keepdim=True).float().log1p()
            )
            branches.append(self.field_norm(pooled))
        return self.local_norm(self.fusion(torch.cat(branches, dim=-1)))

    _fields = fields

    def program_nodes(self, group, nodes, entities):
        count, length = len(group.lengths), group.length
        x = (
            nodes.new_zeros((count * length, nodes.shape[-1]))
            .index_copy(0, group.nodes, nodes)
            .view(count, length, -1)
        )
        if group.binding_targets.numel():
            added = self.program_binding(
                entities.index_select(0, group.binding_sources)
                + self.field(group.binding_roles)
            )
            x = x.flatten(0, 1).index_add(0, group.binding_targets, added).view_as(x)
        valid = torch.arange(length, device=x.device)[None, :] < group.lengths[:, None]
        bias = relation_bias(self.program_relation, group.edges, valid)
        for block in self.local_blocks:
            x = block(x, valid, bias)
        return x, valid

    def _referenced(self, base, batch):
        if not batch.reference_targets.numel():
            return base
        contributions = self.reference(
            base.index_select(0, batch.reference_sources)
            + self.field(batch.reference_roles)
        )
        return base.index_add(0, batch.reference_targets, contributions)

    @staticmethod
    def summary_counts(fields):
        # Metadata copied into the wire by field_tensors; no vocabulary IDs in this decision.
        return fields.numbers[..., 7].amax(-1).long()

    def encode(self, batch):
        if isinstance(batch, TableBatch):
            if torch.is_grad_enabled():
                raise ValueError("Encoder tables are inference-only")
            table = batch.tables
            if len(batch.new_token_rows):
                table.tokens.index_copy_(
                    0, batch.new_token_rows, self.fields(batch.tokens)
                )
                table.counts.index_copy_(
                    0, batch.new_token_rows, self.summary_counts(batch.tokens)
                )
            entities = table.tokens
            for group in batch.programs:
                x, valid = self.program_nodes(
                    group, self.fields(group.fields), entities
                )
                for i, slot in enumerate(group.slots.tolist()):
                    table.nodes[slot] = (x[i].detach(), valid[i].detach())
            base = entities.index_select(0, batch.token_rows)
            counts = table.counts.index_select(0, batch.token_rows)
            memories = table.nodes
        else:
            base = self.fields(batch.tokens)
            counts = self.summary_counts(batch.tokens)
            if batch.token_index is not None:
                base = base.index_select(0, batch.token_index)
                counts = counts.index_select(0, batch.token_index)
            memories = {}
            for group in batch.programs:
                x, valid = self.program_nodes(group, self.fields(group.fields), base)
                for i, slot in enumerate(group.slots.tolist()):
                    memories[slot] = (x[i], valid[i])
        tokens = self.projection(self.local_norm(self._referenced(base, batch)))
        return tokens, counts, memories

    def forward(self, batch):
        return self.encode(batch)[0]

    from_tables = forward


class EncoderTables:
    def __init__(self, model, token_rows, program_rows):
        self.tokens = torch.zeros(
            (token_rows, model.config.local_size), device=model.device
        )
        self.programs = torch.zeros(
            (program_rows, model.config.local_size), device=model.device
        )
        self.counts = torch.zeros(token_rows, dtype=torch.long, device=model.device)
        self.nodes = {}


class RuleRead(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.norm = nn.RMSNorm(d)
        self.memory_norm = nn.RMSNorm(d)
        self.attention = nn.MultiheadAttention(
            d, config.num_heads, batch_first=True, bias=False
        )
        self.ffn_norm = nn.RMSNorm(d)
        self.ffn = SwiGLU(d, config.ffn_size)

    def forward(self, q, memory, valid):
        # Group equal padded lengths so a frame reads many rules in one attention call.
        normalized = self.memory_norm(memory)
        x = (
            q
            + self.attention(
                self.norm(q),
                normalized,
                normalized,
                key_padding_mask=~valid,
                need_weights=False,
            )[0]
        )
        return x + self.ffn(self.ffn_norm(x))


@dataclass
class Encoded:
    hidden: torch.Tensor
    actions: torch.Tensor
    keys: torch.Tensor
    observation: Observation


@dataclass
class DecisionOutput:
    logits: torch.Tensor

    def distribution(self, temperature=1.0):
        return torch.distributions.Categorical(logits=self.logits.float() / temperature)

    def topk(self, k):
        if k < 1:
            raise ValueError("k must be positive")
        values, indices = torch.topk(
            self.logits, min(k, int(torch.isfinite(self.logits).sum()))
        )
        return indices, values


class PolicyNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.encoder = SharedEncoder(config)
        self.blocks = nn.ModuleList(
            [
                Block(d, config.num_heads, config.ffn_size, backend=config.backend)
                for _ in range(config.layers)
            ]
        )
        scale_residual_outputs(self.blocks)
        self.relation = nn.ModuleList(
            [
                nn.Embedding(config.relation_size, config.num_heads, padding_idx=0)
                for _ in self.blocks
            ]
        )
        self.reader = nn.ModuleList(
            [RuleRead(config) for _ in range(config.reader_layers)]
        )
        self.rule_queries = nn.Parameter(
            torch.randn(config.complex_summaries, d) / math.sqrt(d)
        )
        self.summary_relation = nn.Parameter(
            torch.zeros(config.layers, 2, config.num_heads)
        )
        self.final_norm = nn.RMSNorm(d)
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)
        self.query_norm = nn.RMSNorm(d)
        self.key_norm = nn.RMSNorm(d)
        self.value_head = ValueHead(d)
        self.encoder_calls = 0
        self.decoder_calls = 0

    @property
    def device(self):
        return self.query.weight.device

    def graphed(self, enabled=True):
        # The sequence grows between the two stacks. A single old fixed-layout graph is invalid.
        return self

    def _entities(self, batch):
        with torch.autocast(device_type=self.device.type, enabled=False):
            return self.encoder.encode(batch)[0]

    def hidden(self, batch):
        laps = Laps()
        self.encoder_calls += 1
        with torch.autocast(device_type=self.device.type, enabled=False):
            tokens, counts, memories = self.encoder.encode(batch)
        laps("network_encoder")
        lengths = batch.lengths
        rows = len(lengths)
        pad = max(batch.host_lengths) if batch.host_lengths is not None else batch.pad
        row = torch.repeat_interleave(
            torch.arange(rows, device=tokens.device), lengths, output_size=len(tokens)
        )
        starts = lengths.cumsum(0) - lengths
        positions = torch.arange(len(tokens), device=tokens.device) - starts[row]
        flat = row * pad + positions
        h = (
            tokens.new_zeros((rows * pad, tokens.shape[-1]))
            .index_copy(0, flat, tokens)
            .view(rows, pad, -1)
        )
        valid = torch.arange(pad, device=tokens.device)[None, :] < lengths[:, None]
        laps("network_layout")
        biases = relation_biases(
            list(self.relation[: self.config.pre_layers]), batch.relations, valid
        )
        for block, bias in zip(self.blocks[: self.config.pre_layers], biases):
            h = self._block(block, h, valid, bias)
        # One bounded host transfer per metadata vector, rather than a scalar synchronization per rule.
        host_counts = counts.tolist()
        host_lengths = (
            batch.host_lengths.tolist()
            if batch.host_lengths is not None
            else lengths.tolist()
        )
        host_programs = batch.token_programs.tolist()
        requests = []
        groups = {}
        cursor = 0
        for r, length in enumerate(host_lengths):
            for pos in range(length):
                n = host_counts[cursor + pos]
                if n:
                    program = host_programs[cursor + pos]
                    memory, mask = memories[program]
                    request = (r, pos, n, program)
                    index = len(requests)
                    requests.append(request)
                    groups.setdefault((memory.shape[0], n), []).append(index)
            cursor += length
        summaries = {}
        for (_, n), indices in groups.items():
            r = torch.tensor([requests[i][0] for i in indices], device=h.device)
            pos = torch.tensor([requests[i][1] for i in indices], device=h.device)
            memory = torch.stack([memories[requests[i][3]][0] for i in indices])
            mask = torch.stack([memories[requests[i][3]][1] for i in indices])
            memory = self.encoder.rule_projection(memory)
            q = h[r, pos, None, :] + self.rule_queries[None, :n, :]
            for reader in self.reader:
                q = reader(q, memory, mask)
            summaries.update(zip(indices, q.unbind(0)))
        extras = [[] for _ in range(rows)]
        owners = [[] for _ in range(rows)]
        for index, (r, pos, n, _) in enumerate(requests):
            extras[r].append(summaries[index])
            owners[r].extend([pos] * n)
        extra = max(map(len, owners), default=0)
        summary_cells = []
        owner_cells = []
        if extra:
            newpad = max(
                length + len(owner) for length, owner in zip(host_lengths, owners)
            )
            expanded = []
            for r in range(rows):
                length = host_lengths[r]
                add = (
                    torch.cat(extras[r]) if extras[r] else h.new_zeros((0, h.shape[-1]))
                )
                expanded.append(
                    F.pad(
                        torch.cat([h[r, :length], add], dim=0),
                        (0, 0, 0, newpad - length - len(add)),
                    )
                )
                for j, owner in enumerate(owners[r]):
                    summary_cells.append((r * newpad + length + j) * newpad + owner)
                    owner_cells.append((r * newpad + owner) * newpad + length + j)
            h = torch.stack(expanded)
            newlengths = lengths + torch.tensor(
                [len(x) for x in owners], device=h.device
            )
            valid = torch.arange(newpad, device=h.device)[None, :] < newlengths[:, None]
            cells = torch.tensor(summary_cells + owner_cells, device=h.device)
        biases = relation_biases(
            list(self.relation[self.config.pre_layers :]), batch.relations, valid
        )
        for offset, (block, bias) in enumerate(
            zip(self.blocks[self.config.pre_layers :], biases), self.config.pre_layers
        ):
            if extra:
                values = torch.cat(
                    [
                        self.summary_relation[offset, 0].expand(len(summary_cells), -1),
                        self.summary_relation[offset, 1].expand(len(owner_cells), -1),
                    ]
                )
                added = bias.new_zeros(
                    (rows * h.shape[1] * h.shape[1], self.config.num_heads)
                ).index_add(0, cells, values.to(bias.dtype))
                bias = bias + added.view(
                    rows, h.shape[1], h.shape[1], self.config.num_heads
                ).permute(0, 3, 1, 2)
            h = self._block(block, h, valid, bias)
        result = self.final_norm(h)
        laps("network_layers")
        return result

    def _block(self, block, h, valid, bias):
        if self.config.checkpoint_layers and self.training and torch.is_grad_enabled():
            return checkpoint(block, h, valid, bias, use_reentrant=False)
        return block(h, valid, bias)

    def values(self, prepared):
        # Only the value head belongs to this backward graph.
        with torch.no_grad():
            states = self.hidden(prepared.batch)[prepared.first, 0].detach()
        return self.value_head(states)

    def encode(self, observations, vocabulary, *, pad_to=None):
        if not observations:
            return []
        batch = collate(observations, vocabulary, pad_to).to(self.device)
        hidden = self.hidden(batch)
        actions = self._actions(hidden, batch)
        keys = self._keys(actions)
        result = []
        for b, obs in enumerate(observations):
            count = len(obs.action_indices)
            result.append(
                Encoded(
                    hidden[b, : len(obs.tokens)],
                    actions[b, :count],
                    keys[b, :count],
                    obs,
                )
            )
        return result

    @staticmethod
    def _actions(hidden, batch):
        return hidden.gather(
            1, batch.actions.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        )

    def _heads(self, head, x):
        # The decision heads see a handful of rows whose count varies with the
        # batch; FP32 keeps their output independent of that count.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return head(x.float())

    def _query(self, state):
        return self.query_norm(self._heads(self.query, state))

    def _keys(self, actions):
        return self.key_norm(self._heads(self.key, actions))

    def _score(self, queries, keys, masks):
        with torch.autocast(device_type=queries.device.type, enabled=False):
            logits = torch.bmm(queries.unsqueeze(1), keys.transpose(1, 2)).squeeze(1)
            logits = logits / math.sqrt(self.config.hidden_size)
            return logits.masked_fill(~masks, -float("inf"))

    def decode_batch(self, encoded_list, legal_masks):
        """Score legal actions of independent decisions in one batched head pass."""
        count = len(encoded_list)
        if not count or len(legal_masks) != count:
            raise ValueError("Decoder batch inputs must have the same nonzero length")
        for encoded, mask in zip(encoded_list, legal_masks):
            if mask.dtype != torch.bool or mask.shape != (encoded.actions.shape[0],):
                raise ValueError("Invalid engine mask")
        legal_counts = torch.stack([mask.sum() for mask in legal_masks])
        if bool((legal_counts < 2).any()):
            raise ValueError("Forced actions must bypass every model head")
        self.decoder_calls += count
        state = torch.stack([encoded.hidden[0] for encoded in encoded_list])
        max_actions = max(encoded.actions.shape[0] for encoded in encoded_list)
        keys = torch.stack(
            [
                F.pad(encoded.keys, (0, 0, 0, max_actions - encoded.keys.shape[0]))
                for encoded in encoded_list
            ]
        )
        masks = torch.stack(
            [
                F.pad(mask, (0, max_actions - mask.shape[0]), value=False)
                for mask in legal_masks
            ]
        )
        logits = self._score(self._query(state), keys, masks)
        return [
            DecisionOutput(logits[index, : encoded.actions.shape[0]])
            for index, encoded in enumerate(encoded_list)
        ]

    def _replay_scores(self, prepared):
        batch = prepared.batch
        hidden = self.hidden(batch)
        self.decoder_calls += len(batch.lengths)
        state = hidden[:, 0]
        keys = self._keys(self._actions(hidden, batch))
        return self._score(self._query(state), keys, prepared.masks)

    @staticmethod
    def _tempered(logits, prepared, temperatures):
        if temperatures is None:
            return logits.log_softmax(-1)
        temperatures = torch.as_tensor(
            temperatures, dtype=logits.dtype, device=logits.device
        )
        return (logits / temperatures[prepared.owners].unsqueeze(1)).log_softmax(-1)

    def decision_log_probs(self, prepared, temperatures=None):
        """[decisions, slots] log-probabilities of every decision of a prepared replay
        batch, each at its macro-action's temperature (`temperatures`, one per
        macro-action; 1 without): what another policy is compared with (`replay`)."""
        return self._tempered(self._replay_scores(prepared), prepared, temperatures)

    def replay(
        self, prepared, *, with_accuracy=False, temperatures=None, reference=None
    ):
        """Differentiable macro-action statistics of a prepared replay batch.

        Returns the summed log-probability and the summed entropy of every
        macro-action, as two [macros] tensors. With accuracy enabled, also return
        [macros, 2] integer counts of correct Top-1 decisions and all decisions.
        Forced choices do not count.

        With `temperatures` (one per macro-action) the log-probability is the one at
        that temperature, the distribution the macro-action was drawn from; the
        entropy stays the one at temperature 1. With `reference` (another policy's
        `decision_log_probs` of the same batch, at the same temperatures) the summed
        KL(this ‖ reference) of every macro-action's decisions comes last.
        """
        logits = self._replay_scores(prepared)
        log_probs = logits.log_softmax(-1)
        drawn = (
            log_probs
            if temperatures is None
            else self._tempered(logits, prepared, temperatures)
        )
        chosen = drawn.gather(1, prepared.labels.unsqueeze(1)).squeeze(1)
        entropy = -(log_probs.exp() * log_probs.masked_fill(~prepared.masks, 0)).sum(-1)
        macros = len(prepared.first)
        result = [
            chosen.new_zeros(macros).index_add(0, prepared.owners, chosen),
            entropy.new_zeros(macros).index_add(0, prepared.owners, entropy),
        ]
        if with_accuracy:
            # Observe the same pre-update forward pass, without adding gradients
            # or weighting short and long macros equally in the decision metric.
            decisions = prepared.masks.sum(-1) > 1
            correct = (logits.detach().argmax(-1) == prepared.labels) & decisions
            counts = torch.stack((correct.long(), decisions.long()), dim=1)
            result.append(
                counts.new_zeros((macros, 2)).index_add(0, prepared.owners, counts)
            )
        if reference is not None:
            # Illegal slots are -inf in both: their difference is set aside before it is weighed.
            kl = (
                drawn.exp() * (drawn - reference).masked_fill(~prepared.masks, 0)
            ).sum(-1)
            result.append(kl.new_zeros(macros).index_add(0, prepared.owners, kl))
        return tuple(result)

    def choose(self, decisions, *, sample=True, temperature=1.0, distributions=False):
        """One action for every decision of a packed batch, in a single pass.

        Returns the chosen slot, its log-probability and its log-probability at
        temperature 1, each [decisions], and with `distributions` every slot's
        log-probability at the decision's temperature [decisions, slots] (−inf off its
        legal slots): drawn from the scores divided by
        `temperature` (one number, or one per decision), or the most likely slot
        when not sampling.
        """
        batch = decisions.batch
        hidden = self.hidden(batch)
        laps = Laps()
        self.decoder_calls += len(batch.lengths)
        state = hidden[:, 0]
        keys = self._keys(self._actions(hidden, batch))
        scores = self._score(self._query(state), keys, decisions.masks)
        temperature = torch.as_tensor(
            temperature, dtype=scores.dtype, device=scores.device
        )
        log_probs = (scores / temperature.view(-1, 1)).log_softmax(-1)
        if sample:
            slots = torch.multinomial(log_probs.exp(), 1).squeeze(1)
        else:
            slots = log_probs.argmax(-1)
        at = slots.unsqueeze(1)
        chosen = (
            slots,
            log_probs.gather(1, at).squeeze(1),
            scores.log_softmax(-1).gather(1, at).squeeze(1),
        )
        laps("network_heads")
        return (*chosen, log_probs) if distributions else chosen

    def decode(self, encoded, legal_mask):
        return self.decode_batch([encoded], [legal_mask])[0]

    def parameter_report(self):
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "backbone": sum(p.numel() for b in self.blocks for p in b.parameters())
            + sum(p.numel() for p in self.final_norm.parameters()),
            "full_layers": len(self.blocks),
        }
