"""Version 7 (and legacy v6): single-stack attention, detached value head, and optional phase-split action heads."""

import math
import subprocess
from dataclasses import dataclass, replace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from main.network.attention import Attention, relation_bias, relation_biases
from main.encoding.batch import TableBatch, collate, on_device
from main.network.config import ModelConfig
from main.encoding.representation import Observation
from main.env.clock import Laps

NUMERIC_FEATURES = 11
_unavailable_field_devices = set()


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


def _field_input(identity, numbers):
    if torch.compiler.is_compiling():
        return torch.cat((identity, numeric_features(numbers.float())), dim=-1)
    if (
        identity.is_cuda and not torch.is_grad_enabled() and torch.version.cuda is not None
        and identity.dtype == numbers.dtype == torch.float32 and identity.device == numbers.device
        and identity.is_contiguous() and numbers.is_contiguous()
        and identity.shape[:-1] == numbers.shape[:-1] and numbers.shape[-1] >= 6
        and 0 < identity.shape[-1] <= 1024 and torch.cuda.get_device_capability(identity.device)[0] >= 8
        and identity.device not in _unavailable_field_devices
    ):
        try:
            from main.network.field_inputs import pack_field_input
            return pack_field_input(identity, numbers)
        except (ImportError, PermissionError, FileNotFoundError, subprocess.CalledProcessError):
            pass
        except RuntimeError as error:
            if not str(error).startswith(("Failed to find C compiler.", "Failed to find C++ compiler.")):
                raise
        # CUDA inference can also run on hosts without a working Triton toolchain.
        _unavailable_field_devices.add(identity.device)
    return torch.cat((identity, numeric_features(numbers.float())), dim=-1)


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


class _FP32RMSNorm(nn.RMSNorm):
    def forward(self, x):
        return super().forward(x.float())


class Block(nn.Module):
    def __init__(self, width, heads, ffn_size, *, backend="sdpa"):
        super().__init__()
        self.norm1 = nn.RMSNorm(width)
        self.attention = Attention(width, heads, backend=backend)
        # Autocast can produce BF16 Q/K even when the block input is FP32.
        self.attention.q_norm = _FP32RMSNorm(self.attention.head_dim)
        self.attention.k_norm = _FP32RMSNorm(self.attention.head_dim)
        self.norm2 = nn.RMSNorm(width)
        self.ffn = SwiGLU(width, ffn_size)

    def forward(self, x, valid, bias):
        """`x` is [sequences, tokens, width], padding zeroed by `valid`."""
        x = x + self.attention(self.norm1(x.float()), valid, bias)
        return (x + self.ffn(self.norm2(x.float()))) * valid.unsqueeze(-1)


class ResidualMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.input = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, x):
        return x + self.output(F.gelu(self.input(self.norm(x))))


class ValueHead(nn.Module):
    def __init__(self, width, *, legacy=True):
        super().__init__()
        self.legacy = legacy
        self.blocks = nn.Sequential(ResidualMLP(width), ResidualMLP(width))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, state):
        with torch.autocast(device_type=state.device.type, enabled=False):
            x = state.detach() if self.legacy else state
            score = self.output(self.norm(self.blocks(x.float()))).squeeze(-1)
            return score.tanh() if self.legacy else score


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
        self.single_stack = config.architecture_version >= 7
        self.field_block = None if self.single_stack else Block(d, config.local_heads, ffn, backend=config.backend)
        self.local_blocks = nn.ModuleList(
            [
                Block(d, config.local_heads, ffn, backend=config.backend)
                for _ in range(config.local_layers)
            ]
        )
        if self.field_block is not None:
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
        if self.single_stack:
            self.route_queries = nn.Parameter(torch.randn(config.complex_summaries, d) / math.sqrt(d))
        else:
            self.rule_projection = nn.Linear(d, config.hidden_size, bias=False)
        self._compile_enabled = False
        self._compiled_fields = None
        self._compiled_local_stack = None
        self._compiled_infer_fields = None
        self._compiled_infer_local_stack = None

    def _local_stack(self, x, valid, bias):
        for block in self.local_blocks:
            x = block(x, valid, bias)
        return x

    def _call_fields(self, packed):
        if self._compile_enabled and packed.ids.is_cuda:
            if self.training and torch.is_grad_enabled():
                if self._compiled_fields is None:
                    self._compiled_fields = torch.compile(self.fields, dynamic=True, fullgraph=True)
                return self._compiled_fields(packed)
            if not torch.is_grad_enabled():
                if self._compiled_infer_fields is None:
                    self._compiled_infer_fields = torch.compile(self.fields, dynamic=True, fullgraph=True)
                return self._compiled_infer_fields(packed)
        return self.fields(packed)

    def fields(self, packed):
        identity = self.symbol(packed.ids) + self.field(packed.kinds)
        x = identity + self.numeric(_field_input(identity, packed.numbers))
        valid = packed.mask.bool()
        if self.field_block is not None:
            bias = x.new_zeros((len(x), 1, 1, valid.shape[1])).masked_fill(
                (~valid & valid.any(1, keepdim=True))[:, None, None, :], -float("inf")
            )
            x = self.field_block(x, valid, bias)
        meta = packed.numbers
        stable = meta[..., 4].bool() if meta.shape[-1] > 4 else torch.zeros_like(valid)
        types = meta[..., 6].bool() if meta.shape[-1] > 6 else torch.zeros_like(valid)
        type_state = (identity * types.unsqueeze(-1)).sum(1)
        queries = self.field_query(type_state).unsqueeze(1) + self.field_queries
        if torch.is_grad_enabled():
            # Keep only the per-row queries for backward. An expanded query
            # would save another [rows, fields, width] activation.
            logits = torch.stack([(x * q.unsqueeze(1)).sum(-1) for q in queries.unbind(1)], dim=1)
        else:
            # A valid field belongs to exactly one branch. Score it once.
            query = torch.where(stable.unsqueeze(-1), queries[:, 0:1], queries[:, 1:2])
            logits = (x * query).sum(-1).unsqueeze(1)
        logits = logits / math.sqrt(x.shape[-1])
        masks = torch.stack((valid & stable, valid & ~stable), dim=1)
        weights = logits.masked_fill(~masks, -1e9).softmax(-1) * masks
        pooled = torch.stack([(x * w.unsqueeze(-1)).sum(1) for w in weights.unbind(1)], dim=1)
        counts = masks.sum(-1, keepdim=True).float().log1p()
        branches = self.field_norm((pooled + self.field_count(counts)).float())
        return self.local_norm(self.fusion(branches.flatten(1)).float())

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
            x = x.flatten(0, 1).index_add(0, group.binding_targets, added.to(x.dtype)).view_as(x)
        valid = torch.arange(length, device=x.device)[None, :] < group.lengths[:, None]
        if self.single_stack and length == 1:
            return x, valid
        bias = relation_bias(self.program_relation, group.edges, valid)
        if self._compile_enabled and x.is_cuda:
            if self.training and torch.is_grad_enabled():
                if self._compiled_local_stack is None:
                    self._compiled_local_stack = torch.compile(self._local_stack, dynamic=True)
                x = self._compiled_local_stack(x, valid, bias)
            elif not torch.is_grad_enabled():
                if self._compiled_infer_local_stack is None:
                    self._compiled_infer_local_stack = torch.compile(self._local_stack, dynamic=True)
                x = self._compiled_infer_local_stack(x, valid, bias)
            else:
                x = self._local_stack(x, valid, bias)
        else:
            x = self._local_stack(x, valid, bias)
        return x, valid

    def _referenced(self, base, batch):
        if not batch.reference_targets.numel():
            return base
        contributions = self.reference(
            base.index_select(0, batch.reference_sources)
            + self.field(batch.reference_roles)
        ).float()
        if self.single_stack and base.is_cuda:
            # Atomic additions in a different order can flip close BF16 scores
            # later in the stack. Targets arrive in stable, grouped order.
            boundaries = torch.arange(len(base) + 1, device=base.device)
            offsets = torch.searchsorted(batch.reference_targets, boundaries)
            return base + torch.segment_reduce(contributions, "sum", offsets=offsets, unsafe=True)
        return base.index_add(0, batch.reference_targets, contributions)

    @staticmethod
    def summary_counts(fields):
        # Metadata copied into the wire by field_tensors; no vocabulary IDs in this decision.
        return fields.numbers[..., 7].amax(-1).long()

    def _single_tokens(self, batch):
        """Fuse each program with its owner before the first global layer.
        The inference tables cache only static program values. Route reads
        use the current frame and are recomputed on every decision."""
        cached = isinstance(batch, TableBatch)
        has_token_fields = (not cached) or bool(len(batch.new_token_rows))
        if has_token_fields and batch.programs:
            from main.encoding.batch import Fields
            parts = [batch.tokens, *(group.fields for group in batch.programs)]
            sizes = [batch.tokens.mask.shape[0], *(len(group.nodes) for group in batch.programs)]
            all_vecs = self._call_fields(Fields.cat(parts)).split(sizes, dim=0)
            token_vecs, program_field_vecs = all_vecs[0], all_vecs[1:]
        else:
            token_vecs = self._call_fields(batch.tokens) if has_token_fields else None
            if batch.programs:
                if len(batch.programs) == 1:
                    program_field_vecs = (self._call_fields(batch.programs[0].fields),)
                else:
                    from main.encoding.batch import Fields
                    all_fields = self._call_fields(Fields.cat([group.fields for group in batch.programs]))
                    program_field_vecs = all_fields.split([len(group.nodes) for group in batch.programs], dim=0)
            else:
                program_field_vecs = ()

        if cached:
            if torch.is_grad_enabled():
                raise ValueError("Encoder tables are inference-only")
            table = batch.tables
            if token_vecs is not None:
                table.tokens.index_copy_(0, batch.new_token_rows, token_vecs.to(table.tokens.dtype))
            entity_table = table.tokens
            base = entity_table[batch.token_rows]
            vectors = table.program_vectors
            route_nodes = table.nodes
        else:
            entity_table = token_vecs
            if batch.token_index is not None:
                entity_table = entity_table[batch.token_index]
            base = entity_table
            vectors = base.new_zeros((batch.program_count, base.shape[-1]))
            route_nodes = {}

        slots, program_ids = batch.host_rules
        route_rows = np.flatnonzero(slots)
        for group, node_vecs in zip(batch.programs, program_field_vecs):
            nodes, mask = self.program_nodes(group, node_vecs, entity_table)
            # Complete alternative moves carry their own probability. Ordinary rules
            # and unknown mixtures have zero total weight and use the masked mean.
            node_weights = group.fields.numbers[..., 7].amax(-1).float()
            weights = node_weights.new_zeros(mask.numel()).index_copy_(0, group.nodes, node_weights).view_as(mask)
            total = weights.sum(1, keepdim=True)
            weights = torch.where((total - 1).abs() < 1e-5, weights, mask / group.lengths[:, None])
            pooled = (nodes * weights.unsqueeze(-1)).sum(1)
            vectors.index_copy_(0, group.slots, pooled.to(vectors.dtype))
            for i, program in group.route_programs:
                route_nodes[program] = (nodes[i], mask[i])

        base = base + vectors[batch.token_programs]
        inputs = self._referenced(base, batch)
        if len(route_rows):
            # All four queries of a frontier share the same node matrix. Several
            # frames may also use that program with different player states.
            rows_by_program = {}
            for row in route_rows:
                rows_by_program.setdefault(program_ids[row], []).append(row)
            groups = {}
            for program, rows in rows_by_program.items():
                memory, mask = route_nodes[program]
                groups.setdefault((len(rows), len(memory)), []).append((rows, memory, mask))
            # Transfer indices and slots of all shape groups in one pinned copy.
            ordered = np.fromiter((i for group in groups.values() for rows, _, _ in group for i in rows),
                                  dtype=np.int64, count=len(route_rows))
            placement = on_device(np.stack((ordered, slots[ordered] - 1)), base.device)
            offset = 0
            for (queries, _), group in groups.items():
                _, memories, masks = zip(*group)
                size = len(group) * queries
                indices, slots_in_group = placement[:, offset:offset + size].reshape(2, len(group), queries)
                offset += size
                q = self.route_queries[slots_in_group] + inputs[indices]
                memory = torch.stack(memories)
                logits = torch.bmm(q, memory.transpose(1, 2)) / math.sqrt(base.shape[-1])
                weights = logits.float().masked_fill(~torch.stack(masks)[:, None, :], -torch.inf).softmax(-1)
                summary = torch.bmm(weights, memory)
                base = base.index_add(0, indices.flatten(), summary.flatten(0, 1).to(base.dtype))
            inputs = self._referenced(base, batch)
        # Preserve the precision of the residual stream entering the global stack.
        return self.projection(self.local_norm(inputs.float())).float()

    def encode(self, batch):
        if self.single_stack and self.config.encoder_precision == "inherit":
            return self._single_tokens(batch), None, None
        with torch.autocast(device_type=batch.lengths.device.type, enabled=False):
            if self.single_stack:
                return self._single_tokens(batch), None, None
            return self._legacy_encode(batch)

    def _legacy_encode(self, batch):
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
        tokens = self.projection(self.local_norm(self._referenced(base, batch).float()))
        return tokens, counts, memories

    def forward(self, batch):
        return self.encode(batch)[0]

    from_tables = forward


class EncoderTables:
    def __init__(self, model, token_rows, program_rows=None):
        self.tokens = torch.zeros(
            (token_rows, model.config.local_size), device=model.device, dtype=torch.float32
        )
        self.counts = torch.zeros(token_rows, dtype=torch.long, device=model.device)
        self.host_counts = np.zeros(token_rows, dtype=np.int64)
        self.nodes = {}
        if model.encoder.single_stack:
            self.program_vectors = self.tokens.new_zeros((program_rows or token_rows, self.tokens.shape[1]))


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


class SamplingGraphs:
    """Replay the complete v7 global stack for recurring, bounded inference shapes."""

    MAX_ROWS = 128

    def __init__(self):
        self.entries = {}
        self.seen = {}
        self.replays = 0

    @staticmethod
    def key(tensor, shape):
        return (tensor.device, tensor.dtype, shape, torch.is_autocast_enabled("cuda"),
                torch.get_autocast_dtype("cuda"))

    def shape(self, tensor, rows, length):
        if rows > self.MAX_ROWS or length > 256:
            return None
        batch = 1 << (rows - 1).bit_length()
        width = (length + 31) // 32 * 32
        if batch * width * width > 4_194_304:
            return None
        shape = batch, width
        key = self.key(tensor, shape)
        if key not in self.entries:
            self.seen[key] = self.seen.get(key, 0) + 1
            if self.seen[key] < 2 or len(self.entries) >= 32:
                return None
        return shape

    def run(self, layers, hidden, valid, biases):
        autocast = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda")
        key = self.key(hidden, tuple(valid.shape))
        entry = self.entries.get(key)
        if entry is None:
            inputs = (hidden.clone(), valid.clone(), torch.stack(biases))
            stream = torch.cuda.Stream(device=hidden.device)
            current = torch.cuda.current_stream(hidden.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream), torch.autocast("cuda", enabled=autocast, dtype=dtype, cache_enabled=False):
                layers(*inputs)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream), torch.autocast("cuda", enabled=autocast, dtype=dtype, cache_enabled=False):
                result = layers(*inputs)
            entry = self.entries[key] = graph, inputs, result
        graph, inputs, result = entry
        inputs[0].copy_(hidden)
        inputs[1].copy_(valid)
        torch.stack(biases, out=inputs[2])
        self.replays += 1
        graph.replay()
        return result.clone()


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
        if config.architecture_version == 6:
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
        if config.architecture_version >= 7 and config.multi_layer_readout:
            taps = min(4, config.layers)
            self._readout_layers = tuple(
                sorted({max(0, round((k + 1) * config.layers / taps) - 1) for k in range(taps)})
            )
            self._readout_map = {layer: slot for slot, layer in enumerate(self._readout_layers)}
            self.readout_norms = nn.ModuleList([nn.RMSNorm(d) for _ in self._readout_layers])
            init_logits = [0.0] * (len(self._readout_layers) - 1) + [3.0]
            self.combat_readout = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32))
            self.outside_readout = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32))
        else:
            self._readout_layers = ()
            self._readout_map = {}
            self.readout_norms = None
            self.combat_readout = None
            self.outside_readout = None
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)
        self.query_norm = nn.RMSNorm(d)
        self.key_norm = nn.RMSNorm(d)
        if config.split_phase_heads:
            self.outside_query = nn.Linear(d, d, bias=False)
            self.outside_key = nn.Linear(d, d, bias=False)
            self.outside_query_norm = nn.RMSNorm(d)
            self.outside_key_norm = nn.RMSNorm(d)
        else:
            self.outside_query = None
            self.outside_key = None
            self.outside_query_norm = None
            self.outside_key_norm = None
        from main.network.critic import PhaseCritic
        self.value_head = (PhaseCritic(d, lambda n: ValueHead(n, legacy=False),
                                      outside_win_probability=config.outside_win_probability,
                                      dense_progress_rewards=config.dense_progress_rewards,
                                      critic_version=config.critic_version)
                           if config.asymmetric_value else ValueHead(d))
        self.encoder_calls = 0
        self.decoder_calls = 0
        self._graphs = None
        self._compile_enabled = False
        self._compiled_global_layers = None
        self._compiled_infer_global_layers = None

    def enable_phase_heads(self):
        """Hot-clone separate outside query/key heads from the shared action head with 0 drift."""
        if self.config.split_phase_heads:
            return self
        d = self.config.hidden_size
        device, dtype = self.query.weight.device, self.query.weight.dtype
        self.config = replace(self.config, split_phase_heads=True)
        self.outside_query = nn.Linear(d, d, bias=False, device=device, dtype=dtype)
        self.outside_key = nn.Linear(d, d, bias=False, device=device, dtype=dtype)
        self.outside_query_norm = nn.RMSNorm(d, device=device, dtype=self.query_norm.weight.dtype)
        self.outside_key_norm = nn.RMSNorm(d, device=device, dtype=self.key_norm.weight.dtype)
        with torch.no_grad():
            self.outside_query.weight.copy_(self.query.weight)
            self.outside_key.weight.copy_(self.key.weight)
            self.outside_query_norm.weight.copy_(self.query_norm.weight)
            self.outside_key_norm.weight.copy_(self.key_norm.weight)
        if hasattr(self, "ema"):
            from main.network import ema
            ema.reset(self)
        self._graphs = None
        return self

    @property
    def device(self):
        return self.query.weight.device

    def train(self, mode=True):
        if mode:
            self._graphs = None
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        # A captured graph retains pointers to parameters on its original device.
        self._graphs = None
        self._compiled_global_layers = None
        self._compiled_infer_global_layers = None
        if hasattr(self, "encoder"):
            self.encoder._compiled_fields = None
            self.encoder._compiled_local_stack = None
            self.encoder._compiled_infer_fields = None
            self.encoder._compiled_infer_local_stack = None
        return super()._apply(fn, recurse=recurse)

    def enable_compile(self, enabled=True):
        """Lazily torch.compile hot CUDA stacks without altering state_dict keys."""
        self._compile_enabled = bool(enabled)
        self.encoder._compile_enabled = bool(enabled)
        if self.config.asymmetric_value:
            self.value_head._compile_enabled = bool(enabled)
            if not enabled:
                self.value_head.clear_compiled()
        if not enabled:
            self._compiled_global_layers = None
            self._compiled_infer_global_layers = None
            self.encoder._compiled_fields = None
            self.encoder._compiled_local_stack = None
            self.encoder._compiled_infer_fields = None
            self.encoder._compiled_infer_local_stack = None
        return self

    def graphed(self, enabled=True):
        if enabled and self.encoder.single_stack:
            if self._graphs is None:
                self._graphs = SamplingGraphs()
        else:
            self._graphs = None
        return self

    def readout_weights(self):
        """Normalized phase-specific multi-layer readout weights for diagnostics."""
        if self.readout_norms is None:
            return None
        with torch.no_grad():
            return {
                "layers": [idx + 1 for idx in self._readout_layers],
                "combat": [round(float(v), 4) for v in self.combat_readout.float().softmax(0).tolist()],
                "outside": [round(float(v), 4) for v in self.outside_readout.float().softmax(0).tolist()],
            }

    def _global_layers(self, hidden, valid, biases):
        if self.readout_norms is None:
            for block, bias in zip(self.blocks, biases):
                hidden = self._block(block, hidden, valid, bias)
            return self.final_norm(hidden)
        cw = self.combat_readout.float().softmax(0)
        ow = self.outside_readout.float().softmax(0)
        combat_out = outside_out = None
        for idx, (block, bias) in enumerate(zip(self.blocks, biases)):
            hidden = self._block(block, hidden, valid, bias)
            slot = self._readout_map.get(idx)
            if slot is not None:
                normed = self.readout_norms[slot](hidden)
                c_term = normed * cw[slot].to(normed.dtype)
                o_term = normed * ow[slot].to(normed.dtype)
                combat_out = c_term if combat_out is None else combat_out + c_term
                outside_out = o_term if outside_out is None else outside_out + o_term
        return torch.stack((combat_out, outside_out), dim=0)

    def _entities(self, batch):
        return self.encoder.encode(batch)[0]

    def hidden(self, batch):
        laps = Laps()
        self.encoder_calls += 1
        tokens, counts, memories = self.encoder.encode(batch)
        laps("network_encoder")
        lengths = batch.lengths
        rows = len(lengths)
        pad = max(batch.host_lengths) if batch.host_lengths is not None else batch.pad
        actual_rows, actual_pad = rows, pad
        graph_shape = (self._graphs.shape(tokens, rows, pad)
                       if self._graphs is not None and tokens.is_cuda and not self.training
                       and not torch.is_grad_enabled() else None)
        if graph_shape:
            rows, pad = graph_shape
        row = torch.repeat_interleave(
            torch.arange(actual_rows, device=tokens.device), lengths, output_size=len(tokens)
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
        if rows > actual_rows:
            # Give each dummy sequence one valid key to keep softmax finite.
            valid = F.pad(valid, (0, 0, 0, rows - actual_rows))
            valid[actual_rows:, 0] = True
        laps("network_layout")
        if self.encoder.single_stack:
            sdpa_dtype = None
            if (
                isinstance(batch, TableBatch) and h.is_cuda and h.dtype == torch.float32
                and self.config.backend == "sdpa" and torch.is_autocast_enabled("cuda")
            ):
                sdpa_dtype = torch.get_autocast_dtype("cuda")
            biases = relation_biases(self.relation, batch.relations, valid, sdpa_dtype=sdpa_dtype)
            if graph_shape:
                out = self._graphs.run(self._global_layers, h, valid, biases)
                out = out[:, :actual_rows, :actual_pad] if self.readout_norms is not None else out[:actual_rows, :actual_pad]
            elif self._compile_enabled and self.training and torch.is_grad_enabled() and h.is_cuda:
                if self._compiled_global_layers is None:
                    self._compiled_global_layers = torch.compile(self._global_layers, dynamic=True)
                out = self._compiled_global_layers(h, valid, biases)
            elif self._compile_enabled and not torch.is_grad_enabled() and h.is_cuda:
                if self._compiled_infer_global_layers is None:
                    self._compiled_infer_global_layers = torch.compile(self._global_layers, dynamic=True)
                out = self._compiled_infer_global_layers(h, valid, biases)
            else:
                out = self._global_layers(h, valid, biases)
            if self.readout_norms is not None:
                in_combat = getattr(batch, "in_combat", None)
                phase_mode = getattr(batch, "phase_mode", None)
                if phase_mode == "outside":
                    out = out[1]
                elif phase_mode == "combat" or in_combat is None:
                    out = out[0]
                else:
                    out = torch.where(in_combat.to(device=out.device, dtype=torch.bool)[:, None, None], out[0], out[1])
            laps("network_layers")
            return out
        biases = relation_biases(
            list(self.relation[: self.config.pre_layers]), batch.relations, valid
        )
        for block, bias in zip(self.blocks[: self.config.pre_layers], biases):
            h = self._block(block, h, valid, bias)
        # One bounded host transfer per metadata vector, rather than a scalar synchronization per rule.
        if batch.host_rules is None:
            host_counts, host_programs = counts.tolist(), batch.token_programs.tolist()
        else:
            host_counts, host_programs = (values.tolist() for values in batch.host_rules)
        host_lengths = (
            batch.host_lengths.tolist()
            if batch.host_lengths is not None
            else lengths.tolist()
        )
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
        summary_links = None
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
            directions = torch.tensor(
                [0] * len(summary_cells) + [1] * len(owner_cells), device=h.device
            )
            summary_links = (
                cells,
                directions,
                self.summary_relation[self.config.pre_layers :],
            )
        biases = relation_biases(
            list(self.relation[self.config.pre_layers :]),
            batch.relations,
            valid,
            summary_links=summary_links,
        )
        for block, bias in zip(self.blocks[self.config.pre_layers :], biases):
            h = self._block(block, h, valid, bias)
        result = self.final_norm(h)
        laps("network_layers")
        return result

    def _block(self, block, h, valid, bias):
        if self.config.checkpoint_layers and self.training and torch.is_grad_enabled():
            return checkpoint(block, h, valid, bias, use_reentrant=False)
        return block(h, valid, bias)

    def value_from_state(self, state, in_combat, private=None, *, public=None, public_valid=None, with_aux=False,
                         any_combat=None, outside_state=None, outside_public=None):
        if self.config.asymmetric_value:
            return self.value_head(
                state, in_combat, private, public=public, public_valid=public_valid, with_aux=with_aux,
                any_combat=any_combat, outside_state=outside_state, outside_public=outside_public,
            )
        return self.value_head(state)

    @staticmethod
    def _public_valid(hidden, lengths):
        return torch.arange(hidden.shape[1], device=hidden.device)[None, :] < lengths[:, None]

    def values(self, prepared, *, warmup=False, with_aux=False):
        if warmup or not self.config.asymmetric_value:
            with torch.no_grad():
                hidden = self.hidden(prepared.batch)
        else:
            hidden = self.hidden(prepared.batch)
        first = prepared.first
        states = hidden[first, 0]
        public = hidden.index_select(0, first)
        public_valid = self._public_valid(public, prepared.batch.lengths.index_select(0, first))
        phases = prepared.batch.in_combat[first]
        return self.value_from_state(
            states, phases, prepared.privileged, public=public, public_valid=public_valid, with_aux=with_aux
        )

    def encode(self, observations, vocabulary, *, pad_to=None):
        if not observations:
            return []
        batch = collate(observations, vocabulary, pad_to).to(self.device)
        hidden = self.hidden(batch)
        actions = self._actions(hidden, batch)
        keys = self._keys(actions, getattr(batch, "in_combat", None), getattr(batch, "phase_mode", None))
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

    def _query(self, state, in_combat=None, phase_mode=None):
        if not self.config.split_phase_heads or (in_combat is None and phase_mode is None) or phase_mode == "combat":
            return self.query_norm(self._heads(self.query, state))
        if phase_mode == "outside":
            return self.outside_query_norm(self._heads(self.outside_query, state))
        combat_q = self.query_norm(self._heads(self.query, state))
        outside_q = self.outside_query_norm(self._heads(self.outside_query, state))
        return torch.where(in_combat.to(device=state.device, dtype=torch.bool).unsqueeze(-1), combat_q, outside_q)

    def _keys(self, actions, in_combat=None, phase_mode=None):
        if not self.config.split_phase_heads or (in_combat is None and phase_mode is None) or phase_mode == "combat":
            return self.key_norm(self._heads(self.key, actions))
        if phase_mode == "outside":
            return self.outside_key_norm(self._heads(self.outside_key, actions))
        combat_k = self.key_norm(self._heads(self.key, actions))
        outside_k = self.outside_key_norm(self._heads(self.outside_key, actions))
        return torch.where(
            in_combat.to(device=actions.device, dtype=torch.bool).view(-1, 1, 1),
            combat_k,
            outside_k,
        )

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
        max_actions = max(encoded.actions.shape[0] for encoded in encoded_list)
        masks = torch.stack(
            [
                F.pad(mask, (0, max_actions - mask.shape[0]), value=False)
                for mask in legal_masks
            ]
        )
        # Validate all rows together. Host masks (e.g. engine candidate layouts)
        # can be checked before the single batched transfer.
        minimum = 2
        if any(e.observation.slot_aliases for e in encoded_list):
            minimum = on_device(np.array([1 if e.observation.slot_aliases else 2 for e in encoded_list]),
                                masks.device)
        if (masks.sum(-1) < minimum).any():
            raise ValueError("Forced actions must bypass every model head")
        self.decoder_calls += count
        state = torch.stack([encoded.hidden[0] for encoded in encoded_list])
        masks = on_device(masks, state.device)
        keys = torch.stack(
            [
                F.pad(encoded.keys, (0, 0, 0, max_actions - encoded.keys.shape[0]))
                for encoded in encoded_list
            ]
        )
        flags = [bool(encoded.observation.in_combat) for encoded in encoded_list]
        phase_mode = "combat" if all(flags) else "outside" if not any(flags) else "mixed"
        in_combat = (
            torch.tensor(flags, dtype=torch.bool, device=state.device)
            if self.config.split_phase_heads and phase_mode == "mixed"
            else None
        )
        logits = self._score(self._query(state, in_combat, phase_mode), keys, masks)
        return [
            DecisionOutput(logits[index, : encoded.actions.shape[0]])
            for index, encoded in enumerate(encoded_list)
        ]

    def _replay_scores(self, prepared, *, with_values=False, with_aux=False, critic_backbone_grad_scale=1.0,
                       outside_backbone_grad_scale=None):
        batch = prepared.batch
        hidden = self.hidden(batch)
        self.decoder_calls += len(batch.lengths)
        state = hidden[:, 0]
        in_combat = getattr(batch, "in_combat", None)
        phase_mode = getattr(batch, "phase_mode", None)
        keys = self._keys(self._actions(hidden, batch), in_combat, phase_mode)
        logits = self._score(self._query(state, in_combat, phase_mode), keys, prepared.masks)
        if with_values:
            first = prepared.first
            raw_public = hidden.index_select(0, first)
            public = raw_public
            raw_val_state = state[first]
            val_state = raw_val_state
            if critic_backbone_grad_scale == 0.0:
                val_state = val_state.detach()
                public = public.detach()
            elif critic_backbone_grad_scale < 1.0:
                scale = float(critic_backbone_grad_scale)
                val_state = val_state * scale + val_state.detach() * (1.0 - scale)
                public = public * scale + public.detach() * (1.0 - scale)
            outside_val_state = None
            outside_val_public = None
            if outside_backbone_grad_scale is not None:
                if outside_backbone_grad_scale == 0.0:
                    outside_val_state = raw_val_state.detach()
                    outside_val_public = raw_public.detach()
                elif outside_backbone_grad_scale < 1.0:
                    oscale = float(outside_backbone_grad_scale)
                    outside_val_state = raw_val_state * oscale + raw_val_state.detach() * (1.0 - oscale)
                    outside_val_public = raw_public * oscale + raw_public.detach() * (1.0 - oscale)
                else:
                    outside_val_state = raw_val_state
                    outside_val_public = raw_public
            public_valid = self._public_valid(public, batch.lengths.index_select(0, first))
            val_out = self.value_from_state(
                val_state, in_combat[first], prepared.privileged,
                public=public, public_valid=public_valid, with_aux=with_aux,
                any_combat={"combat": True, "outside": False}.get(phase_mode),
                outside_state=outside_val_state, outside_public=outside_val_public,
            )
            if with_aux and self.config.asymmetric_value:
                values, aux = val_out
                return logits, values, aux
            return logits, val_out
        return logits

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
        self, prepared, *, with_accuracy=False, temperatures=None, reference=None, with_values=False, with_aux=False,
        critic_backbone_grad_scale=1.0, outside_backbone_grad_scale=None,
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
        scores = self._replay_scores(
            prepared, with_values=with_values, with_aux=with_aux,
            critic_backbone_grad_scale=critic_backbone_grad_scale,
            outside_backbone_grad_scale=outside_backbone_grad_scale,
        )
        aux = None
        if with_values:
            if with_aux and self.config.asymmetric_value:
                logits, values, aux = scores
            else:
                logits, values = scores
        else:
            logits = scores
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
        if with_values:
            result.append(values)
            if with_aux and aux is not None:
                result.append(aux)
        return tuple(result)

    def choose(self, decisions, *, sample=True, temperature=1.0, distributions=False, value_rows=None, value_private=None,
               value_any_combat=None):
        """One action for every decision of a packed batch, in a single pass.

        Returns the chosen slot, its log-probability and its log-probability at
        temperature 1, each [decisions], and with `distributions` every slot's
        log-probability at the decision's temperature [decisions, slots] (−inf off its
        legal slots): drawn from the scores divided by
        `temperature` (one number, or one per decision), or the most likely slot
        when not sampling. With value_rows, append the values of those rows in order;
        `value_any_combat` says on the host whether any of them is in combat (else the
        batch's `phase_mode` when it settles it, else the critic asks the device).
        """
        batch = decisions.batch
        hidden = self.hidden(batch)
        laps = Laps()
        self.decoder_calls += len(batch.lengths)
        state = hidden[:, 0]
        in_combat = getattr(batch, "in_combat", None)
        phase_mode = getattr(batch, "phase_mode", None)
        actions = self._actions(hidden, batch)
        keys = self._keys(actions, in_combat, phase_mode)
        scores = self._score(self._query(state, in_combat, phase_mode), keys, decisions.masks)
        unit_temperature = isinstance(temperature, (int, float)) and temperature == 1.0
        if unit_temperature:
            base_log_probs = log_probs = scores.log_softmax(-1)
        else:
            temperature = torch.as_tensor(
                temperature, dtype=scores.dtype, device=scores.device
            )
            log_probs = (scores / temperature.view(-1, 1)).log_softmax(-1)
            base_log_probs = scores.log_softmax(-1)
        if sample:
            slots = torch.multinomial(log_probs.exp(), 1).squeeze(1)
        else:
            slots = log_probs.argmax(-1)
        at = slots.unsqueeze(1)
        chosen_lp = log_probs.gather(1, at).squeeze(1)
        chosen = (
            slots,
            chosen_lp,
            chosen_lp if unit_temperature else base_log_probs.gather(1, at).squeeze(1),
        )
        if distributions:
            chosen += (log_probs,)
        if value_rows is not None:
            if value_any_combat is None:
                value_any_combat = {"combat": True, "outside": False}.get(phase_mode)
            public = public_valid = None
            need_public = (
                getattr(self.value_head, "needs_outside_public", False)
                or (value_any_combat is not False and (value_private is not None or getattr(self.config, "critic_version", 1) >= 2))
            )
            if need_public:
                public = hidden.index_select(0, value_rows)
                public_valid = self._public_valid(public, batch.lengths.index_select(0, value_rows))
            chosen += (self.value_from_state(
                state.index_select(0, value_rows), batch.in_combat.index_select(0, value_rows),
                value_private, public=public, public_valid=public_valid, any_combat=value_any_combat,
            ),)
        laps("network_heads")
        return chosen

    def decode(self, encoded, legal_mask):
        return self.decode_batch([encoded], [legal_mask])[0]

    def parameter_report(self):
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "backbone": sum(p.numel() for b in self.blocks for p in b.parameters())
            + sum(p.numel() for p in self.final_norm.parameters()),
            "full_layers": len(self.blocks),
        }
