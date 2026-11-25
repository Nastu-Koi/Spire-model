"""Optimizer construction for Transformer matrices and the remaining model."""

import math
from collections import ChainMap, defaultdict

import torch
from torch import nn

TRAINING_VERSION = "actor-detached-value-v6"
# Lookup tables start at unit scale, about twenty times a Linear weight, and AdamW
# moves every element by about its rate: they share a rate of their own.
TABLES = frozenset(
    {"encoder.symbol.weight", "encoder.field.weight", "encoder.program_relation.weight"}
)


def is_table(name):
    """The lookup tables, counting a relation-bias table of each global layer."""
    return name in TABLES or (name.startswith("relation.") and name.endswith(".weight"))


class BootstrapSchedule:
    """BC rates: a linear warmup, then constant rates, then an optional linear decay
    to zero over `decay_updates` updates, after which BC stops. The lookup tables
    (the `embedding` group) also fall geometrically from their peak to
    `table_final_ratio` of it over the first `table_decay_updates` updates, then
    hold. The peak rates are the run's own (`network.config.LearningRates`): a resumed
    schedule keeps its progress and takes the rates it is built with."""

    def __init__(
        self,
        optimizer,
        warmup_updates,
        decay_updates=0,
        *,
        table_final_ratio=1.0,
        table_decay_updates=0,
    ):
        if type(decay_updates) is not int or decay_updates < 0:
            raise ValueError("Decay updates must be a non-negative integer")
        if (
            type(table_decay_updates) is not int
            or table_decay_updates < 0
            or not 0 < table_final_ratio <= 1
        ):
            raise ValueError(
                "Table decay needs a non-negative length and a final ratio in (0, 1]"
            )
        self.optimizer = optimizer
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.warmup_updates = warmup_updates
        self.decay_updates = decay_updates
        self.table_final_ratio = table_final_ratio
        self.table_decay_updates = table_decay_updates
        self.completed_updates = 0
        self.decayed_updates = 0
        for group, lr in zip(optimizer.param_groups, self.base_lrs):
            group["initial_lr"] = lr

    @property
    def exhausted(self):
        """The decay has spent its updates: the next update would run at rate zero."""
        return bool(self.decay_updates) and self.decayed_updates >= self.decay_updates

    def factor(self):
        factor = (
            min(1.0, (self.completed_updates + 1) / self.warmup_updates)
            if self.warmup_updates
            else 1.0
        )
        if self.decay_updates:
            factor *= max(0.0, 1 - self.decayed_updates / self.decay_updates)
        return factor

    def table_factor(self):
        """How far the updates so far have brought the tables down."""
        if not self.table_decay_updates:
            return 1.0
        progress = min(1.0, self.completed_updates / self.table_decay_updates)
        return self.table_final_ratio**progress

    def prepare(self):
        """Set every group's rate for the next update."""
        factor, tables = self.factor(), self.table_factor()
        for group, peak in zip(self.optimizer.param_groups, self.base_lrs):
            name = group.get("name", "")
            group["lr"] = (
                peak * factor * (tables if name.startswith("embedding") else 1.0)
            )

    def step(self):
        self.completed_updates += 1
        if self.decay_updates:
            self.decayed_updates += 1
        self.prepare()

    def state_dict(self):
        return {
            "kind": TRAINING_VERSION,
            "base_lrs": self.base_lrs,
            "warmup_updates": self.warmup_updates,
            "table_final_ratio": self.table_final_ratio,
            "table_decay_updates": self.table_decay_updates,
            "completed_updates": self.completed_updates,
            "decay_updates": self.decay_updates,
            "decayed_updates": self.decayed_updates,
        }

    def check(self, state):
        """Raise unless this schedule continues the saved one: the same warmup and
        table decay, and a decay either started now from a constant-rate checkpoint or
        resumed at its length. The rates may differ: a run sets its own."""
        if (
            state.get("kind") != TRAINING_VERSION
            or len(state["base_lrs"]) != len(self.base_lrs)
            or state["warmup_updates"] != self.warmup_updates
            or not math.isclose(
                state.get("table_final_ratio", 1.0),
                self.table_final_ratio,
                rel_tol=1e-9,
            )
            or state.get("table_decay_updates", 0) != self.table_decay_updates
        ):
            raise ValueError(
                "Warmup or table decay configuration differs; start with weights only instead of resuming"
            )
        saved = state.get("decay_updates", 0)
        if saved and saved != self.decay_updates:
            raise ValueError(
                f"Checkpoint is inside a decay of {saved} updates; "
                "resume it with the same --decay-updates"
            )

    def load_state_dict(self, state):
        self.check(state)
        self.completed_updates = state["completed_updates"]
        self.decayed_updates = (
            state.get("decayed_updates", 0)
            if state.get("decay_updates", 0) == self.decay_updates
            else 0
        )
        self.prepare()


class BatchedMuon(torch.optim.Muon):
    """Muon whose Newton-Schulz iterations run on the matrices of one shape together.

    PyTorch's Muon orthogonalizes every matrix on its own: five iterations of three
    small matrix products for each of a hundred-odd matrices, a thousand kernel
    launches an update, the host taking longer to launch them than the GPU to run
    them. Here the gradients of one shape are stacked and iterated as one batched
    product; the momentum, the iteration's arithmetic and the update are those of
    `torch.optim.Muon` matrix by matrix, up to the rounding of batched kernels. The
    state is the parent's, so a checkpoint of either resumes with the other."""

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params, grads, buffers = [], [], []
            self._init_group(group, params, grads, buffers)
            if not params:
                continue
            momentum, lr = group["momentum"], _scalar(group["lr"])
            torch._foreach_lerp_(buffers, grads, 1 - momentum)
            updates = (
                torch._foreach_lerp(grads, buffers, momentum)
                if group["nesterov"]
                else buffers
            )
            by_shape = {}
            for index, param in enumerate(params):
                by_shape.setdefault(tuple(param.shape), []).append(index)
            for shape, indices in by_shape.items():
                orthogonal = _orthogonalized(
                    torch.stack([updates[index] for index in indices]),
                    group["ns_coefficients"],
                    group["ns_steps"],
                    group["eps"],
                )
                adjusted = _adjust_lr(lr, group["adjust_lr_fn"], torch.Size(shape))
                chosen = [params[index] for index in indices]
                torch._foreach_mul_(chosen, 1 - lr * group["weight_decay"])
                torch._foreach_add_(chosen, list(orthogonal.unbind(0)), alpha=-adjusted)
        return loss


def _scalar(value):
    return float(value) if isinstance(value, torch.Tensor) else value


def _orthogonalized(grads, coefficients, steps, eps):
    """`_zeropower_via_newtonschulz` of `torch.optim._muon` over a stack of matrices
    [n, rows, columns], one batched product in place of n."""
    a, b, c = coefficients
    x = grads.bfloat16()
    if grads.size(1) > grads.size(2):
        x = x.transpose(1, 2)
    x = x / x.norm(dim=(1, 2), keepdim=True).clamp(min=eps)
    for _ in range(steps):
        gram = x @ x.transpose(1, 2)
        gram = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, gram, x, beta=a)
    if grads.size(1) > grads.size(2):
        x = x.transpose(1, 2)
    return x


def _adjust_lr(lr, adjust_lr_fn, shape):
    """Muon's learning rate for a matrix's shape (`torch.optim._muon._adjust_lr`)."""
    rows, columns = shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1, rows / columns))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(rows, columns))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(rows / columns)
    else:
        ratio = 1.0
    return lr * ratio


class HybridOptimizer(torch.optim.Optimizer):
    """Expose Muon and AdamW as one optimizer to schedulers and Accelerate."""

    def __init__(self, adamw, muon):
        self.adamw = adamw
        self.muon = muon
        parameters = [
            parameter
            for optimizer in (adamw, muon)
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        super().__init__(parameters, {})
        # Keep the exact dictionaries owned by the child optimizers: schedulers
        # update these groups and the child step methods observe the new LR.
        self.param_groups = adamw.param_groups + muon.param_groups
        self.state = ChainMap(adamw.state, muon.state)
        self.defaults = {"hybrid_optimizer": True}

    def zero_grad(self, set_to_none=True):
        self.adamw.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = self.adamw.step(closure)
        self.muon.step()
        return loss

    def state_dict(self):
        return {"adamw": self.adamw.state_dict(), "muon": self.muon.state_dict()}

    def load_state_dict(self, state_dict):
        if set(state_dict) != {"adamw", "muon"}:
            raise ValueError("Unsupported hybrid optimizer state")
        self.adamw.load_state_dict(state_dict["adamw"])
        self.muon.load_state_dict(state_dict["muon"])
        self.param_groups = self.adamw.param_groups + self.muon.param_groups
        self.state = ChainMap(self.adamw.state, self.muon.state)


def clear_momentum(optimizer):
    """Zero Muon's momentum buffers; returns how many there were. Muon orthogonalizes its
    momentum, so a step is as long whatever the momentum's size: buffers left by gradients of
    other data keep moving the matrices their way at close to the full step for a hundred-odd
    updates, on decisions the new data has no say on. What trains next on data of another kind
    starts from zero buffers instead: its first step is the full length along its own gradient.
    AdamW's moments stay; an optimizer without Muon has nothing to clear."""
    muon = getattr(optimizer, "muon", None)
    buffers = (
        []
        if muon is None
        else [
            state["momentum_buffer"]
            for state in muon.state.values()
            if state.get("momentum_buffer") is not None
        ]
    )
    for buffer in buffers:
        buffer.zero_()
    return len(buffers)


def _muon_parameter_ids(model):
    result = set()
    for name, module in model.named_modules():
        in_global_block = name.startswith(("blocks.", "reader."))
        in_local_block = name.startswith(
            ("encoder.local_blocks.", "encoder.field_block.")
        )
        in_transform = ".attention." in name or ".ffn." in name
        if (
            isinstance(module, nn.Linear)
            and (in_global_block or in_local_block)
            and in_transform
        ):
            result.add(id(module.weight))
    return result


def _adamw_groups(named_parameters, config):
    grouped = defaultdict(list)
    for name, parameter in named_parameters:
        critic = name.startswith("value_head.")
        head = name.startswith(("query", "key", "outside_query", "outside_key"))
        family = (
            "embedding"
            if is_table(name)
            else "critic"
            if critic
            else "head"
            if head
            else "backbone"
        )
        decay = parameter.ndim >= 2 and not any(
            label in name for label in ("norm", "symbol", "field", "relation", "floor", "kind")
        )
        grouped[family, decay].append(parameter)
    return [
        {
            "params": parameters,
            "name": family + ("_decay" if decay else "_no_decay"),
            "lr": {
                "embedding": config.embedding_lr,
                "critic": config.critic_lr,
                "head": config.head_lr,
                "backbone": config.backbone_lr,
            }[family],
            "weight_decay": config.weight_decay if decay else 0.0,
        }
        for (family, decay), parameters in grouped.items()
        if parameters
    ]


def build_optimizer(model, config):
    """Build AdamW, or Muon for Transformer matrices plus AdamW elsewhere."""
    named = [
        (name, p)
        for name, p in model.named_parameters()
        if model.config.asymmetric_value or not name.startswith("value_head.")
    ]
    fused = model.device.type == "cuda"
    if config.optimizer == "adamw":
        return torch.optim.AdamW(
            _adamw_groups(named, config), betas=(0.9, 0.999), eps=1e-8, fused=fused
        )
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            "muon_adamw requires a PyTorch build that provides torch.optim.Muon"
        )
    muon_ids = _muon_parameter_ids(model)
    muon_parameters = [
        (name, parameter) for name, parameter in named if id(parameter) in muon_ids
    ]
    adamw_parameters = [
        (name, parameter) for name, parameter in named if id(parameter) not in muon_ids
    ]
    if not muon_parameters:
        raise ValueError("No Transformer attention or FFN matrices were found for Muon")
    adamw = torch.optim.AdamW(
        _adamw_groups(adamw_parameters, config),
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=fused,
    )
    muon = BatchedMuon(
        [
            {
                "params": [parameter for _, parameter in muon_parameters],
                "name": "muon",
                "lr": config.muon_lr,
                "weight_decay": config.weight_decay,
            }
        ],
        momentum=config.muon_momentum,
        ns_steps=config.muon_ns_steps,
    )
    return HybridOptimizer(adamw, muon)
