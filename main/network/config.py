import json
import math
from dataclasses import asdict, astuple, dataclass, field, fields, replace
from pathlib import Path

ARCHITECTURE_VERSION = 7
ARCHITECTURE_VERSIONS = (6, 7)


@dataclass
class ModelConfig:
    architecture_version: int = ARCHITECTURE_VERSION
    hidden_size: int = 384
    num_heads: int = 6
    layers: int = 8
    ffn_size: int = 1024
    local_size: int = 192
    local_heads: int = 4
    local_layers: int = 2
    vocabulary_size: int = 8192
    field_size: int = 1024
    relation_size: int = 128
    backend: str = "sdpa"
    encoder_precision: str = "inherit"
    checkpoint_layers: bool = False
    pre_layers: int = 4
    reader_layers: int = 2
    complex_summaries: int = 4
    complex_threshold: int = 32
    split_phase_heads: bool = True
    asymmetric_value: bool = True
    outside_win_probability: bool = True
    dense_progress_rewards: bool = False
    multi_layer_readout: bool = True
    critic_version: int = 1

    @property
    def reward_version(self):
        from main.env.rewards import DENSE_REWARD_VERSION, GAE_REWARD_VERSION, PROGRESS_REWARD_VERSION, REWARD_VERSION
        if self.dense_progress_rewards:
            return DENSE_REWARD_VERSION
        if not self.asymmetric_value:
            return REWARD_VERSION
        return GAE_REWARD_VERSION if self.outside_win_probability else PROGRESS_REWARD_VERSION

    @property
    def monster_behavior(self):
        return True

    def __post_init__(self):
        if self.dense_progress_rewards and (not self.asymmetric_value or self.outside_win_probability):
            raise ValueError("Dense progress requires a privileged outside return critic")
        if self.architecture_version == 6 and (not 0 <= self.pre_layers < self.layers or self.reader_layers < 1):
            raise ValueError("Rule reader requires a nonempty posterior stack")
        if self.architecture_version not in ARCHITECTURE_VERSIONS:
            raise ValueError("Unsupported architecture version")
        if self.encoder_precision not in {"inherit", "fp32"}:
            raise ValueError("Unknown encoder precision")
        dimensions = (
            self.hidden_size,
            self.num_heads,
            self.layers,
            self.ffn_size,
            self.local_size,
            self.local_heads,
            self.local_layers,
            self.vocabulary_size,
            self.field_size,
            self.relation_size,
        )
        if (
            any(type(x) is not int or x < 1 for x in dimensions)
            or min(self.vocabulary_size, self.field_size, self.relation_size) < 2
        ):
            raise ValueError(
                "Dimensions must be positive integers and vocabularies need reserved entries"
            )
        if self.hidden_size % self.num_heads or self.local_size % self.local_heads:
            raise ValueError("Attention dimensions must divide evenly")
        if self.backend not in {"reference", "sdpa"}:
            raise ValueError("Unknown attention backend")
        if type(self.split_phase_heads) is not bool:
            raise ValueError("split_phase_heads must be a bool")
        if self.critic_version not in (1, 2):
            raise ValueError("critic_version must be 1 or 2")

    @classmethod
    def from_dict(cls, values):
        """A configuration as a checkpoint saved it. One of another architecture version
        is refused by name: its tensors are not this network's."""
        if values.get("architecture_version") not in ARCHITECTURE_VERSIONS:
            raise ValueError(
                f"Checkpoint has architecture version {values.get('architecture_version')!r}; this "
                f"network is version {' or '.join(map(str, ARCHITECTURE_VERSIONS))}. Start a new one with init"
            )
        legacy_defaults = dict(hidden_size=288, layers=16, ffn_size=768, split_phase_heads=False,
                               asymmetric_value=False, outside_win_probability=False,
                               multi_layer_readout=False, critic_version=1)
        return cls(**(legacy_defaults | values))

    @classmethod
    def tiny(cls):
        return cls(
            hidden_size=64,
            num_heads=4,
            layers=2,
            ffn_size=176,
            local_size=32,
            local_heads=4,
            local_layers=1,
            pre_layers=1,
            vocabulary_size=8192,
            backend="reference",
        )


# The settings no optimizer state depends on: where training goes on from a checkpoint, a
# profile may set them anew (`TrainConfig.with_sampling`). The capacity settings change only how
# a logical batch is split and packed, never its samples or their weights (`shards.microbatches`).
SAMPLING_SETTINGS = ("combat_temperature", "other_temperature")
CAPACITY_SETTINGS = (
    "token_buckets",
    "action_buckets",
    "token_budget",
    "pair_budget",
    "microbatch_size",
    "loader_workers",
    "loader_feeders",
    "compile_model",
    "target_kl",
)
# The settings a learning-rate file sets (`TrainConfig.with_rates`): a run given one does
# not take them from its profile.
RATE_SETTINGS = (
    "muon_lr",
    "backbone_lr",
    "embedding_lr",
    "embedding_lr_final",
    "head_lr",
    "critic_lr",
)


@dataclass(frozen=True)
class LearningRates:
    """The peak rate of each optimizer group a run trains at: the Muon matrices, the
    rest of the backbone, the lookup tables, the policy head and the value head.
    `embedding` is the tables' rate once their decay is over (`TrainConfig.embedding_lr_final`),
    the rate a run that goes on from a checkpoint trains them at. `critic` defaults to
    `muon` when omitted so four-key rate files continue to work."""

    muon: float
    backbone: float
    embedding: float
    head: float
    critic: float | None = None

    def __post_init__(self):
        if self.critic is None:
            object.__setattr__(self, "critic", self.muon)
        if not all(
            type(rate) in (int, float) and math.isfinite(rate) and rate > 0
            for rate in astuple(self)
        ):
            raise ValueError("Every learning rate is a positive number")

    @classmethod
    def load(cls, path):
        """The rates a JSON file names (`critic` is optional and defaults to `muon`)."""
        values = json.loads(Path(path).read_text())
        required = {"muon", "backbone", "embedding", "head"}
        allowed = required | {"critic"}
        if not isinstance(values, dict) or not required <= set(values) <= allowed:
            raise ValueError(
                f"A learning-rate file names {', '.join(sorted(required))} (and optionally critic)"
            )
        return cls(**values)

    @classmethod
    def of(cls, training):
        """The rates a training configuration runs at."""
        return cls(
            muon=training.muon_lr,
            backbone=training.backbone_lr,
            embedding=(
                training.embedding_lr
                if training.embedding_lr_final is None
                else training.embedding_lr_final
            ),
            head=training.head_lr,
            critic=training.critic_lr,
        )


@dataclass
class TrainConfig:
    optimizer: str = "muon_adamw"
    muon_lr: float = 1e-4
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    backbone_lr: float = 1e-5
    embedding_lr: float = 1e-4
    # The lookup tables fall geometrically to `embedding_lr_final` over the first
    # `embedding_decay_updates` BC updates (none: constant), then hold.
    embedding_lr_final: float | None = None
    embedding_decay_updates: int = 0
    head_lr: float = 3e-5
    critic_lr: float = 1e-4
    bootstrap_warmup_updates: int = 0
    update_stats_every: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    logical_batch_size: int = 1024
    microbatch_size: int = 32
    # A sampled run draws every decision from the scores divided by a temperature:
    # inside a fight (what the engine's encounter events bound, a selection made in one
    # included) at `combat_temperature`, everything else at `other_temperature`.
    # The temperatures are part of what the policy is, and travel with its runs and its
    # checkpoint. The most likely action, which evaluation takes, is the same at every
    # temperature; demonstrations are learned at 1.
    combat_temperature: float = 1.0
    other_temperature: float = 1.0
    combat_entropy: float = 0.01
    outside_entropy: float = 0.05
    outside_pg_scale: float = 1.0
    critic_backbone_grad_scale: float = 1.0
    outside_value_backbone_grad_scale: float | None = None
    advantage_clip: float | None = None
    act_stratified_gae: bool = False
    ppo_batch_size: int = 32768
    ppo_step_size: int = 4096
    ppo_epochs: int = 2
    ema_decay: float = 0.99
    precision: str = "bf16"
    token_buckets: list[int] = field(
        default_factory=lambda: [64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096]
    )
    action_buckets: list[int] = field(
        default_factory=lambda: [16, 32, 64, 128, 256, 512, 1024]
    )
    token_budget: int = 32768
    pair_budget: int = 16777216
    loader_workers: int = 8
    # Feeder processes that decode shards in turn, each with `loader_workers` packers;
    # together they hold one window.
    loader_feeders: int = 4
    # Lazily torch.compile hot CUDA encoder/transformer stacks on first CUDA pass.
    compile_model: bool = False
    # Early-stop remaining PPO epochs when approximate policy KL exceeds 1.5 * target_kl.
    target_kl: float | None = 0.02
    # Difficulty of the runs the policy plays itself: rollouts and evaluation.
    # Demonstrations keep their own; the player entity carries it into the model.
    ascension: int = 10
    async_collection: bool = False

    @classmethod
    def from_profile(cls, path):
        """The training section of a native profile (`configs/*.json`)."""
        return cls(**json.loads(Path(path).read_text())["training"])

    @property
    def temperatures(self):
        """The sampling temperature of each phase, as runs record it."""
        return {"combat": self.combat_temperature, "other": self.other_temperature}

    def with_rates(self, rates):
        """This configuration at `rates`. A table decay keeps its length and its
        ratio: it now falls to `rates.embedding`."""
        if self.embedding_lr_final is None:
            tables = dict(embedding_lr=rates.embedding)
        else:
            tables = dict(
                embedding_lr=rates.embedding
                * self.embedding_lr
                / self.embedding_lr_final,
                embedding_lr_final=rates.embedding,
            )
        return replace(
            self,
            muon_lr=rates.muon,
            backbone_lr=rates.backbone,
            head_lr=rates.head,
            critic_lr=rates.critic,
            **tables,
        )

    def with_sampling(self, profile, rates=False):
        """This configuration with the sampling and capacity settings of `profile`, which must
        agree with it on everything else: the rest is what the optimizer state was built under.
        With `rates` (a learning-rate file gives the run its rates) the profile's rates
        are not compared; this configuration's stay, for `with_rates` to replace."""
        free = SAMPLING_SETTINGS + CAPACITY_SETTINGS + (RATE_SETTINGS if rates else ())
        differing = sorted(
            name
            for name, value in asdict(self).items()
            if name not in free and getattr(profile, name) != value
        )
        if differing:
            raise ValueError(
                "Strict resume can change "
                + ("sampling and learning-rate" if rates else "sampling")
                + " settings only; the profile also differs from the checkpoint in "
                + ", ".join(differing)
                + "; load it with weights_only=True to start a new run from its weights"
            )
        return replace(
            self,
            **{
                name: getattr(profile, name)
                for name in SAMPLING_SETTINGS + CAPACITY_SETTINGS
            },
        )

    def __post_init__(self):
        if type(self.async_collection) is not bool:
            raise ValueError("async_collection must be a bool")
        if type(self.act_stratified_gae) is not bool:
            raise ValueError("act_stratified_gae must be a bool")
        if self.ppo_epochs not in (1, 2) or self.ppo_batch_size <= 0 or type(self.ppo_step_size) is not int or self.ppo_step_size <= 0:
            raise ValueError("PPO requires positive batch and step sizes and one or two epochs")
        if type(self.ema_decay) not in (int, float) or not math.isfinite(self.ema_decay) or not 0 < self.ema_decay < 1:
            raise ValueError("EMA decay must lie strictly in (0, 1)")
        if not all(math.isfinite(x) and x >= 0 for x in (self.combat_entropy, self.outside_entropy)):
            raise ValueError("Phase entropy coefficients must be finite and nonnegative")
        if type(self.outside_pg_scale) not in (int, float) or not math.isfinite(self.outside_pg_scale) or self.outside_pg_scale <= 0:
            raise ValueError("outside_pg_scale must be finite and positive")
        if (
            type(self.critic_backbone_grad_scale) not in (int, float)
            or not math.isfinite(self.critic_backbone_grad_scale)
            or not 0.0 <= self.critic_backbone_grad_scale <= 1.0
        ):
            raise ValueError("critic_backbone_grad_scale must lie in [0, 1]")
        if self.outside_value_backbone_grad_scale is not None and (
            type(self.outside_value_backbone_grad_scale) not in (int, float)
            or not math.isfinite(self.outside_value_backbone_grad_scale)
            or not 0.0 <= self.outside_value_backbone_grad_scale <= 1.0
        ):
            raise ValueError("outside_value_backbone_grad_scale must lie in [0, 1]")
        if self.advantage_clip is not None and (
            type(self.advantage_clip) not in (int, float)
            or not math.isfinite(self.advantage_clip)
            or self.advantage_clip <= 0.0
        ):
            raise ValueError("advantage_clip must be finite and positive")
        if self.optimizer not in {"muon_adamw", "adamw"}:
            raise ValueError("Use muon_adamw or adamw")
        if (
            self.muon_lr <= 0
            or not 0 <= self.muon_momentum < 1
            or type(self.muon_ns_steps) is not int
            or self.muon_ns_steps < 1
        ):
            raise ValueError("Invalid Muon learning rate, momentum or iteration count")
        if min(self.logical_batch_size, self.microbatch_size) <= 0:
            raise ValueError("Batch sizes must be positive")
        if not all(0 < temperature <= 1 for temperature in self.temperatures.values()):
            raise ValueError("The sampling temperatures must be in (0, 1]")
        if type(self.loader_workers) is not int or self.loader_workers < 0:
            raise ValueError("Loader workers must be a non-negative integer")
        if type(self.loader_feeders) is not int or self.loader_feeders < 1:
            raise ValueError("Loader feeders must be a positive integer")
        if (
            type(self.bootstrap_warmup_updates) is not int
            or self.bootstrap_warmup_updates < 0
            or type(self.update_stats_every) is not int
            or self.update_stats_every < 1
        ):
            raise ValueError(
                "Warmup updates must be nonnegative and update stats interval positive"
            )
        if (
            type(self.embedding_decay_updates) is not int
            or self.embedding_decay_updates < 0
        ):
            raise ValueError("Embedding decay updates must be a non-negative integer")
        if (self.embedding_lr_final is None) != (self.embedding_decay_updates == 0):
            raise ValueError(
                "Set embedding_lr_final and embedding_decay_updates together"
            )
        if (
            self.embedding_lr_final is not None
            and not 0 < self.embedding_lr_final <= self.embedding_lr
        ):
            raise ValueError(
                "The final embedding rate must be positive and at most the peak rate"
            )
        if type(self.ascension) is not int or not 0 <= self.ascension <= 10:
            raise ValueError("Ascension must be an integer from 0 to 10")
        if self.precision not in {"no", "bf16"}:
            raise ValueError("Use FP32 or BF16 consistently for rollout and learning")
        if (
            min(
                self.backbone_lr,
                self.embedding_lr,
                self.head_lr,
                self.critic_lr,
                self.max_grad_norm,
                self.token_budget,
                self.pair_budget,
            )
            <= 0
        ):
            raise ValueError(
                "Learning rates, gradient limit and capacity budgets must be positive"
            )
        if self.weight_decay < 0:
            raise ValueError("Weight decay must be nonnegative")
        if any(
            not bins or bins != sorted(set(bins)) or min(bins) < 1
            for bins in (self.token_buckets, self.action_buckets)
        ):
            raise ValueError("Capacity buckets must be sorted unique positive sizes")
