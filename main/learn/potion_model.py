"""Independent incremental tier-prior residual potion MLP (`potion-mlp-v2`, Huber loss, v1-compatible)."""

import copy
import hashlib
import json
import math
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from main.learn import costs
from main.learn.potion_prices import features, SLOPES, ACTS, CHARACTERS, fight_features
from main.env.seeds import split_group

FORMAT_V1 = "potion-mlp-v1"
FORMAT = "potion-mlp-v2"
HUBER_DELTA = 25.0
SCALES = {name: 100.0 for name in SLOPES}
SCALES.update({name: 1.0 for name in SLOPES if name.startswith("hp_missing")})
SCALES.update(floors_left=20.0, held=5.0, ascension=10.0, relics=50.0)


def vector(found):
    return (
        [found[name] / SCALES[name] for name in SLOPES]
        + [float(found["act"] == a) for a in ACTS]
        + [float(found["character"] == c) for c in CHARACTERS]
        + [float(found["full"])]
        + [(found.get(name) or 0.0) / 100.0 for name in ("hp", "max_hp")]
        + [float(found.get(name) is not None) for name in ("hp", "max_hp")]
    )


class PotionMLP(nn.Module):
    def __init__(self, potions, *, signed=False, residual=True):
        super().__init__()
        self.potions = tuple(potions)
        self.signed = signed
        self.residual = residual
        self.lookup = {p: i + 1 for i, p in enumerate(potions)}
        base_dim = len(SLOPES) + len(ACTS) + len(CHARACTERS) + 1 + 4
        if residual:
            emb_dim = 8
            self.embedding = nn.Embedding(len(potions) + 1, emb_dim, padding_idx=0)
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.embedding.weight[0].zero_()
            self.register_buffer(
                "tier_priors",
                torch.tensor(costs.OPPORTUNITY_FIXED.tiers, dtype=torch.float32),
            )
            in_dim = base_dim + 3 + emb_dim
        else:
            emb_dim = 16
            self.embedding = nn.Embedding(len(potions) + 1, emb_dim)
            in_dim = base_dim + emb_dim
        self.layers = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        if residual:
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)
        self._cache = {}

    def train(self, mode=True):
        self._cache.clear()
        return super().train(mode)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self._cache.clear()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def predict_one(self, potion, features, *, unknown=False):
        vec = tuple(vector(features))
        idx = 0 if unknown else self.lookup.get(potion, 0)
        potion_tier = costs.tier(potion)
        key = (idx, potion_tier, float(self.layers[-1].bias[0].detach()), vec)
        if not self.training:
            cached = self._cache.get(key)
            if cached is not None:
                return cached
        with torch.inference_mode():
            x = torch.tensor([vec], dtype=torch.float32)
            p = torch.tensor([idx])
            t = torch.tensor([potion_tier])
            result = float(self(x, p, t)[0])
        if not self.training:
            if len(self._cache) >= 16384:
                self._cache.clear()
            self._cache[key] = result
        return result

    def forward(self, values, potions, tiers=None):
        if self.residual:
            if tiers is None:
                tiers = torch.zeros_like(potions)
            tier_oh = F.one_hot(tiers.long(), num_classes=3).to(values.dtype)
            raw = self.layers(
                torch.cat([values, tier_oh, self.embedding(potions)], dim=-1)
            ).squeeze(-1)
            value = self.tier_priors[tiers.long()] + raw
            return value if self.signed else F.softplus(value)
        value = self.layers(torch.cat([values, self.embedding(potions)], dim=-1)).squeeze(-1)
        return value if self.signed else F.softplus(value)

    def encode(self, rows, *, counts=None):
        return (
            torch.tensor([vector(r["features"]) for r in rows], dtype=torch.float32),
            torch.tensor([
                0 if (counts is not None and counts.get(r["potion"], 0) < 4) else self.lookup.get(r["potion"], 0)
                for r in rows
            ]),
            torch.tensor([costs.tier(r["potion"]) for r in rows], dtype=torch.long),
            torch.tensor([r["target"] for r in rows], dtype=torch.float32),
        )


@dataclass
class MLPPrices:
    model: PotionMLP
    counts: dict
    version: int
    info: dict
    fallback: "MLPPrices | None" = None

    def price(self, potion, fight):
        if self.model.signed:
            if potion in costs.FIXED.free or costs.relief(fight) == costs.RUN_ENDING:
                return 0.0
            return self.opportunity_price(potion, fight_features(fight))
        baseline = costs.FIXED.price(potion, fight)
        if potion in costs.FIXED.free or costs.relief(fight) == costs.RUN_ENDING:
            return baseline
        rare = self.counts.get(potion, 0) < 4
        if rare and not self.model.residual:
            return baseline
        fitted = self.model.predict_one(potion, fight_features(fight), unknown=rare)
        return min(baseline * 1.3, max(baseline * 0.7, (baseline + fitted) * 0.5))

    def opportunity_price(self, potion, features):
        if potion in costs.FIXED.free:
            return 0.0
        rare = self.counts.get(potion, 0) < 4
        if rare:
            if self.fallback is not None and self.fallback.counts.get(potion, 0) >= 4:
                return self.fallback.opportunity_price(potion, features)
            if not self.model.residual:
                if self.fallback is not None:
                    return self.fallback.opportunity_price(potion, features)
                return costs.OPPORTUNITY_FIXED.tiers[costs.tier(potion)]
            return max(0.0, self.model.predict_one(potion, features, unknown=True))
        return max(0.0, self.model.predict_one(potion, features))

    def to_json(self):
        return dict(
            kind=FORMAT if self.model.residual else FORMAT_V1,
            feature_schema="entry-summary-hp-v1",
            potions=list(self.model.potions),
            counts=self.counts,
            version=self.version,
            info=self.info,
            **(dict(opportunity=True, fallback=self.fallback.to_json() if self.fallback else None)
               if self.model.signed else {}),
            weights={
                k: v.detach().cpu().tolist() for k, v in self.model.state_dict().items()
            },
        )

    @classmethod
    def from_json(cls, data):
        if data.get("feature_schema") != "entry-summary-hp-v1":
            raise ValueError("Potion feature schema changed")
        kind = data.get("kind", FORMAT_V1)
        if kind not in (FORMAT_V1, FORMAT):
            raise ValueError(f"Unsupported potion model format: {kind!r}")
        residual = kind == FORMAT
        with torch.random.fork_rng(devices=[]):
            model = PotionMLP(
                data["potions"],
                signed=data.get("opportunity", False),
                residual=residual,
            )
        model.load_state_dict(
            {
                k: torch.tensor(v, dtype=model.state_dict()[k].dtype)
                for k, v in data["weights"].items()
            },
            strict=True,
        )
        model.eval().requires_grad_(False)
        fallback = cls.from_json(data["fallback"]) if data.get("fallback") else None
        return cls(model, data["counts"], data["version"], data["info"], fallback)

    def describe(self):
        return dict(kind=FORMAT if self.model.residual else FORMAT_V1, version=self.version, info=self.info)


class PriceVersions:
    def __init__(self, directory, *, opportunity=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "accepted.json"
        self.opportunity = opportunity
        self.fixed = costs.OPPORTUNITY_FIXED if opportunity else costs.FIXED
        pointer = self.directory / "accepted-version"
        self.version = int(pointer.read_text()) if pointer.exists() else 0
        snapshot = self.directory / f"version-{self.version:04d}" / "prices.json"
        self.accepted = (
            MLPPrices.from_json(json.loads(snapshot.read_text()))
            if self.version
            else self.fixed
        )
        if self.version and self.accepted.model.signed != opportunity:
            raise ValueError("Potion version does not match the run's pricing objective")

    def snapshot(self, version):
        if version == 0:
            return self.fixed
        path = self.directory / f"version-{version:04d}" / "prices.json"
        return MLPPrices.from_json(json.loads(path.read_text()))

    def refresh(self, rows, *, round_number, policy_digest, epochs=60):
        """Only current-policy paired labels; parameter/Adam continuation from last accepted fit."""
        if (
            isinstance(self.accepted, MLPPrices)
            and self.accepted.info.get("round") == round_number
        ):
            if self.accepted.info["policy_digest"] != policy_digest:
                raise ValueError("Potion refresh policy changed")
            return self.accepted.info
        report_path = self.directory / f"fit-{round_number:04d}.json"
        if report_path.exists():
            prior_report = json.loads(report_path.read_text())
            if prior_report["policy_digest"] != policy_digest:
                raise ValueError("Potion refresh policy changed")
            if not prior_report["accepted"]:
                return prior_report
        if not rows:
            return dict(accepted=False, reason="no labels")
        groups = {}
        for row in rows:
            groups.setdefault(split_group(row["seed"]), []).append(row)
        ordered = sorted(
            groups,
            key=lambda key: hashlib.sha256(("potion-held:" + key).encode()).hexdigest(),
        )
        held_groups = set(ordered[: max(1, math.ceil(len(ordered) * 0.25))])
        taught = [r for key, rs in groups.items() if key not in held_groups for r in rs]
        held = [r for key, rs in groups.items() if key in held_groups for r in rs]
        if len(groups) < 8 or len(taught) < 6 or len(held) < 2:
            return dict(accepted=False, reason="insufficient independent seeds")
        if any(r["policy_digest"] != policy_digest for r in rows):
            raise ValueError("Potion labels came from another policy")
        # Validation controls the prices used by PPO. Training advances from
        # the preceding fit even when its prices were held back.
        parent = None
        parent_round = None
        if self.opportunity:
            earlier = [int(p.stem.split("-")[-1]) for p in self.directory.glob("fit-state-*.pt")]
            parent_round = max((n for n in earlier if n < round_number), default=None)
            if parent_round is not None:
                parent = torch.load(
                    self.directory / f"fit-state-{parent_round:04d}.pt",
                    weights_only=True, map_location="cpu",
                )
        if parent is not None:
            with torch.random.fork_rng():
                model = PotionMLP(parent["potions"], signed=True)
            model.load_state_dict(parent["weights"])
            version = self.version + 1
            continued = True
        elif isinstance(self.accepted, MLPPrices) and self.accepted.model.residual:
            model = copy.deepcopy(self.accepted.model).requires_grad_(True)
            parent_round = self.accepted.info.get("round")
            version = self.accepted.version + 1
            continued = True
        else:
            from main.encoding import rules

            potions = sorted(
                s.removeprefix("content_id=")
                for s in rules.symbols()
                if s.startswith("content_id=POTION.")
            )
            potions = sorted(set(potions) | {r["potion"] for r in rows})
            with torch.random.fork_rng():
                torch.manual_seed(0)
                model = PotionMLP(potions, signed=self.opportunity, residual=True)
            version = (self.accepted.version + 1) if isinstance(self.accepted, MLPPrices) else 1
            continued = False
        optimizer = torch.optim.AdamW(
            [
                {"params": model.embedding.parameters(), "lr": 1e-3, "weight_decay": 0.1},
                {"params": model.layers.parameters(), "lr": 1e-3, "weight_decay": 0.01},
            ]
        )
        previous = self.directory / f"version-{self.version:04d}" / "runtime.pt"
        if parent is not None:
            optimizer.load_state_dict(parent["optimizer"])
        elif continued and (self.opportunity or previous.exists()):
            state = torch.load(previous, weights_only=True, map_location="cpu")
            if state["version"] != self.accepted.version:
                raise ValueError("Potion runtime/version mismatch")
            if self.opportunity or len(state["optimizer"].get("param_groups", ())) == len(optimizer.param_groups):
                optimizer.load_state_dict(state["optimizer"])
        counts = {p: sum(r["potion"] == p for r in taught) for p in model.potions}
        x, p, t, target = model.encode(taught, counts=counts)
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = F.huber_loss(model(x, p, t), target, delta=HUBER_DELTA)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        hx, hp, ht_tier, ht = model.encode(held, counts=counts)
        with torch.no_grad():
            pred_held = model(hx, hp, ht_tier)
            candidate_mse = float((pred_held - ht).square().mean())
            candidate_huber = float(F.huber_loss(pred_held, ht, delta=HUBER_DELTA))
        fixed_preds = torch.tensor(
            [self.fixed.tiers[costs.tier(r["potion"])] for r in held], dtype=torch.float32
        )
        fixed_mse = float((fixed_preds - ht).square().mean())
        fixed_huber = float(F.huber_loss(fixed_preds, ht, delta=HUBER_DELTA))
        if isinstance(self.accepted, MLPPrices):
            ohx, ohp, oht_tier, _ = self.accepted.model.encode(held, counts=self.accepted.counts)
            with torch.no_grad():
                old_pred = self.accepted.model(ohx, ohp, oht_tier)
                old_mse = float((old_pred - ht).square().mean())
                old_huber = float(F.huber_loss(old_pred, ht, delta=HUBER_DELTA))
        else:
            old_mse, old_huber = fixed_mse, fixed_huber
        fallback = self.accepted if self.opportunity and isinstance(self.accepted, MLPPrices) else None
        accepted = MLPPrices(model, counts, version, {}, fallback)
        if self.opportunity:
            def scoring(prices):
                preds = torch.tensor(
                    [prices.opportunity_price(r["potion"], r["features"]) for r in held],
                    dtype=torch.float32,
                )
                return (
                    float((preds - ht).square().mean()),
                    float(F.huber_loss(preds, ht, delta=HUBER_DELTA)),
                )

            candidate_mse, candidate_huber = scoring(accepted)
            if fallback is not None:
                old_mse, old_huber = scoring(fallback)
            else:
                old_mse, old_huber = fixed_mse, fixed_huber
        report = dict(
            accepted=math.isfinite(candidate_huber) and candidate_huber < old_huber,
            round=round_number,
            policy_digest=policy_digest,
            held_huber=candidate_huber,
            previous_huber=old_huber,
            fixed_huber=fixed_huber,
            held_mse=candidate_mse,
            previous_mse=old_mse,
            fixed_mse=fixed_mse,
            train=len(taught),
            held=len(held),
            held_seed_groups=sorted(held_groups),
            pairs=len(rows),
        )
        if self.opportunity:
            report["continued_from_round"] = parent_round
            report["optimizer_steps"] = int(optimizer.state[model.layers[-1].bias].get("step", 0))
            fit_path = self.directory / f"fit-state-{round_number:04d}.pt"
            temp = fit_path.with_suffix(".tmp")
            torch.save(dict(potions=list(model.potions), weights=model.state_dict(),
                            optimizer=optimizer.state_dict()), temp)
            temp.replace(fit_path)
        report_path = self.directory / f"fit-{round_number:04d}.json"
        if report["accepted"]:
            accepted.info = report
            # Publish a complete version directory first; a pointer selects one atomic snapshot.
            folder = self.directory / f"version-{version:04d}"
            folder.mkdir(exist_ok=True)
            (folder / "prices.json").write_text(
                json.dumps(accepted.to_json(), allow_nan=False)
            )
            torch.save(
                dict(version=version, optimizer=optimizer.state_dict()),
                folder / "runtime.pt",
            )
            pointer = self.directory / "accepted-version.tmp"
            pointer.write_text(str(version))
            pointer.replace(self.directory / "accepted-version")
            # Compatibility exports; recovery always uses the atomic version pointer.
            self.version = version
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(accepted.to_json()))
            temporary.replace(self.path)
            self.accepted = accepted
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
        return report
