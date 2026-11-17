"""Independent incremental potion MLP; immutable accepted versions and seed-level validation."""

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

FORMAT = "potion-mlp-v1"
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
    def __init__(self, potions):
        super().__init__()
        self.potions = tuple(potions)
        self.lookup = {p: i + 1 for i, p in enumerate(potions)}
        self.embedding = nn.Embedding(len(potions) + 1, 16)
        self.layers = nn.Sequential(
            nn.Linear(len(SLOPES) + len(ACTS) + len(CHARACTERS) + 1 + 4 + 16, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, values, potions):
        return F.softplus(
            self.layers(torch.cat([values, self.embedding(potions)], dim=-1)).squeeze(
                -1
            )
        )

    def encode(self, rows):
        return (
            torch.tensor([vector(r["features"]) for r in rows], dtype=torch.float32),
            torch.tensor([self.lookup.get(r["potion"], 0) for r in rows]),
            torch.tensor([r["target"] for r in rows], dtype=torch.float32),
        )


@dataclass
class MLPPrices:
    model: PotionMLP
    counts: dict
    version: int
    info: dict

    def price(self, potion, fight):
        baseline = costs.FIXED.price(potion, fight)
        if potion in costs.FIXED.free or costs.relief(fight) == costs.RUN_ENDING:
            return baseline
        if self.counts.get(potion, 0) < 4:
            return baseline
        with torch.inference_mode():
            x = torch.tensor([vector(fight_features(fight))], dtype=torch.float32)
            p = torch.tensor([self.model.lookup.get(potion, 0)])
            fitted = float(self.model(x, p)[0])
        return min(baseline * 1.3, max(baseline * 0.7, (baseline + fitted) * 0.5))

    def to_json(self):
        return dict(
            kind=FORMAT,
            feature_schema="entry-summary-hp-v1",
            potions=list(self.model.potions),
            counts=self.counts,
            version=self.version,
            info=self.info,
            weights={
                k: v.detach().cpu().tolist() for k, v in self.model.state_dict().items()
            },
        )

    @classmethod
    def from_json(cls, data):
        if data.get("feature_schema") != "entry-summary-hp-v1":
            raise ValueError("Potion feature schema changed")
        model = PotionMLP(data["potions"])
        model.load_state_dict(
            {
                k: torch.tensor(v, dtype=model.state_dict()[k].dtype)
                for k, v in data["weights"].items()
            },
            strict=True,
        )
        model.eval().requires_grad_(False)
        return cls(model, data["counts"], data["version"], data["info"])

    def describe(self):
        return dict(kind=FORMAT, version=self.version, info=self.info)


class PriceVersions:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "accepted.json"
        pointer = self.directory / "accepted-version"
        self.version = int(pointer.read_text()) if pointer.exists() else 0
        snapshot = self.directory / f"version-{self.version:04d}" / "prices.json"
        self.accepted = (
            MLPPrices.from_json(json.loads(snapshot.read_text()))
            if self.version
            else costs.FIXED
        )

    def snapshot(self, version):
        if version == 0:
            return costs.FIXED
        path = self.directory / f"version-{version:04d}" / "prices.json"
        return MLPPrices.from_json(json.loads(path.read_text()))

    def refresh(self, rows, *, round_number, policy_digest, epochs=20):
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
        if isinstance(self.accepted, MLPPrices):
            model = copy.deepcopy(self.accepted.model).requires_grad_(True)
            version = self.accepted.version + 1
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
                model = PotionMLP(potions)
            version = 1
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
        previous = self.directory / f"version-{self.version:04d}" / "runtime.pt"
        if previous.exists() and isinstance(self.accepted, MLPPrices):
            state = torch.load(previous, weights_only=True, map_location="cpu")
            if state["version"] != self.accepted.version:
                raise ValueError("Potion runtime/version mismatch")
            optimizer.load_state_dict(state["optimizer"])
        x, p, target = model.encode(taught)
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x, p) - target).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        hx, hp, ht = model.encode(held)
        with torch.no_grad():
            candidate = float((model(hx, hp) - ht).square().mean())
        fixed = float(
            np.mean(
                [
                    (costs.FIXED.tiers[costs.tier(r["potion"])] - r["target"]) ** 2
                    for r in held
                ]
            )
        )
        if isinstance(self.accepted, MLPPrices):
            with torch.no_grad():
                old = float((self.accepted.model(hx, hp) - ht).square().mean())
        else:
            old = fixed
        report = dict(
            accepted=math.isfinite(candidate) and candidate < old,
            round=round_number,
            policy_digest=policy_digest,
            held_mse=candidate,
            previous_mse=old,
            fixed_mse=fixed,
            train=len(taught),
            held=len(held),
            held_seed_groups=sorted(held_groups),
            pairs=len(rows),
        )
        report_path = self.directory / f"fit-{round_number:04d}.json"
        if report["accepted"]:
            counts = {p: sum(r["potion"] == p for r in taught) for p in model.potions}
            accepted = MLPPrices(model, counts, version, report)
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
