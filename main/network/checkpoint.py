"""Atomic directory checkpoints with model, optimizer, and RNG state."""

import ctypes
import json
import os
import random
import shutil
import sys
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
import numpy as np

from main.encoding import rules
from main.network.config import ModelConfig, TrainConfig
from main.network import ema
from main.network.model import PolicyNetwork
from main.encoding.representation import encoding_version
from main.encoding.vocabulary import Vocabulary
from main.network.optim import TRAINING_VERSION
from main.env.public_history import HISTORY_VERSION, require_history_version

# Training runs keep their records under `runs/` and their checkpoints under
# `checkpoints/`, both relative to the working directory (the repository root).
RUNS, CHECKPOINTS = Path("runs"), Path("checkpoints")
PHASE_TRAINING_VERSION = "phase-private-ppo-v3"


def checkpoints_for(output, checkpoints=None):
    """The directory a training run with output `output` saves its checkpoints in:
    `checkpoints` when given, else `checkpoints/` followed by the output's path under
    `runs/`. An output outside `runs/` names its own; none may lie under `runs/`."""
    if checkpoints is None:
        resolved, runs = Path(output).resolve(), RUNS.resolve()
        if resolved == runs or not resolved.is_relative_to(runs):
            raise ValueError(f"{output} is not under {RUNS}/: pass --checkpoints")
        return CHECKPOINTS / resolved.relative_to(runs)
    if Path(checkpoints).resolve().is_relative_to(RUNS.resolve()):
        raise ValueError(f"Checkpoints are not kept under {RUNS}/: {checkpoints}")
    return Path(checkpoints)


def distill_start(directory, characters, ascension):
    """Choose the best admitted student, then a student eligible for head calibration."""
    directory = Path(directory)
    models = checkpoints_for(directory)
    admitted, calibrate = [], []
    for line in (directory / "rounds.jsonl").read_text().splitlines(keepends=True):
        if not line.endswith("\n"):
            continue
        row = json.loads(line)
        gate = row["value_gate"]
        if not gate or gate["ascension"] != ascension or set(gate["seeds"]) != set(characters):
            continue
        number = row["round"]
        path = models / f"round-{number:04d}"
        if not (path / "manifest.json").is_file():
            continue
        option = (row["kd"]["kl"], number, path)
        if "Fool" in characters:
            from main.env.value_boundaries import VALUE_TARGET_VERSION
            ev = gate.get("ev_by_phase", {})
            if (gate.get("value_target_version") == VALUE_TARGET_VERSION and gate["passed"] and gate.get("parity")
                    and all((ev.get(k) or 0.) >= .1 for k in ("combat", "outside"))):
                admitted.append(option)
            continue
        if gate["passed"] and gate["student"] and gate["explained"] >= 0.1:
            admitted.append(option)
        elif (directory / f"value-held-{number:04d}" / "summary.json").is_file():
            outcomes = json.loads(
                (directory / f"value-held-{number:04d}" / "summary.json").read_text()
            )["run"]["outcomes"]
            if outcomes.get("win") and outcomes.get("loss"):
                calibrate.append(option)
    if not admitted and not calibrate:
        raise ValueError("No matching student checkpoint has a passed value gate or both wins and losses")
    return min(admitted or calibrate)[2]


def archive_checkpoint(source, destination):
    """Publish an immutable epoch snapshot without duplicating its tensor files."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(
            "Epoch checkpoint already exists; use a new output directory"
        )
    stage = destination.with_name(destination.name + ".staging-" + uuid.uuid4().hex)
    try:
        shutil.copytree(source, stage, copy_function=os.link)
        stage.rename(destination)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def save_checkpoint(
    path,
    model,
    vocabulary,
    optimizer=None,
    scheduler=None,
    *,
    training=None,
    progress=None,
    overwrite=False,
    auxiliary=None,
):
    if auxiliary is None and optimizer is not None:
        head_optimizer = getattr(model, "value_optimizer", None)
        if head_optimizer is None:
            head_optimizer = torch.optim.AdamW(
                model.value_head.parameters(), lr=2e-4, weight_decay=0.01
            )
        auxiliary = dict(
            value_optimizer=head_optimizer.state_dict(),
            value_steps=getattr(model, "value_steps", 0),
        )
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            "Use a new checkpoint directory; existing checkpoints are immutable"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + ".staging-" + uuid.uuid4().hex)
    stage.mkdir()
    try:
        manifest = {
            "format": 1,
            "encoding_version": encoding_version(model.config.architecture_version),
            "training_version": PHASE_TRAINING_VERSION if model.config.asymmetric_value else TRAINING_VERSION,
            "public_history_version": HISTORY_VERSION,
            "model": asdict(model.config),
            "vocabulary": vocabulary.state(),
            "rules": rules.digest(model.config.asymmetric_value),
            "training": asdict(training or TrainConfig()),
            "progress": {"reward_version": model.config.reward_version, **(progress or {})},
            "torch_version": str(torch.__version__),
        }
        if model.config.monster_behavior:
            from main.encoding import behavior

            manifest["monster_behavior_rules"] = behavior.digest()
            if model.config.architecture_version >= 7:
                manifest["monster_forecast_rules"] = behavior.forecast_digest(alpha=model.config.asymmetric_value)
        torch.save(model.state_dict(), stage / "weights.pt")
        manifest["weights"] = ["weights.pt"]
        if model.config.asymmetric_value:
            if getattr(model, "ema", None) is None:
                ema.reset(model)
            torch.save(model.ema, stage / "ema.pt")
            manifest["ema"] = "ema.pt"
        if optimizer:
            torch.save(optimizer.state_dict(), stage / "optimizer.pt")
            manifest["optimizer"] = "optimizer.pt"
        torch.save(
            {
                "torch": torch.get_rng_state(),
                "python": random.getstate(),
                "numpy": [
                    np.random.get_state()[0],
                    np.random.get_state()[1].tolist(),
                    *np.random.get_state()[2:],
                ],
                "cuda": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                ),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "auxiliary": auxiliary or {},
                "training": asdict(training or TrainConfig()),
            },
            stage / "runtime.pt",
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if path.exists():
            # Linux renameat2 exchanges two directories atomically: readers always
            # see a complete current checkpoint, even if the process is killed.
            libc = ctypes.CDLL(None, use_errno=True)
            if sys.platform == "darwin":
                exchange = libc.renamex_np
                exchange.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
                result = exchange(
                    os.fsencode(stage), os.fsencode(path), 2
                )  # RENAME_SWAP
            else:
                exchange = libc.renameat2
                exchange.argtypes = [
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_uint,
                ]
                result = exchange(-100, os.fsencode(stage), -100, os.fsencode(path), 2)
            if result != 0:
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code), str(path))
            shutil.rmtree(stage)
        else:
            stage.rename(path)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


@contextmanager
def checkpoint_files(path, *, model=False, ema=False, optimizer=False, runtime=False):
    """Open all requested members of one publication before deserializing tensors.

    The publisher unlinks the old members immediately after exchanging directories.
    If it wins during acquisition, discard every handle and try the new generation.
    Once opened, the files survive both the rename and the unlink.
    """
    path = Path(path)
    while True:
        with ExitStack() as stack:
            if os.open in os.supports_dir_fd:
                directory = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                stack.callback(os.close, directory)
                generation = os.fstat(directory)

                def opener(name, flags):
                    return os.open(name, flags, dir_fd=directory)
            else:
                generation = path.stat()

                def opener(name, flags):
                    return os.open(path / name, flags)

            try:
                manifest_file = stack.enter_context(open("manifest.json", "rb", opener=opener))
                manifest = json.load(manifest_file)
                names = list(manifest.get("weights", ())) if model else []
                if ema and manifest.get("ema"):
                    names.append(manifest["ema"])
                if optimizer and manifest.get("optimizer"):
                    names.append(manifest["optimizer"])
                if runtime:
                    names.append("runtime.pt")
                files = {name: stack.enter_context(open(name, "rb", opener=opener)) for name in names}
            except FileNotFoundError:
                if not os.path.samestat(generation, path.stat()):
                    continue
                raise
            if os.open not in os.supports_dir_fd and not os.path.samestat(generation, path.stat()):
                continue
            yield manifest, files
            return


def load_model(path, device="cpu", *, allow_legacy_encoding=False, weights="raw"):
    if weights not in ("raw", "ema"):
        raise ValueError("weights must be raw or ema")
    with checkpoint_files(path, model=True, ema=weights == "ema") as (manifest, files):
        return _load_model(manifest, files, device, allow_legacy_encoding, weights)


def _load_model(manifest, files, device, allow_legacy_encoding, weights):
    if manifest.get("format") != 1:
        raise ValueError("Unsupported checkpoint format")
    require_history_version(manifest.get("public_history_version"))
    if (
        manifest.get("encoding_version") != encoding_version(manifest.get("model", {}).get("architecture_version"))
        and not allow_legacy_encoding
    ):
        raise ValueError(
            "Checkpoint input encoding changed; load it with weights_only=True to start a new run from its weights"
        )
    if manifest.get("rules") != rules.digest(manifest["model"].get("asymmetric_value", False)):
        raise ValueError("Checkpoint was trained with different rule text")
    if "ascension" not in manifest.get("training", {}):
        raise ValueError(
            "Checkpoint has no declared ascension; do not infer a new default"
        )
    config = ModelConfig.from_dict(manifest["model"])
    if config.asymmetric_value and manifest.get("training_version") != PHASE_TRAINING_VERSION:
        raise ValueError("Checkpoint uses the retired privileged critic; initialize the cross-attention model in a new run")
    if config.monster_behavior:
        from main.encoding import behavior

        if manifest.get("monster_behavior_rules") != behavior.digest():
            raise ValueError("Checkpoint monster behavior rules changed")
        if config.architecture_version >= 7 and manifest.get("monster_forecast_rules") != behavior.forecast_digest(alpha=config.asymmetric_value):
            raise ValueError("Checkpoint monster forecast rules changed")
    # Allocate once on the destination without a second full CPU model.
    with torch.device("meta"):
        model = PolicyNetwork(config)
    model.to_empty(device=device)
    expected = set(model.state_dict())
    loaded = set()
    for name in manifest["weights"]:
        shard = torch.load(files[name], map_location=device, weights_only=True)
        if loaded & shard.keys() or not shard.keys() <= expected:
            raise ValueError("Duplicate or unexpected checkpoint tensors")
        model.load_state_dict(shard, strict=False)
        loaded.update(shard)
        del shard
    if loaded != expected:
        raise ValueError("Checkpoint is missing model tensors")
    if weights == "ema":
        if not manifest.get("ema"):
            raise ValueError("Checkpoint has no EMA weights")
        model.load_state_dict(ema_module.read(files[manifest["ema"]], model))
    # Public schema symbols added since the checkpoint was saved take spare rows; every old
    # ID stays. Every reader of the checkpoint (a resumed run, its KL reference, evaluation)
    # expands it the same way, so they share one table and its digest.
    # Changing how rules are read, like expanding the native catalog, requires
    # explicit migration. Inference and strict resume use the saved reader.
    saved = Vocabulary.from_state(manifest["vocabulary"], config)
    return model, saved.expanded(native=False, shared_effects=saved.shared_effects,
                                 combat_piles_only=saved.combat_piles_only), manifest


def restore_training(path, optimizer, scheduler=None):
    with checkpoint_files(path, optimizer=True, runtime=True) as (manifest, files):
        return _restore_training(manifest, files, optimizer, scheduler)


def _restore_training(manifest, files, optimizer, scheduler):
    if manifest.get("format") != 1 or "optimizer" not in manifest:
        raise ValueError("Checkpoint has no optimizer state")
    if manifest.get("training_version") != (PHASE_TRAINING_VERSION if manifest["model"].get("asymmetric_value") else TRAINING_VERSION):
        raise ValueError(
            "Checkpoint optimizer/loss version changed; load it with weights_only=True to start a new run from its weights"
        )
    if manifest.get("encoding_version") != encoding_version(manifest.get("model", {}).get("architecture_version")):
        raise ValueError(
            "Checkpoint input encoding changed; load it with weights_only=True to start a new run from its weights"
        )
    require_history_version(manifest.get("public_history_version"))
    runtime = torch.load(files["runtime.pt"], map_location="cpu", weights_only=True)
    if runtime.get("training") != manifest["training"]:
        raise ValueError(
            "Checkpoint training configuration conflicts with saved runtime; load it with weights_only=True to start a new run from its weights"
        )
    restored = torch.load(
        files[manifest["optimizer"]], map_location="cpu", weights_only=True
    )
    current = optimizer.param_groups
    hybrid = set(restored) == {"adamw", "muon"}
    adamw = restored["adamw"] if hybrid else restored
    muon = restored["muon"]["param_groups"] if hybrid else []
    groups = adamw["param_groups"] + muon
    # A strict resume restores its original groups. It must never swallow requested
    # settings; the rates are the run's own (`network.config.LearningRates`).
    keys = ("name", "weight_decay", "betas", "eps", "momentum", "ns_steps")
    if len(groups) != len(current) or any(
        len(old["params"]) != len(new["params"])
        or any(old.get(k) != new.get(k) for k in keys)
        for old, new in zip(groups, current)
    ):
        raise ValueError(
            "Optimizer configuration differs from checkpoint; load it with weights_only=True to start a new run from its weights"
        )
    schedule = None
    if scheduler:
        # Validate the schedule before changing any optimizer or RNG state.
        if runtime["scheduler"] is None:
            raise ValueError(
                "Checkpoint has no schedule state; load it with weights_only=True to start a new run from its weights"
            )
        schedule = dict(runtime["scheduler"])
        scheduler.check(schedule)
    # Delegate dtype/device restoration to the actual optimizer, including Muon.
    optimizer.load_state_dict(restored)
    torch.set_rng_state(runtime["torch"])
    random.setstate(runtime["python"])
    if "numpy" not in runtime:
        raise ValueError("Checkpoint lacks NumPy RNG state")
    n = runtime["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    if runtime["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(runtime["cuda"])
    if scheduler:
        scheduler.load_state_dict(schedule)
    return manifest["progress"]
