"""Create a separate checkpoint with the full native public vocabulary."""

import argparse
from pathlib import Path

import torch

from main.encoding.vocabulary import Vocabulary
from main.network import ema
from main.network.checkpoint import checkpoint_files, save_checkpoint, _load_model
from main.network.config import ModelConfig, TrainConfig
from main.network.optim import BootstrapSchedule, build_optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new checkpoint directory")
    torch.set_num_threads(1)
    with checkpoint_files(args.source, model=True) as (manifest, files):
        state = manifest["vocabulary"]
        config = ModelConfig.from_dict(manifest["model"])
        saved = Vocabulary.from_state(state, config, allow_catalog_mismatch=True)
        # Only the migration reader adopts the current catalog. Run all the usual
        # checkpoint and tensor checks on this in-memory manifest.
        model, _, _ = _load_model(dict(manifest, vocabulary=saved.state()), files, "cpu",
                                  allow_legacy_encoding=True, weights="raw")
    count = len(saved.symbols)
    expanded = saved.expanded(alpha_rules=config.asymmetric_value)
    catalog_changed = state.get("mechanism_catalog_sha256") != expanded.state().get("mechanism_catalog_sha256")
    if expanded.digest == saved.digest and not catalog_changed:
        parser.error("the checkpoint already has the current vocabulary and rule encoding")
    with torch.no_grad():
        embeddings = model.encoder.symbol.weight
        # Initialize new symbol rows from the unknown symbol. The expanded
        # reader can also supply new fields and relations to the existing model.
        embeddings[count:len(expanded.symbols)].copy_(embeddings[1])
    progress = manifest.get("progress", {})
    extra = {
        "training_seeds": progress.get("training_seeds", []),
        "validation_seeds": progress.get("validation_seeds", []),
        "source_checkpoint": str(args.source.resolve()),
        "source_updates": progress.get("updates", 0),
        "initialization": "native-vocabulary-expansion",
    }
    training = TrainConfig(**manifest["training"])
    if config.asymmetric_value:
        ema.reset(model)
    optimizer = build_optimizer(model, training)
    scheduler = BootstrapSchedule(
        optimizer,
        training.bootstrap_warmup_updates,
        0,
        table_final_ratio=(
            training.embedding_lr_final / training.embedding_lr
            if training.embedding_lr_final is not None
            else 1.0
        ),
        table_decay_updates=training.embedding_decay_updates,
    )
    save_checkpoint(
        args.output,
        model,
        expanded,
        optimizer=optimizer,
        scheduler=scheduler,
        training=training,
        progress=extra,
    )
    print(f"Expanded {count} to {len(expanded.symbols)} symbols in {args.output}")


if __name__ == "__main__":
    main()
