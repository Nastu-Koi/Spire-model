"""Create a separate checkpoint with the full native public vocabulary."""

import argparse
from pathlib import Path

import torch

from main.encoding.vocabulary import Vocabulary
from main.learn.trainer import Learner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new checkpoint directory")
    torch.set_num_threads(1)
    learner, manifest = Learner.load(args.source, "cpu", weights_only=True)
    saved = Vocabulary.from_state(manifest["vocabulary"], learner.model.config)
    count = len(saved.symbols)
    expanded = saved.expanded(alpha_rules=learner.model.config.asymmetric_value)
    if expanded.digest == saved.digest:
        parser.error("the checkpoint already has the current vocabulary and rule encoding")
    with torch.no_grad():
        embeddings = learner.model.encoder.symbol.weight
        # Initialize new symbol rows from the unknown symbol. The expanded
        # reader can also supply new fields and relations to the existing model.
        embeddings[count:len(expanded.symbols)].copy_(embeddings[1])
    learner.vocabulary = expanded
    if learner.model.config.asymmetric_value:
        from main.network import ema
        ema.reset(learner.model)
    learner.checkpoint_metadata.pop("value_gate", None)
    learner.save(args.output, extra={"initialization": "native-vocabulary-expansion"})
    print(f"Expanded {count} to {len(expanded.symbols)} symbols in {args.output}")


if __name__ == "__main__":
    main()
