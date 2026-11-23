"""Batched FP32 scoring of already-cleaned rollout frames with frozen source."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys

import orjson


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--cache-tables", action="store_true")
    args = parser.parse_args()
    root, checkpoint = args.root.resolve(), args.checkpoint.resolve()
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    import main as package
    from main.encoding.representation import observation
    from main.network.checkpoint import load_model
    from main.network.policy import prepare_decisions

    if not Path(package.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Teacher imported outside frozen source")
    torch.set_num_threads(4)
    model, vocabulary, manifest = load_model(checkpoint, args.device)
    model.eval()
    observe = partial(observation, cleaned=True, **vocabulary.reading)
    if args.cache_tables:
        from frozen_table_keys import install
        from main.encoding.fields import FieldRow
        from main.encoding.programs import Effect
        from main.play import wire

        install(wire, Effect, FieldRow)
        sent, tables = wire.Sent(0), wire.tables(model, 1)
    output = sys.stdout.buffer

    def send(value):
        output.write(orjson.dumps(value) + b"\n")
        output.flush()

    send(
        dict(
            ready=True,
            source=str(Path(package.__file__).resolve()),
            policy_version=manifest["progress"].get("policy_version"),
        )
    )
    for line in sys.stdin.buffer:
        request = orjson.loads(line)
        try:
            frames = request["frames"]
            result = [None] * len(frames)
            active = [
                i
                for i, frame in enumerate(frames)
                if len(frame["legal"]["candidates"]) > 1
            ]
            if active:
                selected = [frames[i] for i in active]
                observations, prepared = prepare_decisions(
                    vocabulary, selected, observe=observe, tensors=not args.cache_tables
                )
                with torch.inference_mode():
                    if args.cache_tables:
                        if (
                            sum(len(obs.tokens) for obs in observations)
                            <= wire.TOKEN_ROWS // 2
                            and prepared.batch.program_count <= wire.PROGRAM_ROWS // 2
                        ):
                            prepared, _ = wire.unpack(
                                [wire.pack(prepared, observations, sent)], tables
                            )
                        else:
                            parsed = iter(observations)
                            _, prepared = prepare_decisions(
                                vocabulary, selected, observe=lambda _: next(parsed)
                            )
                            prepared = prepared.to(args.device)
                    else:
                        prepared = prepared.to(args.device)
                    *_, distribution = model.choose(
                        prepared,
                        sample=False,
                        temperature=1.0,
                        distributions=True,
                    )
                host = distribution.cpu().tolist()
                for idx, row, encoded in zip(active, host, observations, strict=True):
                    places = {ref: i for i, ref in enumerate(encoded.slot_refs)}
                    result[idx] = {
                        c["candidate_ref"]: row[places[c["decoder_slot_ref"]]]
                        for c in frames[idx]["legal"]["candidates"]
                    }
            for idx, frame in enumerate(frames):
                if result[idx] is None:
                    result[idx] = {
                        frame["legal"]["candidates"][0]["candidate_ref"]: 0.0
                    }
            send(dict(id=request.get("id"), log_probs=result))
        except Exception as exc:
            send(dict(id=request.get("id"), error=f"{type(exc).__name__}: {exc}"))


if __name__ == "__main__":
    main()
