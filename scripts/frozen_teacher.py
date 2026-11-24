"""Standalone JSON-lines adapter; deliberately imports only the selected frozen source."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    root = args.root.resolve()
    checkpoint = args.checkpoint.resolve()
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    import main as package
    from frozen_teacher_view import observation
    from main.network.checkpoint import load_model
    from main.network.policy import prepare_decisions

    if not Path(package.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Teacher imported outside frozen source")
    torch.set_num_threads(4)
    model, vocabulary, manifest = load_model(checkpoint, args.device)
    model.eval()
    observe = partial(observation, **vocabulary.reading)
    print(
        json.dumps(
            {
                "ready": True,
                "source": str(Path(package.__file__).resolve()),
                "policy_version": manifest["progress"].get("policy_version"),
            }
        ),
        flush=True,
    )
    for line in sys.stdin:
        request = json.loads(line)
        try:
            frames = request["frames"]
            result = [None] * len(frames)
            active = [
                i for i, f in enumerate(frames) if len(f["legal"]["candidates"]) > 1
            ]
            if active:
                observations, prepared = prepare_decisions(
                    vocabulary, [frames[i] for i in active], observe=observe
                )
                with torch.inference_mode():
                    *_, distribution = model.choose(
                        prepared.to(args.device),
                        sample=False,
                        temperature=1.0,
                        distributions=True,
                    )
                distribution = distribution.cpu()
                for row, index in enumerate(active):
                    obs = observations[row]
                    result[index] = {
                        c["candidate_ref"]: float(
                            distribution[
                                row, obs.slot_refs.index(c["decoder_slot_ref"])
                            ]
                        )
                        for c in frames[index]["legal"]["candidates"]
                    }
            for index, frame in enumerate(frames):
                if result[index] is None:
                    result[index] = {
                        frame["legal"]["candidates"][0]["candidate_ref"]: 0.0
                    }
            print(
                json.dumps(
                    {"id": request.get("id"), "log_probs": result}, allow_nan=False
                ),
                flush=True,
            )
        except Exception as exc:
            print(
                json.dumps(
                    {"id": request.get("id"), "error": f"{type(exc).__name__}: {exc}"}
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
