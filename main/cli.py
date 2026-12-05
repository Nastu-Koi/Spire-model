"""The command line of `python -m main`: the arguments of every command, and the
dispatch to `main/commands.py` with the errors turned into exit statuses."""

import argparse
import json
import os
import random
import sys

import torch

from main.env.protocol import CHARACTERS, FROZEN_CHARACTERS, ProtocolError
from main.env.runtime import configure_runtime
from main.commands import COMMANDS
from main.play.rollout import PRECISIONS
from main.steam import parse_duration

# The seed files no training round is played on: every evaluation and test set.
EXCLUDED_SEEDS = [
    "configs/seeds/seeds-dev-defect-500.json",
    "configs/seeds/seeds-dev.json",
    "configs/seeds/seeds-dev-2000.json",
    "configs/seeds/seeds-final-test.json",
    "data/fight-eval-20261022/seeds.json",
    "data/fight-eval-20261023/seeds.json",
    "configs/dev-a10-six.json",
]


def parser():
    p = argparse.ArgumentParser(
        description="STS2 Full Attention policy: PPO training, evaluation, Steam"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    sub = p.add_subparsers(dest="command", required=True)

    x = sub.add_parser(
        "iterate", help="Train whole-game and combat PPO using the checkpoint’s value architecture"
    )
    x.add_argument("--output", required=True)
    x.add_argument("--checkpoints")
    source = x.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--distill-run", help="Distillation output with rounds.jsonl and matching checkpoints under checkpoints/")
    source.add_argument("--fresh-dense", action="store_true", help="Train six-character A10 PPO from random weights with dense progress rewards")
    x.add_argument("--config")
    x.add_argument("--learning-rates")
    x.add_argument("--denoise", action="store_true", help="Resume PPO with half the learning rates and double the effective batch")
    x.add_argument(
        "--allow-low-value-ev",
        action="store_true",
        help="Start with a calibrated value head whose finite held-out EV is below 0.1",
    )
    duration = x.add_mutually_exclusive_group(required=True)
    duration.add_argument("--iterations", type=int, help="Stop after this total number of rounds")
    duration.add_argument("--forever", action="store_true", help="Run A10 two-chain PPO without a round limit")
    x.add_argument("--seed-root", required=True)
    x.add_argument("--characters", nargs="+", choices=CHARACTERS, help="Default for a new run: all six")
    x.add_argument("--runs-per-character", type=int, help="Default for a new run: 320")
    x.add_argument(
        "--character-runs",
        nargs="+",
        help="Per-wave run counts by character for two-chain PPO, e.g. Fool=36 Ironclad=12",
    )
    x.add_argument("--ascension", type=int, help="Default 10 for a new run, otherwise resume at the saved ascension")
    x.add_argument("--exclude-seeds", nargs="*", default=EXCLUDED_SEEDS)
    x.add_argument("--workers", type=int, default=64)
    x.add_argument("--processes", type=int)
    x.add_argument("--max-steps", type=int, default=10000)
    x.add_argument("--engine-root")
    x.add_argument(
        "--native-rust",
        action="store_true",
        help="Use the in-process Rust simulator + encoder pool (equivalent to --engine-root native-rust)",
    )
    x.add_argument("--batch", type=int, default=1024)
    x.add_argument("--window-shards", type=int, default=8)
    x.add_argument("--clip", type=float, default=0.2)
    x.add_argument("--kl", type=float, default=0.1)
    x.add_argument(
        "--fight-groups",
        type=int,
        help="Initial distinct entries (default 64); fresh groups fill the natural macro target",
    )
    x.add_argument("--archive-every", type=int, default=20)
    x.add_argument("--price-every", type=int)
    x.add_argument("--price-pairs", type=int)
    x.add_argument("--fight-macro-ratio", type=float)
    x.add_argument("--outside-pg-scale", type=float)
    x.add_argument(
        "--no-split-phase-heads",
        action="store_true",
        help="Keep one shared query/key action head instead of cloning combat/outside heads",
    )
    x.add_argument(
        "--dev-seeds",
        help="Fixed development seeds (six characters × 100 for the A10 mainline)",
    )
    x.add_argument("--eval-every", type=int, default=20)
    x.add_argument(
        "--async-actor-gpus",
        help="Comma-separated physical GPU ids for the async Actor process group (e.g. 4,5,6 or 0)",
    )
    x.add_argument(
        "--async-learner-gpus",
        help="Comma-separated physical GPU ids for the async Learner process group (e.g. 7 or 0)",
    )
    x.add_argument(
        "--async-max-lag",
        type=int,
        default=1,
        help="Maximum PPO round staleness allowed ahead of Learner in async mode (default 1)",
    )
    x.add_argument(
        "--async-actor-workers",
        type=int,
        help="Override engine workers per Actor rank in async mode (defaults to --workers)",
    )

    x = sub.add_parser(
        "distill",
        help="Distill frozen public policies and warm the student value heads",
    )
    x.add_argument("--output", required=True)
    x.add_argument("--checkpoints", required=True)
    x.add_argument("--teachers", required=True, help="Directory of frozen teachers")
    x.add_argument(
        "--teacher-transport", choices=("legacy", "clean", "wire", "parallel"), default="legacy",
        help="Frozen adapter (parallel uses CPU rollout and encoding workers with GPU scoring)",
    )
    x.add_argument("--profile", default="configs/rtxpro6000.json")
    x.add_argument("--learning-rates", help="JSON rates for new or resumed distillation")
    x.add_argument("--rounds", type=int, default=20)
    x.add_argument("--target-win-rate", type=float,
                   help="Evaluate student at --rounds, then every ten rounds until this win rate is reached")
    x.add_argument("--greedy-teacher-from-round", type=int,
                   help="Choose the teacher's top action on teacher-executed training games starting at this round")
    x.add_argument(
        "--teacher-only-from-round", type=int,
        help="Use only teacher-executed policy rollouts from this round onward",
    )
    x.add_argument("--runs", type=int, default=192, help="Whole games per character")
    x.add_argument(
        "--characters", nargs="+", choices=FROZEN_CHARACTERS, default=list(FROZEN_CHARACTERS)
    )
    x.add_argument("--ascension", type=int, default=10)
    x.add_argument("--workers", type=int, default=64)
    x.add_argument("--seed-root", required=True)
    x.add_argument("--exclude-seeds", nargs="*", default=EXCLUDED_SEEDS)
    x.add_argument("--held-runs", type=int, default=48)
    x.add_argument("--eval-every", type=int, default=1,
                   help="Run held-out student rollout evaluation every N rounds (always runs on final round)")
    x.add_argument(
        "--policy-only",
        action="store_true",
        help="Train policy KL only during distillation; defer value head warmup to `warmup-value`",
    )

    x = sub.add_parser(
        "warmup-value",
        help="Warm up the privileged dual value heads and aux_combat on 32k six-character decisions with a hard EV gate",
    )
    x.add_argument("--checkpoint", required=True)
    x.add_argument("--output", required=True)
    x.add_argument("--save-checkpoint", help="Destination checkpoint path (default: <output>/calibrated)")
    x.add_argument("--seed-root", required=True)
    x.add_argument("--characters", nargs="+", choices=CHARACTERS, default=list(CHARACTERS))
    x.add_argument("--ascension", type=int, default=10)
    x.add_argument("--target-decisions", type=int, default=32768)
    x.add_argument("--runs-per-wave", type=int, default=32, help="Games per character per warmup sampling wave")
    x.add_argument("--held-runs", type=int, default=16, help="Independent held-out games per character")
    x.add_argument("--phase", choices=("dense", "terminal"), default="dense",
                   help="Phase 1 dense progress rewards or Phase 2 signed terminal ±1")
    x.add_argument("--reset-critic", action="store_true", help="Reinitialize value_head weights before warmup")
    x.add_argument("--min-outside-ev", type=float, default=0.30)
    x.add_argument("--min-combat-ev", type=float, default=0.25)
    x.add_argument("--allow-low-value-ev", action="store_true")
    x.add_argument("--workers", type=int, default=64)
    x.add_argument("--engine-root")
    x.add_argument(
        "--native-rust",
        action="store_true",
        help="Use the in-process Rust simulator + encoder pool (equivalent to --engine-root native-rust)",
    )
    x.add_argument("--exclude-seeds", nargs="*", default=EXCLUDED_SEEDS)

    x = sub.add_parser(
        "evaluate",
        help="The policy plays greedily on fixed seeds; report.json in the output",
    )
    x.add_argument("--checkpoint", required=True)
    x.add_argument(
        "--seeds",
        required=True,
        help="JSON mapping the characters to evaluate to disjoint seed lists",
    )
    x.add_argument("--weights", choices=("raw", "ema"), default="raw")
    x.add_argument("--limit", type=int, help="Seeds per character, the leading ones")
    x.add_argument(
        "--ascension",
        type=int,
        help="Play the runs at this ascension; default the checkpoint's",
    )
    x.add_argument(
        "--precision",
        choices=sorted(PRECISIONS),
        help="Precision of the network's global layers: bf16 (autocast) or fp32; default the checkpoint's",
    )
    x.add_argument("--engine-root")
    x.add_argument(
        "--native-rust",
        action="store_true",
        help="Use the in-process Rust simulator + encoder pool (equivalent to --engine-root native-rust)",
    )
    x.add_argument("--output", required=True)
    x.add_argument("--max-steps", type=int, default=10000)
    x.add_argument(
        "--workers",
        type=int,
        default=48,
        help="Concurrent engine processes sharing batched GPU inference (about 280 MB of memory each)",
    )
    x.add_argument(
        "--processes", type=int, help="Sampling processes; one per engine by default"
    )

    x = sub.add_parser(
        "compare",
        help="Report one or two evaluation directories: every character, the five together and the "
        "first seeds of every character; two are paired seed by seed with sign tests",
    )
    x.add_argument("directories", nargs="+", help="Output directories of `evaluate`")
    x.add_argument(
        "--head",
        type=int,
        default=60,
        help="Seeds per character of the leading subset reported beside the whole",
    )
    x = sub.add_parser(
        "fight-set",
        help="Draw a fight evaluation set from a directory of entry saves: normal, elite and boss "
        "3:4:4, evenly within each kind, seeded by --root",
    )
    x.add_argument(
        "--sources",
        required=True,
        nargs="+",
        help="Directories of entry saves, each naming its run's character, seed and ascension",
    )
    x.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="Selections (selection.json of entry_battles) whose fights the set leaves out",
    )
    x.add_argument("--count", type=int, default=440, help="Fights of the set")
    x.add_argument("--root", required=True, help="What the draws are seeded by")
    x.add_argument(
        "--output",
        required=True,
        help="New directory of the set: fights.json, seeds.json and saves/",
    )
    x = sub.add_parser(
        "fight-eval",
        help="Play every fight of a fight evaluation set greedily from its entry save to its end; "
        "report the cost by kind of fight and, against the solver's fights, the gap and the "
        "table of behavior",
    )
    x.add_argument("--checkpoint", required=True)
    x.add_argument(
        "--fights",
        required=True,
        help="Directory of the fight evaluation set (fight-set)",
    )
    x.add_argument(
        "--solver",
        help="Output of `spire_codex_data.entry_battles run` on the set; the set's solver/ if it has one",
    )
    x.add_argument(
        "--precision",
        choices=sorted(PRECISIONS),
        help="Precision of the network's global layers: bf16 (autocast) or fp32; default the checkpoint's",
    )
    x.add_argument(
        "--per-kind",
        type=int,
        help="Play only the first this many fights of each kind: a trial",
    )
    x.add_argument(
        "--characters",
        nargs="+",
        choices=CHARACTERS,
        metavar="CHARACTER",
        help="Play only the set's fights of these characters",
    )
    x.add_argument("--engine-root")
    x.add_argument(
        "--native-rust",
        action="store_true",
        help="Use the in-process Rust simulator + encoder pool (equivalent to --engine-root native-rust)",
    )
    x.add_argument(
        "--output",
        required=True,
        help="New directory: fights.jsonl, metadata.json, report.json, report.txt",
    )
    x.add_argument("--max-steps", type=int, default=10000)
    x.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent engine processes sharing batched GPU inference (about 280 MB of memory each); "
        "8 by default, half the training machine's physical cores",
    )
    x.add_argument(
        "--processes", type=int, help="Sampling processes; one per engine by default"
    )
    x = sub.add_parser(
        "fight-compare",
        help="Report fight evaluations again from their fights: one against the solver's fights, "
        "two of the same set also fight by fight",
    )
    x.add_argument("results", nargs="+", help="Output directories of fight-eval")
    x.add_argument(
        "--fights", help="The set's directory; the first evaluation's by default"
    )
    x.add_argument(
        "--solver",
        help="Output of `entry_battles run` on the set; the set's solver/ if it has one",
    )
    x.add_argument(
        "--text", action="store_true", help="Print the tables instead of the JSON"
    )
    x = sub.add_parser(
        "play-steam", help="Control a running Steam game through the SpireTakeover mod"
    )
    x.add_argument("--checkpoint", required=True)
    x.add_argument("--bridge-dir", required=True)
    x.add_argument(
        "--run-for",
        type=parse_duration,
        help="How long to stay beside the game, such as 8h, 45m or 90s; default until interrupted",
    )
    x.add_argument(
        "--request-timeout",
        type=float,
        default=120,
        help="Seconds to wait for the game to answer one bridge request",
    )
    x.add_argument(
        "--max-decisions",
        type=int,
        help="Stop after this many decisions; default no limit",
    )
    return p


def main(argv=None):
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser().parse_args(raw_argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        if args.command == "iterate" and (args.async_actor_gpus or args.async_learner_gpus):
            if not (args.async_actor_gpus and args.async_learner_gpus):
                raise ValueError("Both --async-actor-gpus and --async-learner-gpus are required for async PPO")
            if args.async_max_lag < 1:
                raise ValueError("--async-max-lag must be >= 1")
            from main.async_ppo import ENV_ROLE, launch_supervisor, parse_gpu_list

            if ENV_ROLE not in os.environ:
                actor_gpus = parse_gpu_list(args.async_actor_gpus)
                learner_gpus = parse_gpu_list(args.async_learner_gpus)
                return launch_supervisor(raw_argv, actor_gpus=actor_gpus, learner_gpus=learner_gpus)
        runtime = configure_runtime(args.device, threads=args.threads)
        return COMMANDS[args.command](args, runtime) or 0
    except KeyboardInterrupt:
        return 130
    except (ProtocolError, ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
