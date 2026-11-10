"""The command line of `python -m main`: the arguments of every command, and the
dispatch to `main/commands.py` with the errors turned into exit statuses."""

import argparse
import json
import random
import sys

import torch

from main.env.protocol import CHARACTERS, ProtocolError
from main.env.runtime import configure_runtime
from main.commands import COMMANDS
from main.play.rollout import PRECISIONS
from main.steam import parse_duration


# The seed files no training round is played on: every evaluation and test set.
EXCLUDED_SEEDS = ["runs/bootstrap-20261008/eval-a0/seeds-dev-defect-500.json", "runs/bootstrap-20261008/eval-a0/seeds-dev.json",
                  "runs/bootstrap-20261008/eval-a0/seeds-dev-2000.json", "runs/bootstrap-20261008/eval-a0/seeds-final-test.json",
                  "data/fight-eval-20261022/seeds.json", "data/fight-eval-20261023/seeds.json"]


def parser():
    p = argparse.ArgumentParser(description="STS2 Full Attention policy: PPO training, evaluation, Steam")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    sub = p.add_subparsers(dest="command", required=True)

    x = sub.add_parser("iterate", help="The training's rounds: pretraining rounds, then outside and fight rounds "
                                       "by turns, or joint rounds (main/iterate.py); goes on from where it stopped")
    x.add_argument("--output", required=True, help="Directory of the run's records, under runs/")
    x.add_argument("--checkpoints", help="Directory of its policies; checkpoints/ plus the output's path under runs/")
    x.add_argument("--checkpoint", required=True, help="The policy the first round starts from")
    x.add_argument("--config", help="A training profile in place of the checkpoint's")
    x.add_argument("--learning-rates", help="A file of learning rates by parameter group")
    x.add_argument("--iterations", type=int, required=True, help="Rounds the output is brought to")
    x.add_argument("--seed-root", required=True)
    x.add_argument("--characters", nargs="+", choices=CHARACTERS, default=list(CHARACTERS), metavar="CHARACTER")
    x.add_argument("--runs-per-character", type=int, default=192)
    x.add_argument("--ascension", type=int, default=9)
    x.add_argument("--exclude-seeds", nargs="*", default=EXCLUDED_SEEDS)
    x.add_argument("--workers", type=int, default=64)
    x.add_argument("--processes", type=int)
    x.add_argument("--max-steps", type=int, default=10000)
    x.add_argument("--engine-root")
    x.add_argument("--batch", type=int, default=1024, help="Macro-actions of an optimizer step")
    x.add_argument("--window-shards", type=int, default=8)
    x.add_argument("--clip", type=float, default=0.2)
    x.add_argument("--kl", type=float, default=0.1)
    x.add_argument("--warmup", type=int, default=4, help="Pretraining rounds")
    x.add_argument("--lam", type=float, default=0.99, help="GAE's λ")
    x.add_argument("--outside-rounds", type=int, default=15)
    x.add_argument("--fight-rounds", type=int, default=5)
    x.add_argument("--fight-groups", type=int, default=600)
    x.add_argument("--no-fight-reward-to-go", action="store_true",
                   help="Credit a fight's decisions with the whole fight's cost, not its cost from them on")
    x.add_argument("--potion-prices",
                   help="A price table a fit wrote (main/learn/potion_prices.py) the fights cost at; fixed without")
    x.add_argument("--joint", action="store_true",
                   help="Every round after the pretraining a joint round: whole runs and fight groups of their "
                        "fights, one update of both; --outside-rounds and --fight-rounds do not apply")
    x.add_argument("--fight-kl", type=float,
                   help="The fight decisions' KL coefficient; by default --kl in a joint round, 0 in a fight round")
    x.add_argument("--no-fight-gradient", action="store_true",
                   help="With --joint: the fight decisions are not pushed by their advantages, only held at the "
                        "distributions they were drawn from by their KL (--fight-kl)")
    x.add_argument("--phase-weights", choices=("group", "even"), default="group",
                   help="How an update weighs a wave's decisions: every (character, phase) group the same share, "
                        "or every decision alike")
    x.add_argument("--archive-every", type=int, default=5, help="A joint round's archive stays every this many rounds")
    x.add_argument("--value-vocabulary", help="A checkpoint whose vocabulary and sizes the value network reads in")
    x.add_argument("--value-config", help="The value network's training profile; --config without it")

    x = sub.add_parser("value-pretrain", help="Pretrain the value network on the pretraining rounds; "
                                              "exit status 3 when it does not pass its gate")
    x.add_argument("--output", required=True)
    x.add_argument("--checkpoints")
    x.add_argument("--checkpoint", required=True)
    x.add_argument("--config")
    x.add_argument("--rounds", type=int, required=True, help="The rounds there are: 0 up to this")
    x.add_argument("--held-out", type=int, default=1)
    x.add_argument("--check-every", type=int, default=1, help="Rounds of data between checks")
    x.add_argument("--passes", type=int, default=3)
    x.add_argument("--patience", type=int, default=3, help="Checks without a gain that end it")
    x.add_argument("--gate", type=float, default=0.1, help="The explained variance held out it must reach")
    x.add_argument("--margin", type=float, default=0.03, help="How far above the line of state summaries it must be")
    x.add_argument("--value-vocabulary")
    x.add_argument("--value-config")
    x.add_argument("--value-init", help="Another run's value network (its current.pt) to start from")

    x = sub.add_parser("distill", help="Distil a structure-4 student from one or two source networks (main/distill.py)")
    x.add_argument("--output", required=True)
    x.add_argument("--checkpoints", required=True)
    x.add_argument("--outside", required=True, help="The source of the decisions outside fights")
    x.add_argument("--fights", required=True, help="The source of the decisions inside fights")
    x.add_argument("--profile", default="configs/rtxpro6000-450m.json")
    x.add_argument("--rounds", type=int, default=1)
    x.add_argument("--runs", type=int, default=192, help="Runs of each character a round")
    x.add_argument("--characters", nargs="+", choices=CHARACTERS, default=list(CHARACTERS), metavar="CHARACTER")
    x.add_argument("--ascension", type=int, default=9)
    x.add_argument("--workers", type=int, default=64)
    x.add_argument("--seed-root", required=True)
    x.add_argument("--exclude-seeds", nargs="*", default=EXCLUDED_SEEDS)
    x.add_argument("--data", help="Where the rounds' runs are (the output's otherwise): runs found there are reused")
    x.add_argument("--keep", action="store_true", help="Keep each round's runs")
    x.add_argument("--muon-lr", type=float, help="A new student's Muon rate (the profile's otherwise)")
    x.add_argument("--held-runs", type=int, default=48, help="Runs of each character in the fixed held-out round")
    x.add_argument("--patience", type=int, default=3, help="Rounds without improvement before the decay")
    x.add_argument("--tolerance", type=float, default=0.005, help="Relative improvement that counts")
    x.add_argument("--decay-fraction", type=float, default=0.15, help="Decay length, a share of the updates made")
    x.add_argument("--no-decay", action="store_true", help="Never start the decay")
    x.add_argument("--keep-checkpoints", type=int, default=2)
    x.add_argument("--warmup", type=int, help="A new student's warmup updates (the profile's otherwise)")
    x.add_argument("--check-sources", help="A kept round: score the sources on their own runs")

    x = sub.add_parser("evaluate", help="The policy plays greedily on fixed seeds; report.json in the output")
    x.add_argument("--checkpoint", required=True)
    x.add_argument("--seeds", required=True,
                   help="JSON mapping characters to disjoint seeds: all five, or only the characters to evaluate")
    x.add_argument("--limit", type=int, help="Seeds per character, the leading ones")
    x.add_argument("--ascension", type=int, help="Play the runs at this ascension; default the checkpoint's")
    x.add_argument("--precision", choices=sorted(PRECISIONS),
                   help="Precision of the network's global layers: bf16 (autocast) or fp32; default the checkpoint's")
    x.add_argument("--engine-root")
    x.add_argument("--output", required=True)
    x.add_argument("--max-steps", type=int, default=10000)
    x.add_argument("--workers", type=int, default=48,
                   help="Concurrent engine processes sharing batched GPU inference (about 280 MB of memory each)")
    x.add_argument("--processes", type=int, help="Sampling processes; one per engine by default")

    x = sub.add_parser("compare",
                       help="Report one or two evaluation directories: every character, the five together and the "
                            "first seeds of every character; two are paired seed by seed with sign tests")
    x.add_argument("directories", nargs="+", help="Output directories of `evaluate`")
    x.add_argument("--head", type=int, default=60,
                   help="Seeds per character of the leading subset reported beside the whole")
    x = sub.add_parser("fight-set",
                       help="Draw a fight evaluation set from a directory of entry saves: normal, elite and boss "
                            "3:4:4, evenly within each kind, seeded by --root")
    x.add_argument("--sources", required=True, nargs="+",
                   help="Directories of entry saves, each naming its run's character, seed and ascension")
    x.add_argument("--exclude", nargs="*", default=[],
                   help="Selections (selection.json of entry_battles) whose fights the set leaves out")
    x.add_argument("--count", type=int, default=440, help="Fights of the set")
    x.add_argument("--root", required=True, help="What the draws are seeded by")
    x.add_argument("--output", required=True, help="New directory of the set: fights.json, seeds.json and saves/")
    x = sub.add_parser("fight-eval",
                       help="Play every fight of a fight evaluation set greedily from its entry save to its end; "
                            "report the cost by kind of fight and, against the solver's fights, the gap and the "
                            "table of behavior")
    x.add_argument("--checkpoint", required=True)
    x.add_argument("--fights", required=True, help="Directory of the fight evaluation set (fight-set)")
    x.add_argument("--solver",
                   help="Output of `spire_codex_data.entry_battles run` on the set; the set's solver/ if it has one")
    x.add_argument("--precision", choices=sorted(PRECISIONS),
                   help="Precision of the network's global layers: bf16 (autocast) or fp32; default the checkpoint's")
    x.add_argument("--per-kind", type=int, help="Play only the first this many fights of each kind: a trial")
    x.add_argument("--characters", nargs="+", choices=CHARACTERS, metavar="CHARACTER",
                   help="Play only the set's fights of these characters")
    x.add_argument("--engine-root")
    x.add_argument("--output", required=True, help="New directory: fights.jsonl, metadata.json, report.json, report.txt")
    x.add_argument("--max-steps", type=int, default=10000)
    x.add_argument("--workers", type=int, default=8,
                   help="Concurrent engine processes sharing batched GPU inference (about 280 MB of memory each); "
                        "8 by default, half the training machine's physical cores")
    x.add_argument("--processes", type=int, help="Sampling processes; one per engine by default")
    x = sub.add_parser("fight-compare",
                       help="Report fight evaluations again from their fights: one against the solver's fights, "
                            "two of the same set also fight by fight")
    x.add_argument("results", nargs="+", help="Output directories of fight-eval")
    x.add_argument("--fights", help="The set's directory; the first evaluation's by default")
    x.add_argument("--solver", help="Output of `entry_battles run` on the set; the set's solver/ if it has one")
    x.add_argument("--text", action="store_true", help="Print the tables instead of the JSON")
    x = sub.add_parser(
        "play-steam", help="Control a running Steam game through the SpireTakeover mod"
    )
    x.add_argument("--checkpoint", required=True)
    x.add_argument("--bridge-dir", required=True)
    x.add_argument("--run-for", type=parse_duration,
                   help="How long to stay beside the game, such as 8h, 45m or 90s; default until interrupted")
    x.add_argument("--request-timeout", type=float, default=120,
                   help="Seconds to wait for the game to answer one bridge request")
    x.add_argument("--max-decisions", type=int, help="Stop after this many decisions; default no limit")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        runtime = configure_runtime(args.device, threads=args.threads)
        return COMMANDS[args.command](args, runtime) or 0
    except KeyboardInterrupt:
        return 130
    except (ProtocolError, ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
