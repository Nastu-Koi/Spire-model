import hashlib
import json
import re
import time
import zlib
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import orjson
import torch

from main.network.critic import encode_private
from main.network.policy import Choice as PolicyChoice, SessionPolicy
from main.data.index import COMPRESSION
from main.env.clock import timed
from main.env.control import CONTROL_VERSION, environment_action, is_policy_frame
from main.env.protocol import (
    CHARACTERS,
    SCHEMA,
    ProtocolError,
    execution_command,
    fingerprint,
    segment_key,
    validate_frame,
)
from main.encoding.frames import clean_frame
from main.env.rewards import DENSE_REWARD_VERSION, GAE_REWARD_VERSION, REWARD_VERSION, MilestoneLedger
from main.env.public_history import require_history_version
from main.env.saves import FightTracker, continue_save
from main.play.fights import FightLog, vitals

# The precisions a run may be played at: bf16 autocasts the global layers, fp32 (or
# a profile's `no`) runs them as they are. The entity encoder and the head are FP32 either way.
PRECISIONS = ("bf16", "fp32")


@dataclass
class Choice(PolicyChoice):
    replay_step: tuple | None = None
    privileged_row: np.ndarray | None = None


def precision_context(model, precision):
    return (
        torch.autocast(model.device.type, dtype=torch.bfloat16)
        if precision == "bf16"
        else nullcontext()
    )


def numeric_backend(model):
    backend = {
        "device": model.device.type,
        "attention": model.config.backend,
        "torch": str(torch.__version__),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "entity_encoder": "fp32",
    }
    # The fingerprint names the encoder precision only when it is not inherited.
    if model.config.encoder_precision != "inherit":
        backend["encoder_precision"] = model.config.encoder_precision
    return backend


def policy_digest(model):
    """The weights themselves: a version number does not tell two checkpoints apart."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(
            tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        )
    return digest.hexdigest()


def stand(frame):
    """Where a frame stands: (act, floor, floors of the act). The map counts its rows
    from zero and the player's floor from one, so an act is one floor longer than its
    last row. Each is None where the frame does not say."""
    entities = frame["public"].get("entities", ())
    hero = next((e for e in entities if e.get("entity_type") == "player"), {})
    act, floor = hero.get("act"), hero.get("floor")
    if type(act) is not int or type(floor) is not int:
        return None, None, None
    rows = [
        e["floor"]
        for e in entities
        if e.get("entity_type") == "map_node" and type(e.get("floor")) is int
    ]
    return act, floor, max(rows) + 1 if rows else None


def climbed(stands):
    """The furthest floor of each act a run entered and how many floors those acts
    have, over where its recorded frames stood."""
    reached, lengths = {}, {}
    for act, floor, length in stands:
        if act is None:
            continue
        reached[act] = max(reached.get(act, 0), floor)
        if act not in lengths and length:
            lengths[act] = length
    return reached, lengths


def _pack(frame):
    """A frame as a run holds it while it is played: compressed. A run is hundreds of
    frames of tens of kilobytes that differ little; packed, a sampling process holds
    a run in a few hundred kilobytes instead of tens of megabytes. The text is
    orjson's, as the frame's line of a shard holds it (`packed_line`)."""
    with timed("frame_packing"):
        return zlib.compress(orjson.dumps(frame), 1)


def _unpack(packed):
    return orjson.loads(zlib.decompress(packed))


# Stands in a run's text for a packed frame: a string JSON writes as "\u0000<n>",
# which no frame or field of a run holds.
_FRAME = re.compile(r'"\\u0000(\d+)"')


def packed_line(run, on_policy=None):
    """A run whose frames are still packed (`run(..., packed=True)`) as the line it makes
    in a shard (`index.member`), with the count of its policy macro-actions by phase.
    `on_policy(index, macro, frame)` is told of every policy macro-action, the
    `index`-th of the run, with its first step's frame built (`play.digests`).

    Built whole, a run's frames are tens of megabytes of objects for a line of under
    a megabyte, and a sampling process keeps the pages of its largest run for as long
    as it lives. Here each frame goes into the line as the text it was packed from,
    one at a time; the line reads back as `member(run)` of the built run does."""
    frames = []

    def stand_in(frame):
        frames.append(frame)
        return f"\0{len(frames) - 1}"

    phases = Counter()
    macros = []
    for index, macro in enumerate(run["macros"]):
        if "steps" not in macro:
            macros.append(macro)
            continue
        # One frame built at a time, as `control.policy_macros` reads them.
        first = _unpack(macro["steps"][0]["frame"]) if macro["steps"] else None
        if macro["steps"] and (
            is_policy_frame(first)
            or any(
                is_policy_frame(_unpack(step["frame"])) for step in macro["steps"][1:]
            )
        ):
            phases[macro["phase"]] += 1
            if on_policy is not None:
                on_policy(index, macro, first)
        macros.append(
            dict(
                macro,
                steps=[
                    dict(step, frame=stand_in(step["frame"])) for step in macro["steps"]
                ],
            )
        )
    skeleton = dict(run, macros=macros)
    if "environment_actions" in run:
        skeleton["environment_actions"] = [
            dict(action, frame=stand_in(action["frame"]))
            for action in run["environment_actions"]
        ]
    pieces = _FRAME.split(
        json.dumps(skeleton, ensure_ascii=False, allow_nan=False) + "\n"
    )
    if [int(number) for number in pieces[1::2]] != list(range(len(frames))):
        raise ValueError("A run's text holds a frame's stand-in of its own")
    compressor = zlib.compressobj(COMPRESSION, zlib.DEFLATED, 31)  # a gzip member
    line = []
    for position, piece in enumerate(pieces):
        line.append(
            compressor.compress(
                zlib.decompress(frames[int(piece)])
                if position % 2
                else piece.encode("utf-8")
            )
        )
    line.append(compressor.flush())
    return b"".join(line), dict(phases)


# What a round writes of each run. An evaluation of the command line keeps
# everything: the run with every frame, its journal and its fights.
FULL_RUNS = dict(trajectory=True, journal=True, combat_frames=True)
# What an evaluation of the iterations keeps: each run's outcome, ledger and climb,
# no frames and no journal; enough for its report and for `compare`.
SUMMARY_RUNS = dict(trajectory="summary", journal=False, combat_frames=False)
# The runs and segments of a training round (`main/iterate.py`, `main/play/fight_groups.py`):
# every frame, fights included (a round with greedy fights keeps none of theirs), no run file
# of its own (the segment makes a line in a shard).
SEGMENTS = dict(trajectory=False, journal=False, combat_frames=True, segment=True)


class RolloutRunner:
    def __init__(
        self,
        model,
        vocabulary,
        *,
        precision="no",
        version=0,
        max_steps=10000,
        max_fight_steps=300,
        timeout=30,
        ascension=0,
        temperatures=None,
        greedy_fights=False,
        record_outside_values=False,
        two_chain=False,
        value_boundaries=False,
        reward_version=None,
        iteration=None,
    ):
        if max_steps < 1 or max_fight_steps < 1 or timeout <= 0:
            raise ValueError("Rollout limits must be positive")
        temperatures = (
            {"combat": 1.0, "other": 1.0}
            if temperatures is None
            else dict(temperatures)
        )
        allowed_temperatures = {
            "combat",
            "other",
            "combat_normal",
            "combat_elite",
            "combat_boss",
        }
        if (
            not {"combat", "other"} <= set(temperatures)
            or not set(temperatures) <= allowed_temperatures
            or not all(t > 0 for t in temperatures.values())
        ):
            raise ValueError(
                "The sampling temperatures must be positive, with combat, other, and optional combat_<kind>"
            )
        if type(greedy_fights) is not bool:
            raise ValueError("Greedy fights are on or off")
        if type(ascension) is not int or not 0 <= ascension <= 10:
            raise ValueError("Ascension must be an integer from 0 to 10")
        if iteration is not None and (type(iteration) is not int or iteration < 0):
            raise ValueError("The sampling iteration must be a non-negative integer")
        self.model, self.vocabulary = model, vocabulary
        self.precision, self.version = precision, version
        self.max_steps, self.timeout = max_steps, timeout
        # A fight takes at most 175 decisions in a round of runs (ppo-one round 14); one
        # that goes on past this never ends on its own, as a deck that copies a free card
        # into itself every play grows until each frame takes seconds (ticket 66).
        self.max_fight_steps = max_fight_steps
        self.ascension = ascension
        # Sampled choices are drawn from the scores divided by the temperature of the
        # decision's phase: under 1 the policy plays closer to its most likely actions,
        # which are the same at every temperature. The temperatures are part of the
        # policy's definition: a run records them.
        self.temperatures = temperatures
        # Greedy fights: a sampled run takes every decision inside a fight by the
        # policy's most likely action, as a greedy run does, and draws only the rest at
        # their temperature. The fights are then the policy's fixed play; an outside
        # round keeps no frames of its fights (`iterate.sample_runs`), so that no update
        # of the outside round learns from them.
        self.two_chain = two_chain
        self.value_boundaries = two_chain or value_boundaries
        self.reward_version = reward_version or (GAE_REWARD_VERSION if self.value_boundaries else REWARD_VERSION)
        self.greedy_fights = greedy_fights
        self.record_outside_values = record_outside_values
        # The sampling iteration the runs belong to.
        self.iteration = iteration
        self._digest = None

    @property
    def digest(self):
        if self._digest is None:
            self._digest = policy_digest(self.model)
        return self._digest

    def temperature_for(self, frame, sample=True, fight=None, fight_kind=None):
        """The temperature a decision of `frame` is drawn at: a fight's or the rest's.
        `fight` is the fight the decision belongs to (`saves.FightTracker`): a fight is
        what the engine's encounter events bound, so a selection made inside one (a
        discard, an exhaust) is drawn at the fight's temperature whatever its phase.
        The most likely action, which a greedy run takes, is scored at 1. With
        `greedy_fights` a sampled decision inside a fight is not drawn: None, it takes
        the most likely action scored at 1 (`run`'s `choose`). The fight is the
        tracker's alone, as it is for the frames a round keeps (`combat_frames`)."""
        if not sample:
            return 1.0
        if self.greedy_fights and fight is not None:
            return None
        inside = fight is not None or frame["public"]["phase"] == "combat"
        if inside:
            if fight_kind and f"combat_{fight_kind}" in self.temperatures:
                return self.temperatures[f"combat_{fight_kind}"]
            return self.temperatures["combat"]
        return self.temperatures["other"]

    def run(
        self,
        engine,
        character,
        seed,
        *,
        sample=True,
        journal=None,
        combat_frames=True,
        resume=None,
        until_act=None,
        until_fight_end=False,
        fresh_seed=None,
        run_id=None,
        group=None,
        ascension=None,
        packed=False,
        replay_cache=False,
        fight_entries=False,
        entry_saves=True,
        _policy=None,
    ):
        """Play one run, or a segment of one.

        With `resume` (a save a segment stopped at, as `save` below) the run goes on
        from that save instead of starting: at the map (`engine.resume`) or at the
        fight it was written before (`engine.resume_fight`); `character` and `seed`
        are the saved run's. With `until_act` the run stops at the first decision of
        that act (the first map for a two-chain rollout). This decision belongs to the next segment. The engine's continue save
        there is returned as `save`, `{"at": "act", "save": …}`, and the segment's
        `outcome` is `reached`; a run that ended first has `outcome` `win` or `loss`.
        `run_id` and `group` name the segment and the group of segments it belongs to. `ascension` is the run's
        (the runner's own without one); a save goes on at the ascension it was
        written at, which must be the one asked for.

        Without `combat_frames` the macro-actions played inside fights keep their
        counts and log-probability but not their frames, which are most of a run.
        With `packed` the frames stay as the run held them while it was played
        (`_pack`), for `packed_line` to write without building them again.

        With `fight_entries` the run keeps a record of every fight it plays and writes
        the entry save of every fight not begun by an event (`fights.FightLog`), returned
        as `fight_records`; the decisions and the frames are what they are without.
        Without `entry_saves` it keeps the records alone.

        With `until_fight_end` a segment resumed from a fight's entry save (`resume` at
        "fight") plays that fight alone: it stops at the first decision that does not
        belong to the fight, which is not part of the segment (`outcome` `reached`, no
        save), or with the run's end inside it (`win` or `loss`). The first decision of
        another fight is such a decision: the last act's two bosses may follow each
        other with no decision between them. The segment keeps its fight's record, the
        HP after it taken at the decision it stopped at, as `fight_records`, and writes
        no entry save: it was resumed from one."""
        if character not in CHARACTERS:
            raise ValueError("Unknown character")
        if until_fight_end and (resume is None or resume.get("at") != "fight"):
            raise ValueError(
                "A segment plays to its fight's end from the fight's entry save"
            )
        if until_fight_end and until_act is not None:
            raise ValueError(
                "A segment stops at its fight's end or at an act, one of them"
            )
        ascension = self.ascension if ascension is None else ascension
        if type(ascension) is not int or not 0 <= ascension <= 10:
            raise ValueError("Ascension must be an integer from 0 to 10")
        ledger = MilestoneLedger(version=self.reward_version)
        dense = ledger.version == DENSE_REWARD_VERSION
        trace = {
            "schema": SCHEMA,
            "character": character,
            "seed": str(seed),
            "ascension": ascension,
            "policy_version": self.version,
            "policy_digest": self.digest,
            "precision": self.precision,
            "vocabulary_hash": self.vocabulary.digest,
            "numeric_backend": numeric_backend(self.model),
            "source": "rollout" if sample else "evaluation",
            "sampling": "full_distribution" if sample else "argmax",
            "temperature": dict(self.temperatures) if sample else None,
            "iteration": self.iteration,
            "status": "unresolved",
            "macros": [],
            "automatic_steps": 0,
            "initial_reward": 0.0,
            "reward_version": ledger.version,
            "control_version": CONTROL_VERSION,
            "reward_claim_rule": None,
            "environment_actions": [],
        }
        if replay_cache:
            trace["_replay_macros"] = []
        if run_id is not None:
            trace["run_id"] = run_id
        if group is not None:
            trace["group"] = group
        if sample and self.greedy_fights:
            # Its fights' macro-actions record no temperature: they were not drawn.
            trace["greedy_fights"] = True
        if resume is not None or until_act is not None:
            trace["segment"] = {"resumed": resume is not None, "until_act": until_act}
            if until_fight_end:
                trace["segment"]["until_fight_end"] = True
            trace["outcome"] = None
        policy = _policy or SessionPolicy(
            self.model, self.vocabulary, version=self.version
        )

        # A policy handed in draws its choices where the network runs; either is told
        # the temperature of each decision here, where the fight it belongs to is known.
        def choose(frame, fight, temperature, *, with_value):
            if hasattr(policy, "set_fight"):
                policy.set_fight(fight is not None)
            if temperature is None:
                # A fight's decision with greedy fights: the most likely action, as a
                # greedy run takes it, scored at 1.
                return policy.choose(frame, sample=False, temperature=1.0)
            if with_value:
                return policy.choose(frame, sample=sample, temperature=temperature, with_value=True)
            return policy.choose(frame, sample=sample, temperature=temperature)

        pending_steps, current_segment, active_macro = [], None, None
        map_points = []
        waiting_since = None
        fights, stands = FightTracker(), []
        # A segment played to its fight's end keeps the fight's record, not its entry save again.
        log = (
            FightLog(saves=entry_saves and not until_fight_end, entry_frames=self.two_chain and not until_fight_end,
                     resources=self.two_chain)
            if fight_entries or until_fight_end
            else None
        )
        started = None  # with `until_fight_end`, the fight the segment plays
        boundaries = None
        sink = Path(journal).open("w") if journal else nullcontext()
        self.model.eval()
        try:
            with (
                sink as stream,
                torch.no_grad(),
                # A policy handed in runs the network elsewhere, under its own context;
                # a sampling process must not even ask what its device supports.
                (
                    nullcontext()
                    if _policy
                    else precision_context(self.model, self.precision)
                ),
            ):
                if self.value_boundaries:
                    from main.env.value_boundaries import ValueBoundaries, value_target_version
                    boundaries = ValueBoundaries(engine)
                    trace["value_target_version"] = value_target_version(ledger.version)
                    trace["value_boundaries"] = boundaries.records
                frame = (
                    engine.reset(character, seed, ascension)
                    if resume is None
                    else _resumed(engine, resume, fresh_seed)
                )
                require_history_version(
                    frame.get("contract", {}).get("public_history_version")
                )
                if frame.get("contract", {}).get("fixed_ascension") != ascension:
                    raise ProtocolError(
                        "Engine started a different ascension than requested"
                    )
                trace["run_id"] = run_id or frame.get("routing", {}).get(
                    "episode_id", fingerprint([character, seed])
                )
                trace["contract"] = deepcopy(frame.get("contract", {}))
                steps = 0
                fight_number, fight_began = (
                    fights.count,
                    0,
                )  # the fight `max_fight_steps` counts in
                while True:
                    validate_frame(frame)
                    if frame["contract"] != trace["contract"]:
                        raise ProtocolError("Engine contract changed during run")
                    boundary = frame["boundary"]
                    position = None
                    if dense and boundary == "decision":
                        act, floor, _ = stand(frame)
                        if act is not None:
                            position = (act, floor)
                    reward = ledger.apply(frame.get("events", []), position=position)
                    if boundary == "terminal":
                        victory = bool(
                            frame.get("public", {}).get("outcome", {}).get("victory")
                        )
                        reward += ledger.finish(victory)
                    if trace["macros"]:
                        trace["macros"][-1]["reward"] += reward
                    else:
                        trace["initial_reward"] += reward
                    if stream:
                        stream.write(
                            json.dumps(
                                {"frame": frame, "reward": reward}, allow_nan=False
                            )
                            + "\n"
                        )
                        stream.flush()
                    fights.events(frame.get("events", []))
                    if boundary == "terminal":
                        fights.finish(victory)
                        if boundaries:
                            boundaries.finish(died=not victory, won_run=victory, final_hp=vitals(frame)[0])
                        if log is not None:
                            log.ended(frame, victory)
                        trace.update(status="complete", victory=victory)
                        if "segment" in trace:
                            trace["outcome"] = "win" if victory else "loss"
                        break
                    if boundary == "waiting":
                        waiting_since = waiting_since or time.monotonic()
                        if time.monotonic() - waiting_since > self.timeout:
                            raise TimeoutError("unresolved_wait_timeout")
                        time.sleep(0.01)
                        frame = engine.send({"cmd": "advance_to_boundary"})
                        continue
                    waiting_since = None
                    if fights.count != fight_number:
                        fight_number, fight_began = fights.count, steps
                    in_fight = fights.current is not None and not fights.won
                    if steps >= self.max_steps or (
                        in_fight and steps - fight_began >= self.max_fight_steps
                    ):
                        if fights.current is None or fights.won:
                            trace["error"] = "unresolved_step_limit"
                            break
                        # Cut off inside a fight: one neither side ends (a deck with no damage
                        # left, an enemy that cannot get through) is lost, and the run with it,
                        # as a death there (ticket 60 of .scratch/training-plan).
                        defeat = ledger.finish(False)
                        if trace["macros"]:
                            trace["macros"][-1]["reward"] += defeat
                        else:
                            trace["initial_reward"] += defeat
                        fights.finish(False)
                        if boundaries:
                            boundaries.finish(died=True, won_run=False)
                        if log is not None:
                            log.ended(frame, False)
                        trace.update(status="complete", victory=False, fight_cut=True)
                        if "segment" in trace:
                            trace["outcome"] = "loss"
                        break
                    with timed("cleaning"):
                        frame = clean_frame(frame)
                    if self.two_chain:
                        frame["episode_mode"] = "practice" if until_fight_end else "run"
                    if boundaries and fights.won:
                        boundaries.finish(died=False, won_run=ledger.outcome is True, final_hp=vitals(frame)[0])
                    act, floor, length = stand(frame)
                    if (until_act is not None and act is not None and act >= until_act
                            and (not self.two_chain or frame["public"]["phase"] == "map")):
                        from main.play.fights import state as public_inventory

                        # The first decision of the act the segment stops at belongs to
                        # the next segment; the save there is where it goes on from.
                        trace["cut_state"] = public_inventory(frame)
                        trace["save"] = dict(at="act", save=continue_save(engine))
                        if self.two_chain:
                            if not frame.get("privileged"):
                                raise ProtocolError("A PPO segment must end at a privileged map frame")
                            trace["bootstrap_frame"] = frame
                        if log is not None:
                            log.passed(frame, None)
                        trace.update(
                            status="complete",
                            victory=None,
                            outcome="reached",
                            reached_act=act,
                        )
                        break
                    fight, entry = fights.decision()
                    if (
                        entry is not None
                        and fight == 1
                        and resume is not None
                        and resume.get("at") == "fight"
                    ):
                        # The fight a run resumed at is its save's: begun there, the tracker
                        # has not seen the act's first boss, which the save says it follows.
                        entry = dict(
                            entry,
                            second_boss=bool(
                                resume["fight"].get("second_boss", entry["second_boss"])
                            ),
                        )
                    if log is not None:
                        log.passed(frame, fight)
                    if boundaries and entry is not None:
                        boundaries.arrive(entry)
                    if until_fight_end:
                        if started is None:
                            if entry is None:
                                raise ProtocolError(
                                    "A segment resumed at a fight began off its first decision"
                                )
                            started = fight
                        elif fight != started and not (
                            self.two_chain and resume["fight"].get("kind") == "boss"
                            and resume["fight"].get("act") == 3 and not resume["fight"].get("second_boss")
                            and ascension == 10
                        ):
                            # The first decision after the fight, or another fight's first:
                            # its record took the HP after the fight here (`log.passed`).
                            trace.update(
                                status="complete", victory=None, outcome="reached"
                            )
                            break
                    if log is not None:
                        log.entered(engine, frame, fight, entry, floor)
                    stands.append((act, floor, length))
                    if self.two_chain and not until_fight_end and fight_entries and frame["public"]["phase"] == "map":
                        from main.play.fights import pack_save
                        map_points.append(pack_save(dict(at="act", save=continue_save(engine))))
                    automatic = environment_action(frame)
                    if automatic is not None:
                        policy.reset()
                        current_segment, pending_steps, active_macro = None, [], None
                        trace["environment_actions"].append(
                            dict(frame=_pack(frame), **automatic)
                        )
                        trace["automatic_steps"] += 1
                        steps += 1
                        frame = engine.send(
                            execution_command(frame, automatic["candidate_ref"])
                        )
                        continue
                    branching = len(frame["legal"]["candidates"]) > 1
                    key = segment_key(frame)
                    if key != current_segment:
                        current_segment, pending_steps, active_macro = key, [], None
                    with_value = (branching and active_macro is None and
                                  (self.two_chain or self.record_outside_values and sample and fight is None))
                    temperature = self.temperature_for(frame, sample, fight, fights.kind)
                    choice = choose(frame, fight, temperature, with_value=with_value)
                    if log is not None:
                        log.chose(frame, fight, choice.candidate_ref)
                    # A frame played inside a fight is kept only where every frame is.
                    step = {
                        "frame": (
                            _pack(frame) if combat_frames or fight is None else None
                        ),
                        "candidate_ref": choice.candidate_ref,
                        "forced": not branching,
                    }
                    if (
                        branching
                        and getattr(choice, "teacher_log_probs", None) is not None
                    ):
                        step["teacher_log_probs"] = choice.teacher_log_probs
                    if branching and getattr(choice, "log_probs", None) is not None:
                        # The distribution it was drawn from: the update's KL may take it for its reference's.
                        step["log_probs"] = choice.log_probs
                    if branching:
                        if active_macro is None:
                            active_macro = {
                                "phase": frame["public"]["phase"],
                                "fight": fight,
                                "temperature": temperature,
                                "old_log_prob": 0.0,
                                "base_log_prob": 0.0,
                                "reward": 0.0,
                                "steps": pending_steps,
                            }
                            if self.two_chain:
                                active_macro["act"] = act
                            if with_value:
                                active_macro["sampled_value"] = choice.sampled_value
                            trace["macros"].append(active_macro)
                            if replay_cache:
                                trace["_replay_macros"].append([])
                        if replay_cache and (combat_frames or fight is None):
                            captured = trace["_replay_macros"][-1]
                            replay_step = getattr(choice, "replay_step", None)
                            if replay_step is None:
                                # Policies without worker capture still produce canonical shards.
                                replay_cache = False
                                trace.pop("_replay_macros")
                            else:
                                private = None
                                if not captured:
                                    private = getattr(choice, "privileged_row", None)
                                    if private is None:
                                        private = encode_private(frame.get("privileged", ()))
                                captured.append((replay_step, private))
                        active_macro["old_log_prob"] += float(choice.log_prob)
                        _add_base(active_macro, choice)
                    else:
                        trace["automatic_steps"] += 1
                    if active_macro is None:
                        pending_steps.append(step)
                    else:
                        active_macro["steps"].append(step)
                    steps += 1
                    frame = engine.send(execution_command(frame, choice.candidate_ref))
        except (ProtocolError, TimeoutError, OSError, ValueError) as exc:
            trace["status"] = "unresolved" if isinstance(exc, TimeoutError) else "error"
            trace["error"] = str(exc)
        if map_points:
            trace["map_points"] = map_points
        trace["ledger"] = ledger.state_dict()
        reached, lengths = climbed(stands)
        trace["climb"] = {"reached": reached, "lengths": lengths}
        trace["fights"] = fights.tally()
        trace["policy_macros"] = len(trace["macros"])
        if ascension == 10:
            trace["third_act_boss_results"] = [fights.results[i] for i in fights.third_act_bosses]
        if log is not None:
            trace["fight_records"] = log.records(trace)
            if self.two_chain and until_fight_end and trace["status"] == "complete" and trace["macros"]:
                records = trace["fight_records"]
                won = not any(row["died"] for row in records) and trace.get("outcome") != "loss"
                trace["outcome"] = "practice_win" if won else "practice_loss"
        for macro in trace["macros"]:
            steps = macro.pop("steps")
            if macro["fight"] is not None and not combat_frames:
                macro["branches"] = sum(not step["forced"] for step in steps)
                macro["decisions"] = len(steps)
            elif packed:
                macro["steps"] = steps
            else:
                macro["steps"] = [
                    dict(step, frame=_unpack(step["frame"])) for step in steps
                ]
        if not packed:
            for action in trace["environment_actions"]:
                action["frame"] = _unpack(action["frame"])
        return trace


def _resumed(engine, resume, fresh_seed=None):
    """The first frame of a run resumed from the save a segment stopped at."""
    if resume.get("at") == "fight":
        return engine.resume_fight(dict(resume["fight"], save=resume["save"],
                                        **({"fresh_seed": fresh_seed} if fresh_seed is not None else {})))
    if resume.get("at") == "act":
        return engine.resume(resume["save"])
    raise ProtocolError("A segment resumes from a save written at an act or at a fight")


def _add_base(macro, choice):
    """Add a choice's log-probability at temperature 1 to its macro-action's; a
    choice that did not say it leaves the macro-action without one."""
    base = getattr(choice, "base_log_prob", None)
    if base is None or macro.get("base_log_prob") is None:
        macro["base_log_prob"] = None
    else:
        macro["base_log_prob"] += float(base)


def write_run(path, trace):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def play(
    engine,
    runner,
    job,
    *,
    sample=True,
    policy=None,
    trajectory=True,
    replay_cache=False,
    journal=True,
    combat_frames=True,
    segment=False,
    fight_entries=False,
    entry_saves=True,
):
    """One job of a round: a run and, as the layout says (`FULL_RUNS`,
    `SUMMARY_RUNS`), its journal and its run file. With `segment` the job is
    (character, spec, None): a run or segment of a training round (`groups.start_jobs`,
    `fight_groups.jobs`), `spec` naming its seed, `run_id`, `group`, `until_act` or
    `until_fight_end`, its `ascension` if not the runner's and, to go on from a save, the
    file the save is in (`resume`); with `until_fight_end` true it plays from a fight's
    entry save to the fight's end and keeps the fight's record (`RolloutRunner.run`). With `fight_entries`
    it keeps its fights' records and, unless not `entry_saves`, their entry saves
    (`fights.FightLog`).
    Returns the run; one that no file of its own is written for keeps its frames packed, for the line it
    makes in a shard (`packed_line`)."""
    if fight_entries and not segment:
        raise ValueError("Fight entries are kept for the segments of a training round")
    if segment:
        from main.play.groups import read_save

        character, spec, _ = job
        return runner.run(
            engine,
            character,
            spec["seed"],
            sample=sample,
            combat_frames=combat_frames,
            resume=read_save(spec["resume"]) if spec.get("resume") else None,
            until_act=spec.get("until_act"),
            until_fight_end=spec.get("until_fight_end", False),
            fresh_seed=spec.get("fresh_seed"),
            run_id=spec["run_id"],
            group=spec["group"],
            ascension=spec.get("ascension"),
            packed=not trajectory,
            replay_cache=replay_cache and not trajectory,
            fight_entries=fight_entries,
            entry_saves=entry_saves,
            _policy=policy,
        )
    character, seed, path = job
    trace = runner.run(
        engine,
        character,
        seed,
        sample=sample,
        journal=path.with_suffix(".jsonl") if journal else None,
        combat_frames=combat_frames,
        packed=not trajectory,
        replay_cache=replay_cache and not trajectory,
        _policy=policy,
    )
    if trajectory:
        write_run(
            path,
            (
                trace
                if trajectory is True
                else {
                    key: value
                    for key, value in trace.items()
                    if key not in ("macros", "environment_actions")
                }
            ),
        )
    return trace


def assign(seeds, directory):
    """The jobs of a round, in a directory of its own: the assignment is saved before
    any engine starts, including queues which later fail."""
    # The characters named: all five, or the characters a run is about (`iterate --characters`).
    counts = {c: len(seeds[c]) for c in CHARACTERS if c in seeds}
    if not counts or len(set(counts.values())) != 1 or not all(counts.values()):
        raise ValueError(
            "Allocate equal nonzero run counts to the characters played, all five or some of them"
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.glob("*.json")) or (directory / "index.jsonl.gz").exists():
        raise FileExistsError(
            "Rollout directory already contains runs; choose a new round directory"
        )
    # Keep metadata outside the trajectory JSON glob.
    assignment = directory / "metadata" / "seeds.json"
    if assignment.exists():
        raise FileExistsError(
            "Rollout seed assignment already exists; choose a new round directory"
        )
    write_run(assignment, seeds)
    return [
        (character, seed, directory / f"{character}-{i}.json")
        for character in CHARACTERS
        for i, seed in enumerate(seeds.get(character, []))
    ]


def collect_round(
    samplers, runner, seeds, directory, on_run=None, *, sample=True, layout=None
):
    """Freeze the assigned queue before running it; any failure blocks what follows.

    The round is played by the engines of `samplers` (`sampling.Samplers`), each run
    in an engine of its own, while this process only runs the network. Returns where
    the runs were written, in the order of the jobs: every run with every frame,
    beside its journal. A training round's runs are written by `iterate.sample_runs`
    instead.
    """
    jobs = assign(seeds, directory)
    played = samplers.collect(runner, jobs, sample=sample, on_run=on_run, layout=layout)
    failures = [
        str(path)
        for (_, _, path), run in zip(jobs, played)
        if run["status"] != "complete"
    ]
    if failures and sample:
        raise ProtocolError(
            f"Round incomplete; a sampled round must finish every run. Inspect: {failures}"
        )
    return [path for _, _, path in jobs]
