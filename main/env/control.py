"""One policy/controller split for live play, replay, imports and dataset counts."""

from main.env.crystal_rule import RULE_VERSION as CRYSTAL_RULE, plan as crystal_plan
from main.env.treasure_rule import RULE_VERSION as TREASURE_RULE, collection_candidate as treasure_candidate


CONTROL_VERSION = "public-control-v1"
EVENT_RULE = "single-event-without-usable-potion-v1"


def controller_for(phase, candidates):
    """Classify public legal candidates without running a controller or planner."""
    if phase == "treasure":
        return "treasure_controller"
    if phase == "crystal_sphere":
        return "crystal_sphere_planner"
    if phase == "event":
        options = [c for c in candidates if c["verb"] != "DISCARD_POTION"]
        if len(options) == 1 and options[0]["verb"] == "CHOOSE_EVENT_OPTION":
            return "event_controller"
    return None


def is_policy_frame(frame):
    candidates = frame["legal"]["candidates"]
    return len(candidates) > 1 and controller_for(frame["public"]["phase"], candidates) is None


def policy_macros(run):
    """Keep historical evidence intact; only macros with policy choices train. A
    macro-action that kept no frames (a fight of a sampled run) is not a sample."""
    return (macro for macro in run.get("macros", [])
            if macro.get("steps") and any(is_policy_frame(step["frame"]) for step in macro["steps"]))


def environment_action(frame):
    """An executable controller action and its provenance, or None for the policy.

    Only the caller executes it. Classification never reveals future options.
    """
    candidates = frame["legal"]["candidates"]
    actor = controller_for(frame["public"]["phase"], candidates)
    if actor == "crystal_sphere_planner":
        result = crystal_plan(frame)
        return dict(actor=actor, candidate_ref=result.candidate["candidate_ref"],
                    rule=CRYSTAL_RULE, planner=result.diagnostics())
    if actor == "treasure_controller":
        candidate = treasure_candidate(frame)
        return dict(actor=actor, candidate_ref=candidate["candidate_ref"], rule=TREASURE_RULE)
    if actor == "event_controller":
        candidate = next(c for c in candidates if c["verb"] == "CHOOSE_EVENT_OPTION")
        return dict(actor=actor, candidate_ref=candidate["candidate_ref"], rule=EVENT_RULE)
    return None
