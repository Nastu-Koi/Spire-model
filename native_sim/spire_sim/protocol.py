"""Decision handles and public transition events shared by the training projections."""
from uuid import uuid4

from .selection import routing_fields

GAME = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d"
ADAPTER = "acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205"

def contract(game=GAME, adapter=ADAPTER, *, fixed_ascension=10):
    if (game, adapter) != (GAME, ADAPTER):
        raise ValueError("Unknown decision protocol profile")
    return dict(adapter_version="alpha-native-v1",observation_schema="public-state-v7",
                initialization=None,action_schema="candidate-v0",training_ready=True,
                public_history_version="public-history-v1",fixed_ascension=fixed_ascension,
                game_assembly_sha256=game,adapter_assembly_sha256=adapter,
                debug_mutations_allowed=False,selection_cancel="combat-or-dead-end-v1")


class DecisionGate:
    def __init__(self):
        self.version = 0
        self.decisions = 0
        self.encounters = 0
        self.encounter_base = 0
        self.initialization = None
        self.ascension = 10
        self.episode_id = None
        self.frame = None

    def new_episode(self, episode_id=None, *, initialization=None, ascension=10):
        self.initialization = initialization
        self.ascension = ascension
        self.episode_id = episode_id or uuid4().hex
        self.encounter_base = self.encounters
        self.invalidate()

    def invalidate(self):
        self.version += 1
        self.frame = None

    def error(self, code):
        return dict(type="decision_frame", contract=dict(contract(fixed_ascension=self.ascension), initialization=self.initialization), boundary="error", error=dict(code=code), events=[])

    def resolve(self, command):
        """Validate the entire handle before the simulator consumes an action."""
        frame = self.frame
        if frame is None or frame["boundary"] != "decision":
            return None, self.error("stale_decision")
        route = frame["routing"]
        if command.get("decision_id") != route["decision_id"] or command.get("state_version") != self.version:
            return None, self.error("stale_decision")
        if command.get("selection_revision") != route["selection_revision"]:
            return None, self.error("stale_selection")
        for index, candidate in enumerate(frame["legal"]["candidates"]):
            if command.get("candidate_ref") == candidate["candidate_ref"]:
                return index, dict(type="candidate_executed",decision_id=route["decision_id"],
                                   state_version=self.version,candidate_ref=candidate["candidate_ref"],
                                   action={k:v for k,v in candidate.items() if k != "candidate_ref"})
        return None, self.error("unknown_candidate")

    def build(self, public, legal, notices, privileged=None, executed=None):
        terminal = public["phase"] == "terminal"
        route = dict(episode_id=self.episode_id, state_version=self.version)
        if not terminal:
            self.decisions += 1
            decision = f"{self.episode_id}:{self.decisions}"
            route.update(decision_id=decision,**routing_fields(self.episode_id,decision,self.version,
                                                              public["selection_context"]))
        events = []
        for source in notices:
            notice = dict(source)
            if "number" in notice:
                number = self.encounter_base + notice.pop("number")
                self.encounters = max(self.encounters, number)
                notice["encounter_id"] = f"{self.episode_id}:encounter:{number}"
            events.append(notice)
        common = dict(type="decision_frame", contract=dict(contract(fixed_ascension=self.ascension), initialization=self.initialization), boundary="terminal" if terminal else "decision",
                      routing=route, public=public, legal=legal)
        if privileged is not None and not terminal:
            common["privileged"] = privileged
        if terminal:
            self.frame = None
        else:
            self.frame = dict(common,events=[])
        return dict(common,events=([executed] if executed else []) + events)
