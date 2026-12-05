"""Six-character public-state-v7 training environment backed by the independent campaign."""
from . import CampaignEngine, public_cards, public_items, _encode, _decode
from .public_memory import memory_view
from .phase_entities import phase_entities
from .protocol import GAME, DecisionGate
from .training_actions import decision_sections


from .continuations import COMMANDS, Continuations


class TrainingEngine(Continuations):
    def __init__(self, backend=None, *, privileged=True):
        self.backend = CampaignEngine() if backend is None else backend
        self.privileged = privileged
        self.gate = DecisionGate()
        self.frame = None
        self.record_value_boundaries = False
        self._section_versions = {}
        self._section_bytes = {}

    def _request(self, command, **fields):
        packet = self.backend.request(command, observation="training", privileged=self.privileged,
                                      known_sections=self._section_versions, **fields)
        versions = packet.pop("versions", {})
        for name, token in versions.items():
            if self._section_versions.get(name) != token:
                value = packet.pop(name)
                if name == "deck":
                    value = public_cards.deck(value, *self.backend._card_profile())
                self._section_bytes[name] = _encode(value)
            else:
                value = _decode(self._section_bytes[name])
            if name == "future":
                packet["privileged"].extend(value)
            else:
                packet["deck_view" if name == "deck" else name] = value
        self._section_versions = versions
        return packet

    def assemble(self, packet, executed=None):
        core = packet["core"]
        notices = packet["events"]
        if core["phase"] == "terminal":
            public = dict(phase="terminal", outcome=core["outcome"])
            return self.gate.build(public, {"candidates": []}, notices, executed=executed)
        public, legal = self._public_sections(packet)
        return self.gate.build(public, legal, notices, packet.get("privileged"), executed)

    def _public_sections(self, packet, *, completed_map=False):
        core = packet["core"]
        profile = self.backend._card_profile()
        actors = packet["actors"]
        deck = packet["deck_view"] if "deck_view" in packet else public_cards.deck(packet["deck"], *profile)
        bindings = packet["actions"]
        piles = public_cards.combat_piles(packet["piles"], len(deck["deck_refs"]), *profile, bindings.get("hand", ()))
        choices = {"public": {}, "legal": {"candidates": []}} if completed_map else decision_sections(
            self.backend, core, inputs=bindings, deck_snapshot=deck, combat_snapshot=piles)
        phase = phase_entities(self.backend, core, bindings=bindings, combat_snapshot=piles, room_inputs=packet["room"])
        memory = memory_view(packet["memory"], piles["uid_refs"])
        public = dict(phase=core["phase"], entities=[
            actors[0], *deck["entities"], *piles["entities"], *actors[1:], *public_items.owned(packet["items"], *profile),
            *packet["map"]["entities"], *phase["entities"]
        ], relations=[*piles.get("relations", ()), *packet["map"]["relations"], *memory["relations"], *phase["relations"]],
            memory=memory["memory"], **choices["public"])
        return public, choices["legal"]

    def _closed_map(self, packet):
        from .protocol import contract
        public, legal = self._public_sections(packet, completed_map=True)
        self.frame = dict(type="value_map", contract=dict(contract(fixed_ascension=self.gate.ascension), initialization=self.gate.initialization),
                          public={k:public[k] for k in ("phase","entities","relations","memory")},
                          legal=legal, privileged=packet["privileged"])
        return self.frame

    def _publish(self, packet, executed=None):
        self.frame = self.assemble(packet, executed)
        return self.frame

    def reset(self, character, seed, ascension=10, act=1, **options):
        if act != 1 or options.get("act_selection", "game") != "game":
            raise ValueError("The native campaign selects its acts at run creation")
        packet = self._request("reset", game=GAME, character="CHARACTER." + character.upper().removeprefix("CHARACTER."),
                               seed=str(seed), ascension=ascension, value_boundaries=self.record_value_boundaries)
        self.gate.new_episode(ascension=ascension)
        return self._publish(packet)

    def send(self, command):
        name = command["cmd"]
        if name in COMMANDS:
            return self._continuation(command)
        if name == "start_run":
            return self.reset(command["character"], command["seed"], command["ascension"],
                              act_selection=command.get("act_selection", "game"))
        if name == "advance_to_boundary":
            if self.frame is None:
                raise ValueError("No active campaign")
            return self.gate.frame if self.gate.frame is not None else dict(self.frame, events=[])
        if name == "reseed":
            return self.reseed(command["seed"])
        if name == "execute_candidate":
            index, event = self.gate.resolve(command)
            if index is None:
                return event
            packet = self._request("step", index=index)
            self.gate.invalidate()
            return self._publish(packet, event)
        raise ValueError(f"Unsupported training command {name}")

    def reseed(self, seed):
        return self.backend.request("reseed", seed=seed)

    def close(self):
        self.backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
