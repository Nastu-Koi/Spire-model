"""Map checkpoints, independent combat practice and the combat critic's valuation map."""
COMMANDS = frozenset(("checkpoint", "enable_value_boundaries", "fight_value_boundary",
                      "resume_save", "resume_fight", "read_value_map"))


class Continuations:
    def import_native_checkpoint(self, save, actions=None, *, reseeds=()):
        from .native_checkpoint import import_native_checkpoint
        return import_native_checkpoint(self.backend,save,actions,reseeds=reseeds)

    def checkpoint(self):
        return self.backend.request("map_checkpoint")

    def resume(self, save):
        self._resume_packet("resume_map", save)
        return self.frame

    def resume_fight(self, row):
        return self._resume_packet("resume_fight", row["save"], encounter=row["encounter"],
                                   **({"fresh_seed": row["fresh_seed"]} if "fresh_seed" in row else {}))

    def _resume_packet(self, mode, save, **fields):
        if "spire_standalone" not in save:
            save = self.import_native_checkpoint(save)
        packet = self.backend.request(mode, save=save, observation="training",
                                      privileged=self.privileged or mode=="value_map",
                                      value_boundaries=self.record_value_boundaries, **fields)
        initialization = "fight-resume-v1" if mode=="resume_fight" else "act-resume-v1"
        ascension = save["spire_standalone"].get("ascension", 10)
        self.gate.new_episode(initialization=initialization, ascension=ascension)
        if mode=="value_map" and not packet["core"]["legal"]:
            return self._closed_map(packet)
        return self._publish(packet)

    def value_map(self, save):
        return self._resume_packet("value_map", save)

    def _continuation(self, command):
        name = command["cmd"]
        if "public_history" in command:
            command = dict(command,save={**command["save"],"spire_public_history":command["public_history"]})
        if name=="enable_value_boundaries":
            self.record_value_boundaries = True
            if self.frame is not None:
                return self.backend.request(name)
            return {"type":"ok"}
        if name=="checkpoint":
            return {"type":"map_checkpoint", "save":self.checkpoint()}
        if name=="fight_value_boundary":
            return self.backend.request(name,died=command["died"])
        if name=="resume_save":
            self.resume(command["save"])
            return {"type":"resume_installed", "initialization":"act-resume-v1"}
        if name=="resume_fight":
            return self.resume_fight(command)
        return self.value_map(command["save"])
