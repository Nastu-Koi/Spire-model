"""Project a current public decision onto the pre-rebuild teacher's input contract."""


def teacher_frame(frame):
    # These imports resolve inside the selected frozen source in every teacher process.
    from main.encoding.frames import clean_entity, clean_public

    public = clean_public(frame["public"])
    selection = public.get("selection_context")
    if selection and selection.get("operation") == "transform":
        selection["destination"] = "unknown"
        selection.setdefault("known_masks", {})["destination"] = False

    entities = []
    alternatives = set()
    playing = set()
    for row in public["entities"]:
        kind = row.get("entity_type")
        ref = row.get("ref")
        owner = row.get("owner_ref") or ""
        if (kind == "pending_enchantment" or ref == "reward:active" or owner == "current_event"
                or (kind == "relic" and row.get("zone") == "reward" and owner.startswith("option:"))):
            continue
        if kind == "event" and ref == "current_event":
            row.pop("ref")
        elif kind == "enemy":
            row.pop("position", None)
        elif kind == "power":
            for key in ("counter", "used", "count", "remaining"):
                row.pop(key, None)
        elif kind == "card":
            row.pop("modifiers", None)
            if public["phase"] == "rest_site":
                row.pop("after_upgrade", None)
            if row.get("zone") == "play":
                playing.add(ref)
        elif kind == "reward_alternative":
            alternatives.add(ref)
        entities.append(row)
    public["entities"] = entities

    known_draws = []
    memory = []
    ranged = False
    for row in public["memory"]:
        if row.get("entity_type") == "known_draw_position":
            if "position" not in row:
                ranged = True
                continue
            known_draws.append((row["position"], row["owner_ref"]))
        if row.get("entity_type") == "history_rule" and row.get("content_id") in {
            "history_course_this_turn", "history_course_last_player_turn",
        }:
            continue
        memory.append(row)
    public["memory"] = memory
    public["relations"] = [
        edge for edge in public["relations"]
        if not (edge["role"] == "offers" and (edge["source"] == "reward:active" or edge["target"] in alternatives)
                or edge["role"] == "target" and edge["source"] in playing
                or edge["role"] == "known_draw_before" and ranged)
    ]
    if ranged:
        ordered = [ref for _, ref in sorted(known_draws)]
        public["relations"].extend(dict(source=a, target=b, role="known_draw_before")
                                   for a, b in zip(ordered, ordered[1:]))

    candidates = [clean_entity(c, action=True) for c in frame["legal"]["candidates"]]
    for bank in (public.get("decoder_bank", []), candidates):
        for action in bank:
            if action.get("verb") == "PLAY_CARD":
                action.pop("public_previews", None)
                action.pop("hits", None)
    return {"public": public, "legal": {"candidates": candidates}}


def observation(frame, **reading):
    from main.encoding.representation import observation as frozen_observation

    return frozen_observation(teacher_frame(frame), cleaned=True, **reading)
