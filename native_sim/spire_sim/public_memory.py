"""Project publicly witnessed draw-pile placements onto frame-local references."""


def memory_view(snapshot, uid_refs):
    memory = list(snapshot["memory"])
    relations = []
    previous = None
    order = 0
    for placement in snapshot.get("known_draw", ()):
        reference = uid_refs.get(placement["uid"])
        if reference is None:
            continue
        row = {key: value for key, value in placement.items() if key != "uid"}
        row.update(owner_ref=reference, draw_order=order)
        memory.append(row)
        if previous is not None:
            relations.append({"source": previous, "target": reference, "role": "known_draw_before"})
        previous = reference
        order += 1
    return {"memory": memory, "relations": relations}
