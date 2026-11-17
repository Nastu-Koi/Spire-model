"""Whole-game macro proportions, independent of replay/group buffer size."""


def counts(segments):
    outside = fights = 0
    for segment in segments:
        outside += sum(not d.fight for d in segment.decisions)
        fights += segment.frameless + sum(d.fight for d in segment.decisions)
    if outside <= 0 or fights <= 0:
        raise ValueError("A joint round needs both outside and combat macro coverage")
    return dict(outside=outside, fights=fights)


def shares(natural, names):
    total = natural["outside"] + natural["fights"]
    return {names[0]: natural["outside"] / total, names[1]: natural["fights"] / total}
