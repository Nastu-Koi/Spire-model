"""The advantage file of a round's wave, kept beside the wave's shards.

A wave's advantages (an outside round's GAE, `main/iterate.py`; a fight round's,
`main/learn/fight_groups.py`) are written once, into the wave's
directory beside its shards (`advantages.json.gz`), with what they were computed from.
The shards are not touched. A decision is named by its run and its place among the
run's macro-actions, as `data.Sample` names it; each entry keeps the decision's value
(its baseline) and its advantage.
"""

import gzip
import json
import math
from pathlib import Path

import orjson

FILE = "advantages.json.gz"
FORMAT = "rollout-advantages-v1"


def summary(values):
    """Count, mean, deviation and range of a list of advantages."""
    if not values:
        return dict(n=0)
    mean = sum(values) / len(values)
    return dict(n=len(values), mean=round(mean, 5),
                std=round(math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)), 5),
                min=round(min(values), 5), max=round(max(values), 5))


def write(directory, identity, runs, *, targets=None, aux=None):
    """Write a wave's advantages. `identity` says what they were computed from;
    `runs` maps a run id to its decisions in order, each (macro index, value,
    advantage)."""
    path = Path(directory) / FILE
    decisions = [entry for entries in runs.values() for entry in entries]
    if any(not (math.isfinite(entry[1]) and math.isfinite(entry[2])) for entry in decisions):
        raise ValueError("Out of range float values are not JSON compliant")
    document = dict(format=FORMAT, **identity, runs=len(runs), decisions=len(decisions),
                    advantage=summary([entry[2] for entry in decisions]),
                    advantages={run: [[index, round(value, 6), round(advantage, 6)]
                                      for index, value, advantage in entries] for run, entries in runs.items()})
    if targets is not None:
        document["targets"] = targets
    if aux is not None:
        document["aux"] = aux
    temporary = path.with_name(path.name + ".tmp")
    with gzip.open(temporary, "wb", compresslevel=1) as stream:
        stream.write(orjson.dumps(document, option=orjson.OPT_NON_STR_KEYS))
    temporary.replace(path)
    return {key: value for key, value in document.items() if key not in ("advantages", "targets", "aux")}


def header(directory):
    """What a round's advantage file says of itself, or None without one."""
    path = Path(directory) / FILE
    if not path.is_file():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        document = json.load(stream)
    if document.get("format") != FORMAT:
        raise ValueError(f"Unsupported advantage file {path}")
    return {key: value for key, value in document.items() if key not in ("advantages", "targets", "aux")}


def current(directory, identity):
    """Whether a round already holds the advantages `identity` describes."""
    found = header(directory)
    return found is not None and all(found.get(key) == value for key, value in identity.items())


def read(directories):
    """{(run id, macro index): advantage} of the rounds' advantage files."""
    table = {}
    for directory in directories:
        path = Path(directory) / FILE
        if not path.is_file():
            raise FileNotFoundError(f"Round {directory} has no advantages; compute them first")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            document = json.load(stream)
        if document.get("format") != FORMAT:
            raise ValueError(f"Unsupported advantage file {path}")
        for run, entries in document["advantages"].items():
            for index, _, advantage in entries:
                table[run, index] = advantage
    return table


def read_targets(directory):
    with gzip.open(Path(directory) / FILE, "rt", encoding="utf-8") as stream:
        document = json.load(stream)
    return {(run, index): target for run, entries in document["targets"].items() for index, target in entries}


def read_aux(directory):
    with gzip.open(Path(directory) / FILE, "rt", encoding="utf-8") as stream:
        document = json.load(stream)
    aux = document.get("aux") or {}
    return {(run, index): (float(won), float(hp_delta)) for run, entries in aux.items() for index, won, hp_delta in entries}
