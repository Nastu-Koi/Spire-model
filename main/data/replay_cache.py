"""Optional local replay records for a wave's immutable gzip shards."""

import io
import json
import os
import pickle
import shutil
import struct
from dataclasses import replace
from pathlib import Path

from main.encoding.representation import Observation


_LENGTH = struct.Struct("<Q")
_RUN_FIELDS = ("run_id", "character", "victory", "outcome", "source", "ascension", "reward_version", "schema")
_MACRO_FIELDS = ("phase", "fight", "act", "temperature", "old_log_prob", "base_log_prob", "reward", "sampled_value")


def strip_observation(obs: Observation) -> Observation:
    return replace(obs, _source=None, _digest=None)


def encode_run_cache(run, replay_macros) -> bytes:
    """Join final rewards to worker-captured steps, retaining the original macro indices."""
    record = {key: run.get(key) for key in _RUN_FIELDS}
    record["macros"] = []
    for macro, captured in zip(run["macros"], replay_macros, strict=True):
        row = {key: macro[key] for key in _MACRO_FIELDS if key in macro}
        row.update(replay_steps=[step for step, _ in captured],
                   privileged_row=captured[0][1] if captured else None)
        record["macros"].append(row)
    return pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)


def _meta(vocabulary_digest, encoding_version):
    return dict(format=1, vocabulary_digest=vocabulary_digest, encoding_version=encoding_version)


def _matches(root, meta):
    try:
        return json.loads((root / "meta.json").read_bytes()) == meta
    except (ValueError, OSError):
        return False


def remove_cache(directory):
    root = Path(directory) / "replay-cache"
    if root.is_symlink():
        root.unlink()
    elif root.exists():
        shutil.rmtree(root)


def _path(root, shard_name):
    shard = Path(shard_name)
    if shard.is_absolute() or ".." in shard.parts or not shard.name:
        raise ValueError("Expected a wave-relative shard name")
    return root / shard.with_name(shard.name + ".rc")


class ReplayCacheWriter:
    def __init__(self, directory, vocabulary_digest, encoding_version, resume=False):
        self.root = Path(directory) / "replay-cache"
        meta = _meta(vocabulary_digest, encoding_version)
        if not resume or not _matches(self.root, meta):
            remove_cache(directory)
            self.root.mkdir(parents=True)
            (self.root / "meta.json").write_text(json.dumps(meta))
        self.stream = self.path = None

    def write(self, shard_name, payload_bytes):
        path = _path(self.root, shard_name)
        if self.path != path:
            self.close()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.stream = path.open("ab")
            self.path = path
        self.stream.write(_LENGTH.pack(len(payload_bytes)))
        self.stream.write(payload_bytes)
        self.stream.flush()

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = self.path = None


def read_shard_cache(directory, shard_name, *, vocabulary_digest, encoding_version,
                     expected_run_ids=None) -> dict[str, dict] | None:
    """Read trusted, locally generated pickle records. A cache miss covers the whole shard."""
    root = Path(directory) / "replay-cache"
    if not _matches(root, _meta(vocabulary_digest, encoding_version)):
        return None
    records = {}
    try:
        with _path(root, shard_name).open("rb") as stream:
            end = os.fstat(stream.fileno()).st_size
            while header := stream.read(_LENGTH.size):
                size, = _LENGTH.unpack(header)
                if size > end - stream.tell():
                    return None
                payload = io.BytesIO(stream.read(size))
                record = pickle.load(payload)
                if payload.tell() != size:
                    return None
                run_id = record["run_id"]
                if not isinstance(run_id, str) or not run_id or run_id in records:
                    return None
                records[run_id] = record
    except Exception:
        # Pickle reconstruction can also fail inside a versioned observation or numpy type.
        return None
    if not records or (expected_run_ids is not None and not records.keys() >= set(expected_run_ids)):
        return None
    return records
