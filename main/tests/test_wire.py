from types import SimpleNamespace

import numpy as np
import pytest
import torch

from main.play import wire


@pytest.mark.parametrize("moved", [False, True])
def test_joined_expands_only_nonempty_buckets(monkeypatch, moved):
    lengths = np.array([[2, 0, 0, 1], [0, 0, 3, 0], [1, 0, 0, 2]])
    buffers = [np.arange(k * 10, k * 10 + 3, dtype=np.int32) for k in range(3)]
    moves = np.where(lengths == 0, 99, 0)
    moves[2, 0] = -4 if moved else 0
    calls = []
    repeat = torch.repeat_interleave

    def record(values, repeats, *, output_size):
        calls.append(repeats.tolist())
        return repeat(values, repeats, output_size=output_size)

    monkeypatch.setattr(torch, "repeat_interleave", record)
    result, bounds = wire._joined(buffers, lengths, "cpu", moves)
    assert result.dtype == torch.int64
    assert result.tolist() == [0, 1, 16 if moved else 20, 10, 11, 12, 2, 21, 22]
    assert bounds.dtype == np.int64
    assert bounds.tolist() == [0, 3, 3, 6, 9]
    assert calls == [[2, 1, 3, 1, 2]] * (2 if moved else 1)


@pytest.mark.parametrize("messages", [1, 3])
@pytest.mark.parametrize("integer", [False, True])
def test_empty_join(messages, integer):
    lengths = np.zeros((messages, 4), dtype=np.int64)
    empty = np.empty(0, np.int32) if integer else np.empty((0, wire.NUMBER_WIDTH), np.float32)
    result, bounds = wire._joined([empty] * messages, lengths, "cpu", lengths if integer else None)
    assert tuple(result.shape) == empty.shape
    assert result.device.type == "cpu"
    assert result.dtype == (torch.int64 if integer else torch.float32)
    assert bounds.tolist() == [0] * 5


def test_number_rows_preserve_float_bits():
    bits = np.array([[0, 0x80000000], [0x7fc00035, 0x7f800000], [1, 2]], np.uint32)
    rows = bits.view(np.float32)
    result, bounds = wire._joined([rows[:2], rows[2:]], np.array([[0, 2], [1, 0]]), "cpu")
    assert result.dtype == torch.float32
    np.testing.assert_array_equal(result.numpy().view(np.uint32), bits[[2, 0, 1]])
    assert bounds.tolist() == [0, 1, 3]


@pytest.mark.parametrize("precomputed", [False, True])
@pytest.mark.parametrize("messages", [1, 2])
def test_host_field_offsets(messages, precomputed):
    headers = np.array([[2, 0, 2, 0], [0, 0, 1, 1]])[:messages]
    payloads = [(None, np.array(row, dtype=np.int32)) for row in ([1, 2, -3, 4], [-5, 6])]
    offsets = headers.cumsum(axis=1) - headers if precomputed else None
    for index, expected in enumerate(([1, 2], [], [-3, 4, -5][:messages + 1], [6][:messages - 1])):
        result = wire._host_field(payloads[:messages], headers, index, offsets)
        assert result.dtype == np.int64
        assert result.tolist() == expected


def test_unpack_single_bucket_keeps_program_coordinates(monkeypatch):
    bucket = 1
    values = {
        "rows": [1, 1, 1, 1], "ids": [2, 3, 4, 5], "kinds": [6, 7, 8, 9],
        "lengths": [2, 2], "nodes": [0, 1, 2, 3], "slots": [10, 11],
        "edge_program": [1], "edge_source": [0], "edge_target": [1], "edge_relation": [7],
        "binding_targets": [3], "binding_sources": [8], "binding_roles": [4],
    }
    header = np.zeros(wire.HEADER, dtype=np.int64)
    for name, data in values.items():
        header[wire._group(bucket, name)] = len(data)
    integers = np.concatenate([values[name] for name in wire.GROUP]).astype(np.int32)
    numbers = np.arange(4 * wire.NUMBER_WIDTH, dtype=np.float32)
    header[wire.INTEGERS + 1 + bucket] = numbers.size
    header[wire.INTEGERS + wire.NUMBERS + wire.GROUPS + bucket] = 2
    header[-wire.WIDTHS + 1 + bucket] = 1
    tables = SimpleNamespace(tokens=torch.empty(0), host_counts=np.zeros(0, np.int64))

    def unexpected_cat(*args, **kwargs):
        pytest.fail("a single present bucket should use its fields directly")

    monkeypatch.setattr(torch, "cat", unexpected_cat)
    decisions, _ = wire.unpack([(header, integers, numbers, [])], tables)
    group, = decisions.batch.programs
    assert group.length == 2
    assert group.edges.tolist() == [[1, 0, 1, 7]]
    for name in ("nodes", "lengths", "slots", "binding_targets", "binding_sources", "binding_roles"):
        assert getattr(group, name).tolist() == values[name]
    assert group.fields.ids[:, 0].tolist() == values["ids"]
    np.testing.assert_array_equal(group.fields.numbers.numpy(), numbers.reshape(4, 1, -1))


def test_pinned_ring_grows_until_full_and_reuses_oldest_slot(monkeypatch):
    recorded = []
    waited = []

    class Event:
        def query(self):
            return self.ready

        def record(self, stream):
            self.ready = False
            recorded.append(self)

        def synchronize(self):
            if not self.ready:
                waited.append(self)
            self.ready = True

    empty = torch.empty

    def host_empty(shape, *, device, dtype, pin_memory):
        assert pin_memory
        return empty(shape, device=device, dtype=dtype)

    monkeypatch.setattr(torch, "empty", host_empty)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    ring = wire._PinnedRing()

    def copy(value):
        data = np.array([value], dtype=np.int64)
        assert ring.copy([data], len(data), torch.device("cpu:0")).item() == value

    copy(0)
    recorded[0].ready = True
    copy(1)
    assert recorded[0] is recorded[1]
    for value in range(2, 17):
        copy(value)
    assert len(set(recorded)) == 16
    assert waited == []

    copy(17)
    copy(18)
    assert waited == [recorded[1], recorded[2]]
    assert recorded[-2:] == waited
