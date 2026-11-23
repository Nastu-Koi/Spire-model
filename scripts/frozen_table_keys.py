"""Collision-safe table identities for the frozen teacher wire implementation."""


class ContentKey:
    __slots__ = ("value", "hashed")

    def __init__(self, value):
        self.value, self.hashed = value, hash(value)

    def __hash__(self):
        return self.hashed

    def __eq__(self, other):
        if not isinstance(other, ContentKey):
            return NotImplemented
        return self.value == other.value


def install(wire, effect_type, field_row_type):
    """Apply the key compatibility shim inside a disposable frozen process."""

    def row_key(row):
        key = getattr(row, "digest", None)
        if not isinstance(key, ContentKey):
            key = ContentKey(
                tuple((field.name, field.symbol, tuple(field.number)) for field in row)
            )
            if isinstance(row, field_row_type):
                row.digest = key
        return key

    def program_key(effect):
        key = effect._digest
        if not isinstance(key, ContentKey):
            key = ContentKey((tuple(map(row_key, effect.nodes)), tuple(effect.edges)))
            effect._digest = key
        return key

    wire.row_digest = row_key
    wire.hash = ContentKey
    effect_type.digest = property(program_key)
