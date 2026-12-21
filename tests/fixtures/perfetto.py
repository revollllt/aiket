"""An independent reader for the subset of protobuf used by Perfetto exports."""
from collections import defaultdict
from typing import cast

WireFields = dict[int, list[int | bytes]]


def fields(blob: bytes) -> WireFields:
    """Read the wire types emitted by the trace writer independently."""
    position = 0
    result: WireFields = defaultdict(list)

    def read_uint() -> int:
        nonlocal position
        value = shift = 0
        while True:
            octet = blob[position]
            position += 1
            value |= (octet & 127) << shift
            if octet < 128:
                return value
            else:
                shift += 7

    while position < len(blob):
        number, wire = divmod(read_uint(), 8)
        if wire == 0:
            result[number].append(read_uint())
        elif wire in (1, 2):
            length = 8 if wire == 1 else read_uint()
            end = position + length
            if end > len(blob):
                raise ValueError('Truncated protobuf field')
            result[number].append(blob[position:end])
            position = end
        else:
            raise ValueError(f'Unexpected protobuf wire type {wire}')
    return result


def messages(row: WireFields, field: int) -> list[WireFields]:
    return [fields(cast(bytes, v)) for v in row.get(field, [])]
