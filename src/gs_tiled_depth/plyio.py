"""Memory-mapped Graphdeco Gaussian PLY reader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gaussian_geometry import _activated_opacity

PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


@dataclass
class GaussianPly:
    path: Path
    count: int
    columns: dict[str, np.ndarray]
    source_sha256: str
    minimum: np.ndarray
    maximum: np.ndarray

    @property
    def positions(self) -> np.ndarray:
        return np.column_stack((self.columns["x"], self.columns["y"], self.columns["z"]))

    def positions_at(self, indices: np.ndarray | slice) -> np.ndarray:
        return np.column_stack([self.columns[axis][indices] for axis in ("x", "y", "z")])

    def activated_opacity(self, indices: np.ndarray | slice | None = None) -> np.ndarray:
        return _activated_opacity(self.columns, indices)


def _header(path: Path):
    properties: list[tuple[str, str]] = []
    count = None
    format_name = None
    offset = 0
    in_vertex = False
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("PLY header ended before end_header")
            offset += len(line)
            decoded = line.decode("ascii").strip()
            parts = decoded.split()
            if not parts:
                continue
            if parts[0] == "format":
                format_name = parts[1]
            elif parts[:2] == ["element", "vertex"]:
                count = int(parts[2])
                in_vertex = True
            elif parts[0] == "element":
                in_vertex = False
            elif parts[0] == "property" and in_vertex:
                if len(parts) != 3 or parts[1] == "list":
                    raise ValueError("Gaussian PLY vertex properties must be scalar values")
                properties.append((parts[2], parts[1]))
            elif parts[0] == "end_header":
                break
    if count is None or count < 1:
        raise ValueError("PLY has no Gaussian vertices")
    if format_name not in {"binary_little_endian", "binary_big_endian", "ascii"}:
        raise ValueError(f"unsupported PLY format: {format_name}")
    names = {name for name, _ in properties}
    required = {
        "x",
        "y",
        "z",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    }
    missing = required - names
    if missing:
        raise ValueError(f"PLY is missing Gaussian properties: {', '.join(sorted(missing))}")
    if "opacity" not in names and "opacity_linear" not in names:
        raise ValueError(
            "PLY is missing an opacity property: expected 'opacity' or 'opacity_linear'"
        )
    return count, properties, format_name, offset


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_gaussian_ply(path: str | Path) -> GaussianPly:
    source = Path(path).resolve()
    count, properties, format_name, body_offset = _header(source)
    byte_order = "<" if format_name == "binary_little_endian" else ">"
    dtype = np.dtype([(name, byte_order + PLY_TYPES[kind]) for name, kind in properties])
    if format_name == "ascii":
        with source.open("rb") as stream:
            for _ in _header_lines(source):
                stream.readline()
            rows = [stream.readline().split() for _ in range(count)]
        values = np.asarray(rows, dtype=np.float32)
        if values.shape != (count, len(properties)):
            raise ValueError("ASCII PLY vertex data does not match its header")
        columns = {name: values[:, index] for index, (name, _) in enumerate(properties)}
    else:
        records = np.memmap(source, dtype=dtype, mode="r", offset=body_offset, shape=(count,))
        columns = {name: records[name] for name, _ in properties}
    minimum = np.full(3, np.inf, dtype=np.float64)
    maximum = np.full(3, -np.inf, dtype=np.float64)
    axes = tuple(np.asarray(columns[name]) for name in ("x", "y", "z"))
    checked_attributes = tuple(
        np.asarray(columns[name])
        for name in (
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
            "opacity",
            "opacity_linear",
        )
        if name in columns
    )
    chunk_size = 1_000_000
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        positions = np.column_stack([axis[start:stop] for axis in axes])
        if not np.isfinite(positions).all():
            raise ValueError("PLY positions contain non-finite values")
        for attr in checked_attributes:
            if not np.isfinite(attr[start:stop]).all():
                raise ValueError("PLY attributes contain non-finite values")
        minimum = np.minimum(minimum, positions.min(axis=0))
        maximum = np.maximum(maximum, positions.max(axis=0))
    return GaussianPly(
        path=source,
        count=count,
        columns=columns,
        source_sha256=_file_sha256(source),
        minimum=minimum,
        maximum=maximum,
    )


def _header_lines(path: Path):
    with path.open("rb") as stream:
        for line in stream:
            yield line
            if line.strip() == b"end_header":
                break
