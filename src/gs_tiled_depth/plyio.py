"""Memory-mapped Graphdeco Gaussian PLY reader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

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
    invalid_opacity_indices: np.ndarray

    @property
    def positions(self) -> np.ndarray:
        return np.column_stack((self.columns["x"], self.columns["y"], self.columns["z"]))

    def positions_at(self, indices: np.ndarray) -> np.ndarray:
        return np.column_stack([self.columns[axis][indices] for axis in ("x", "y", "z")])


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
        "opacity",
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
    invalid_opacity_chunks = []
    axes = tuple(np.asarray(columns[name]) for name in ("x", "y", "z"))
    chunk_size = 1_000_000
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        positions = np.column_stack([axis[start:stop] for axis in axes])
        if not np.isfinite(positions).all():
            raise ValueError("PLY positions contain non-finite values")
        for name in (
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        ):
            if not np.isfinite(columns[name][start:stop]).all():
                raise ValueError(f"PLY {name} values contain non-finite values")
        opacity = columns["opacity"][start:stop]
        # Opacity stores logits. Infinite logits describe saturated opacities.
        valid_opacity = ~np.isnan(opacity)
        if not valid_opacity.all():
            invalid_opacity_chunks.append(np.flatnonzero(~valid_opacity).astype(np.int64) + start)
        if valid_opacity.any():
            minimum = np.minimum(minimum, positions[valid_opacity].min(axis=0))
            maximum = np.maximum(maximum, positions[valid_opacity].max(axis=0))
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise ValueError("PLY has no Gaussians with defined opacity")
    invalid_opacity_indices = (
        np.concatenate(invalid_opacity_chunks)
        if invalid_opacity_chunks
        else np.empty(0, dtype=np.int64)
    )
    return GaussianPly(
        path=source,
        count=count,
        columns=columns,
        source_sha256=_file_sha256(source),
        minimum=minimum,
        maximum=maximum,
        invalid_opacity_indices=invalid_opacity_indices,
    )


def _header_lines(path: Path):
    with path.open("rb") as stream:
        for line in stream:
            yield line
            if line.strip() == b"end_header":
                break
