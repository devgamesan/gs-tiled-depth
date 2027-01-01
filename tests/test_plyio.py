"""Regression tests for Gaussian PLY input validation and precision."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from gs_tiled_depth import cli, stitched
from gs_tiled_depth.config import load_config
from gs_tiled_depth.plyio import read_gaussian_ply

_FIELDS = (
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
)


def _write_ply(
    path: Path,
    rows: list[tuple[float, ...]],
    *,
    binary: bool,
    coord_type: str = "float",
    opacity_property: str = "opacity",
    prefix_header: str = "",
    prefix_body: bytes = b"",
    suffix_header: str = "",
    suffix_body: bytes = b"",
) -> Path:
    fmt = "binary_little_endian 1.0" if binary else "ascii 1.0"
    props = [
        (name, coord_type if name in {"x", "y", "z"} else "float")
        for name in (*_FIELDS, opacity_property)
    ]
    header = (
        f"ply\nformat {fmt}\n{prefix_header}element vertex {len(rows)}\n"
        + "".join(f"property {kind} {name}\n" for name, kind in props)
        + f"{suffix_header}end_header\n"
    ).encode("ascii")
    if binary:
        dtype = np.dtype(
            [(name, "<f8" if kind in {"double", "float64"} else "<f4") for name, kind in props]
        )
        records = np.asarray(rows, dtype=dtype)
        body = prefix_body + records.tobytes() + suffix_body
    else:
        lines = []
        for row in rows:
            parts = []
            for value, (_, kind) in zip(row, props, strict=True):
                if kind in {"double", "float64"}:
                    parts.append(f"{float(value):.17g}")
                else:
                    parts.append(repr(float(value)))
            lines.append(" ".join(parts) + "\n")
        body = prefix_body + "".join(lines).encode("ascii") + suffix_body
    path.write_bytes(header + body)
    return path


def _sample_row(
    *,
    x: float = 1.0,
    y: float = 2.0,
    z: float = 3.0,
    scale_0: float = -2.0,
    rot_0: float = 1.0,
    opacity: float = 0.5,
) -> tuple[float, ...]:
    return (x, y, z, scale_0, -2.0, -2.0, rot_0, 0.0, 0.0, 0.0, opacity)


def _metadata_kwargs(**overrides):
    base = {
        "source_sha256": "abc123",
        "tile_size": 1.0,
        "overlap": 0.1,
        "voxel_size": 0.05,
        "views": 8,
        "resolution": (64, 64),
        "fov_degrees": 60.0,
        "alpha_threshold": 0.5,
        "camera_margin": 1.1,
        "clip_radius_factor": 2.0,
        "truncation_voxels": 4.0,
        "anchor_center": None,
        "anchor_size": None,
        "weld_match_tolerance_voxels": 0.5,
        "seam_plane_tolerance_voxels": 0.5,
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3),
        "normalized_tile_size": 1.0,
        "normalized_overlap": 0.1,
        "normalized_voxel_size": 0.05,
        "depth_method": "expected",
        "camera_layout": "orbit",
        "nbv_settings": {},
        "meters_per_unit": 1.0,
        "tsdf_backend": "open3d_scalable",
        "tsdf_settings": {},
        "use_3d_tiling": False,
        "vertical_tile_size": None,
        "vertical_overlap": 0.0,
        "vertical_grid_origin": 0.0,
        "normalized_vertical_origin": None,
        "floater_removal": {"enabled": False},
        "tile_simplification_enabled": False,
        "tile_simplification_ratio": 1.0,
        "tile_simplification_preserve_border": True,
        "up_axis": "Z",
        "selected_tiles": None,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("binary", [True, False])
def test_read_gaussian_ply_allows_posinf_logit_opacity(tmp_path: Path, binary: bool) -> None:
    path = _write_ply(
        tmp_path / "posinf.ply",
        [_sample_row(opacity=float("inf")), _sample_row(x=2.0, opacity=0.0)],
        binary=binary,
        opacity_property="opacity",
    )
    cloud = read_gaussian_ply(path)
    activated = cloud.activated_opacity()
    assert activated.dtype == np.float32
    assert activated[0] == np.float32(1.0)
    np.testing.assert_allclose(activated[1], np.float32(0.5))
    assert cloud.source_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert cloud.ascii_double_coordinates is False


@pytest.mark.parametrize(
    ("opacity_property", "field", "bad_value"),
    [
        ("opacity", "opacity", float("nan")),
        ("opacity", "opacity", float("-inf")),
        ("opacity_linear", "opacity", float("inf")),
        ("opacity_linear", "opacity", float("nan")),
        ("opacity", "scale_0", float("inf")),
        ("opacity", "scale_0", float("nan")),
        ("opacity", "rot_0", float("inf")),
        ("opacity", "rot_0", float("nan")),
        ("opacity", "x", float("inf")),
        ("opacity", "x", float("nan")),
    ],
)
@pytest.mark.parametrize("binary", [True, False])
def test_read_gaussian_ply_rejects_invalid_nonfinite_values(
    tmp_path: Path,
    binary: bool,
    opacity_property: str,
    field: str,
    bad_value: float,
) -> None:
    row_kwargs = {field: bad_value}
    path = _write_ply(
        tmp_path / "invalid.ply",
        [_sample_row(**row_kwargs)],
        binary=binary,
        opacity_property=opacity_property,
    )
    with pytest.raises(ValueError, match="non-finite"):
        read_gaussian_ply(path)


@pytest.mark.parametrize("binary", [True, False])
def test_read_gaussian_ply_rejects_nonempty_preceding_element(tmp_path: Path, binary: bool) -> None:
    prefix_header = "element camera 1\nproperty float id\n"
    prefix_body = np.asarray([7.0], dtype="<f4").tobytes() if binary else b"7.0\n"
    path = _write_ply(
        tmp_path / "preceding.ply",
        [_sample_row(x=1.0, y=2.0, z=3.0)],
        binary=binary,
        prefix_header=prefix_header,
        prefix_body=prefix_body,
    )
    with pytest.raises(ValueError, match="camera"):
        read_gaussian_ply(path)


def _mock_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stitched.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(stitched.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(stitched.torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(stitched.torch.cuda, "get_device_capability", lambda _device=None: (8, 6))


def test_reconstruct_stitched_rejects_preceding_element_before_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda(monkeypatch)
    prefix_header = "element camera 1\nproperty float id\n"
    prefix_body = np.asarray([7.0], dtype="<f4").tobytes()
    source = _write_ply(
        tmp_path / "preceding.ply",
        [_sample_row(x=1.0, y=2.0, z=3.0)],
        binary=True,
        prefix_header=prefix_header,
        prefix_body=prefix_body,
    )
    config = load_config("pipeline_config.indoor.sample.yaml")

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("checkpoint setup must not run for invalid element order")

    monkeypatch.setattr(stitched, "_build_tile_grid_and_metadata", _fail_if_called)

    with pytest.raises(ValueError, match="camera"):
        stitched.reconstruct_stitched(
            source,
            tmp_path / "out.usdc",
            config,
            work_dir=tmp_path / "work",
            overwrite=True,
        )


@pytest.mark.parametrize("binary", [True, False])
def test_read_gaussian_ply_allows_zero_count_predecessor_and_trailing_element(
    tmp_path: Path,
    binary: bool,
) -> None:
    prefix_header = "element camera 0\nproperty list uchar int ids\n"
    suffix_header = "element face 1\nproperty list uchar int vertex_indices\n"
    suffix_body = (
        b"\x03\x00\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00" if binary else b"3 0 1 0\n"
    )
    rows = [_sample_row(x=1.0, y=2.0, z=3.0), _sample_row(x=4.0, y=5.0, z=6.0)]
    path = _write_ply(
        tmp_path / "ordered.ply",
        rows,
        binary=binary,
        prefix_header=prefix_header,
        suffix_header=suffix_header,
        suffix_body=suffix_body,
    )
    cloud = read_gaussian_ply(path)
    assert cloud.count == 2
    np.testing.assert_allclose(cloud.positions, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_allclose(cloud.minimum, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(cloud.maximum, [4.0, 5.0, 6.0])


@pytest.mark.parametrize("coord_type", ["double", "float64"])
def test_read_gaussian_ply_preserves_ascii_double_coordinate_precision(
    tmp_path: Path,
    coord_type: str,
) -> None:
    rows = [
        _sample_row(x=1_000_000.00, y=2.0, z=3.0),
        _sample_row(x=1_000_000.03, y=2.0, z=3.0),
    ]
    ascii_path = _write_ply(
        tmp_path / f"ascii_{coord_type}.ply",
        rows,
        binary=False,
        coord_type=coord_type,
    )
    binary_path = _write_ply(
        tmp_path / f"binary_{coord_type}.ply",
        rows,
        binary=True,
        coord_type=coord_type,
    )
    ascii_cloud = read_gaussian_ply(ascii_path)
    binary_cloud = read_gaussian_ply(binary_path)

    assert ascii_cloud.ascii_double_coordinates is True
    assert binary_cloud.ascii_double_coordinates is False
    assert ascii_cloud.columns["x"].dtype == np.float64
    assert ascii_cloud.columns["y"].dtype == np.float64
    assert ascii_cloud.columns["z"].dtype == np.float64
    assert ascii_cloud.columns["scale_0"].dtype == np.float32
    assert ascii_cloud.columns["opacity"].dtype == np.float32

    separation = float(ascii_cloud.columns["x"][1] - ascii_cloud.columns["x"][0])
    assert abs(separation - 0.03) <= 1e-9
    np.testing.assert_allclose(ascii_cloud.minimum, binary_cloud.minimum, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(ascii_cloud.maximum, binary_cloud.maximum, rtol=0.0, atol=1e-9)


def test_read_gaussian_ply_keeps_ordinary_ascii_float_as_float32(tmp_path: Path) -> None:
    path = _write_ply(
        tmp_path / "ascii_float.ply",
        [_sample_row(x=1.25, y=2.5, z=3.75)],
        binary=False,
        coord_type="float",
    )
    cloud = read_gaussian_ply(path)
    assert cloud.ascii_double_coordinates is False
    for name in ("x", "y", "z", "scale_0", "opacity"):
        assert cloud.columns[name].dtype == np.float32
    np.testing.assert_allclose(cloud.positions[0], [1.25, 2.5, 3.75])


@pytest.mark.parametrize(
    ("header", "expected_tokens"),
    [
        (
            "ply\nformat\nelement vertex 1\nproperty float x\nend_header\n",
            ("line 2", "format"),
        ),
        (
            "ply\nformat ascii 1.0\nelement vertex\nproperty float x\nend_header\n",
            ("line 3", "element vertex"),
        ),
        (
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty bogus x\nend_header\n",
            ("line 4", "bogus"),
        ),
        (
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nelement vertex 1\nend_header\n",
            ("line 5", "duplicate"),
        ),
        (
            "ply\nformat ascii 1.0\nelement vertex -1\nproperty float x\nend_header\n",
            ("line 3", "element vertex -1"),
        ),
    ],
)
def test_cli_reports_malformed_ply_header_without_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    header: str,
    expected_tokens: tuple[str, ...],
) -> None:
    _mock_cuda(monkeypatch)
    ply_path = tmp_path / "malformed.ply"
    ply_path.write_text(header, encoding="ascii")
    output_path = tmp_path / "out.usdc"

    code = cli.main(
        [
            "reconstruct",
            str(ply_path),
            "--output",
            str(output_path),
            "--config",
            "pipeline_config.indoor.sample.yaml",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "Traceback" not in captured.err
    assert "error: " in captured.err
    for token in expected_tokens:
        assert token in captured.err


def test_generation_metadata_versions_only_ascii_double_coordinates() -> None:
    base_meta = stitched._build_generation_metadata(**_metadata_kwargs())
    false_meta = stitched._build_generation_metadata(
        **_metadata_kwargs(ascii_double_coordinates=False)
    )
    true_meta = stitched._build_generation_metadata(
        **_metadata_kwargs(ascii_double_coordinates=True)
    )

    assert base_meta == false_meta
    assert "ply_ascii_double_coordinates" not in base_meta
    assert true_meta["ply_ascii_double_coordinates"] == 1

    base_hash = hashlib.sha256(json.dumps(base_meta, sort_keys=True).encode()).hexdigest()
    true_hash = hashlib.sha256(json.dumps(true_meta, sort_keys=True).encode()).hexdigest()
    assert base_hash != true_hash
