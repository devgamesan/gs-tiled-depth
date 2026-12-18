# Development Guide

- Respond in the language used by the user.
- All user-visible text, including logs, CLI output, and error messages, must be in English.
- Use the `gh` command for all GitHub operations. Confirm that the target is a Git repository before performing GitHub operations.
- Choose commands appropriate for the current environment. When changing behavior or the CLI, check whether the README and sample configurations also need updating.
- Write only durable information users need in the README. Keep development history,
  internal implementation details, and task-specific experimental results in the
  relevant issue or pull request unless users need them to operate the project.
- Avoid over-engineering. Make the smallest change that satisfies the requirements; do not add abstractions, options, or compatibility code for hypothetical future needs.
- When testing with 3DGS input, always use real data. Ask the user for the path to the real data.
- Do not introduce OSS dependencies with GPL-family licenses or commercial licenses.
- Update `THIRD-PARTY-LICENSES.md` when adding OSS dependencies.

## Project

A Python CLI that reconstructs meshes from 3D Gaussian Splatting PLY files using tiled virtual depth and TSDF fusion. It uses Python 3.12 and `uv`. Actual reconstruction requires Linux, an NVIDIA GPU, a compatible driver, the CUDA Toolkit, and a C++ compiler. The gsplat CUDA extension may be built on the first reconstruction.

## Layout

- `src/gs_tiled_depth/cli.py`: CLI and entry points for each operation.
- `config.py` and the root-level `pipeline_config*.sample.yaml` files: configuration validation and examples. The samples are also included in the wheel.
- `stitched.py`, `tile_mesh.py`: tiled reconstruction, checkpoints, clipping, and stitching.
- `meshops.py`, `meshio.py`, `plyio.py`: mesh postprocessing, mesh I/O, and Gaussian PLY loading.
- `tests/`: pytest tests. `tools/compare_mesh_quality.py`: mesh quality comparison tool.

Reconstruction uses overlapping tiles, clips each mesh to its tile core, welds seams, and then applies postprocessing. Matching inputs, settings, and work directories allow checkpoints to be reused; consider checkpoint validity when changing related behavior. Output uses the input coordinate frame, and USD records the up axis and unit scale.

## Setup and Validation

Run from the repository root:

```bash
uv sync --locked
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run ty check src
```

CI runs the same lint, format, type, and test checks. Validation of actual GPU reconstruction depends on the available environment and input data; report when it could not be performed.
