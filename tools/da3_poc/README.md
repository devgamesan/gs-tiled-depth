# Depth Anything 3 depth experiment

The tools render an axis-aligned region from a real 3DGS PLY with Graphdeco color
coefficients and a Y-up source frame. The project environment handles gsplat and
the comparison. A separate environment handles pose-conditioned DA3-Small,
DA3-BASE or DA3-LARGE-1.1 inference. Use one GPU and a warm gsplat extension
cache when comparing timing across crops.

## Set up the isolated environment

From the repository root, set `RESULTS` to a local directory for the experiment.
The example downloads a pinned source archive and checkpoint. The patch makes
unused resize and export dependencies lazy and substitutes a NumPy
implementation of Umeyama similarity alignment with RANSAC for pose alignment.
It keeps the model forward pass, pixel preprocessing at the selected resolution
and DA3's depth scale application on the upstream API path. See the repository's
[third-party licenses](../../THIRD-PARTY-LICENSES.md) for notices.

```bash
set -euo pipefail
uv sync --locked
RESULTS=/path/to/depth-results
DA3_ENV="$(mktemp -d)/da3"
DA3_SOURCE="$DA3_ENV/source"
DA3_COMMIT=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
DA3_MODEL=DA3-LARGE-1.1
case "$DA3_MODEL" in
  DA3-SMALL)
    DA3_WEIGHTS=e08cab65ca0ec38e7826075418411ab90cab4da3
    DA3_SHA256=364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf
    ;;
  DA3-BASE)
    DA3_WEIGHTS=f4a6c9b3c95e41c82048423e3493a81ec3fa810e
    DA3_SHA256=e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5
    ;;
  DA3-LARGE-1.1)
    DA3_WEIGHTS=0e109ae307c5982f319a67cf6f9f99ccdc0ec97c
    DA3_SHA256=739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64
    ;;
  *) echo "Unsupported DA3 model: $DA3_MODEL" >&2; exit 2 ;;
esac
MODEL_ID="depth-anything/$DA3_MODEL"
CHECKPOINT="$RESULTS/model/$DA3_MODEL"

uv venv --python 3.12 "$DA3_ENV"
uv pip install --python "$DA3_ENV/bin/python" -r tools/da3_poc/requirements.txt
mkdir -p "$DA3_SOURCE" "$CHECKPOINT"
gh api "repos/ByteDance-Seed/Depth-Anything-3/tarball/$DA3_COMMIT" \
  | tar xz --strip-components=1 -C "$DA3_SOURCE"
patch -d "$DA3_SOURCE" -p1 < tools/da3_poc/da3.patch
for file in config.json model.safetensors; do
  curl --fail --location --output "$CHECKPOINT/$file" \
    "https://huggingface.co/depth-anything/$DA3_MODEL/resolve/$DA3_WEIGHTS/$file"
done
(
  cd "$CHECKPOINT"
  echo "$DA3_SHA256  model.safetensors" \
    | sha256sum --check
)
```

## Render, infer and compare

Continue in the setup shell so its environment variables remain available.
Set `PLY` to an existing input and replace the six values with crop bounds in the
PLY's XYZ units. The crop looks down from eight Fibonacci-distributed cameras
in the upper hemisphere. Degree-0 spherical harmonics provide RGB and the
default background is neutral gray. Pass `--background 0` and a second output
directory to test a black background with identical ED and alpha.

```bash
PLY=/path/to/scene_crop.ply
TILE="$RESULTS/tile"
MODEL_ID="depth-anything/$DA3_MODEL"

uv run python tools/da3_poc/render.py "$PLY" "$TILE" \
  --bounds -5 -1.5 2 1 1.35 8 --camera-arc-degrees 360 --views 20 --resolution 504
PYTHONPATH="src:$DA3_SOURCE/src" "$DA3_ENV/bin/python" -u tools/da3_poc/infer.py \
  "$TILE" "$CHECKPOINT" --model-id "$MODEL_ID" --verify-scale
uv run python tools/da3_poc/compare.py "$TILE"
```

The `render.npz` file contains RGB, camera-Z ED, alpha and world-to-camera
matrices. By default, the crop is rendered from eight Fibonacci-distributed
cameras in the upper hemisphere at 504×504 pixels. `--views` and `--resolution`
change camera count and native render size; resolution must be a multiple of
14. `--camera-arc-degrees 360` places views around a full azimuth ring at the
default eight-view layout's view 2 elevation. Camera-space X points right, Y
points down, and Z points forward.
Saved intrinsics use integer pixel centers. The gsplat rasterizer samples at
half-integer centers, so the rasterization call adds 0.5 to the principal point.
Virtual-world units equal the source PLY units. DA3 receives the saved camera
matrices and returns depth aligned to the input camera-baseline scale. The
optional scale check doubles the input baselines and measures the departure from
a proportional change in camera-Z depth.

`da3.npz` contains the corresponding DA3 depth, final calibration, raw
predicted extrinsics and confidence. The JSON files record calibration checks,
wall time, process peak RSS, NVML process VRAM sampled at 100 ms, and PyTorch
peak allocated and reserved bytes. The optional scale check runs after the
reported inference resource measurement. Stage wall times exclude downloads and
include input/output work. The first gsplat render can include CUDA compilation.

`comparison.json` records near/far and alpha coverage, paired depth differences,
and reprojection errors as fractions of target camera Z. It reports both all
supported pairs and the subset where neither method reprojects more than 2%
behind its target depth. The latter estimates visibility. The support and
behind-surface counts show how the estimated visibility affects the comparison.
A region can have good inter-view agreement with biased depth. Absolute accuracy
requires an independent geometric reference.

Inspect the RGB views before marking scanlines. Append
`--profile VIEW row LINE START STOP RGB_EDGE` or use `col` for a vertical
profile. Coordinates are zero-based and STOP is exclusive. Repeat the flag to
save multiple plots. The tool measures the strongest depth gradient within
12 pixels of the marked RGB edge. This is a visual reference, which can include
color or shading boundaries.

## Inspect raw ED and DA3 meshes

Run the PoC mesh extraction after comparing depth. It integrates the saved
images from the same cameras into two separate Open3D scalable TSDF volumes
with the same 0.05-unit voxels and four-voxel truncation band. It writes both
USDC files, records counts and bounds, and renders matched oblique, side and top
views to PNG. `--confidence-percentile P` optionally removes the bottom P
percent of valid DA3 confidence values per view and applies the same retained
pixels to both reconstructions for a matched comparison.

```bash
uv run python tools/da3_poc/mesh.py "$RESULTS"
```

The tool clips both extracted surfaces to their common source-coordinate crop
bounds, without sealing crop boundaries. It skips mesh cleanup, smoothing, hole
filling and simplification. These are raw PoC outputs. Their topology and
silhouettes are for visual comparison and do not establish absolute geometric
accuracy.

The per-scene directory contains `ED.usdc`, `DA3.usdc`,
`mesh-comparison.png` and `mesh-comparison.json`. The JSON records the camera
archive hashes, parameters, face counts and extents before and after crop
clipping.

## Vary camera spacing and TSDF truncation

To study camera overlap, repeat the render with `--camera-arc-degrees 60` or
`--camera-arc-degrees 120` and a fresh tile directory, then rerun inference and
comparison there. Arc layouts keep the elevation and distance fixed at the
default eight-view hemisphere layout's view 2, so changing `--views` changes
azimuth spacing only. Keep the crop, background and image resolution fixed. A
narrower arc changes both the stereo baseline and the surfaces visible to the
cameras.

For a TSDF-only comparison, reuse saved depth archives and pass
`--truncation-voxels 8` to the mesh tool. The mesh stage uses the intersection
of valid samples from both depth estimates and validates the saved calibration.
Use `--output-dir` to keep each setting's mesh outputs.
