import pytest
import torch

from gs_tiled_depth.virtual_depth import _render_opacity_median


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Warp parity")
@pytest.mark.parametrize(
    ("opacities", "depths", "final_opacity", "expected"),
    [
        ([0.001, 0.125], [1.0, 7.0], 0.25, 7.0),
        ([0.125, 0.25], [8.0, 4.0], 0.0, 4.0),
        ([1.0, 0.95, 0.2, 0.2, 0.2], [8.0, 1.0, 0.8, 0.7, 4.0], 1.0, 4.0),
        ([], [], 0.0, 0.0),
    ],
    ids=["inclusive-tie-and-cutoff", "zero-opacity-and-minimum", "batch-restart", "empty"],
)
def test_warp_opacity_median_matches_gsplat_index_path(opacities, depths, final_opacity, expected):
    pytest.importorskip("warp")
    from gs_tiled_depth._opacity_median_warp import render_opacity_median_warp

    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) < (8, 6):
        pytest.skip("Warp opacity median requires CUDA compute capability 8.6 or newer")
    stream = torch.cuda.Stream(device)
    with torch.cuda.stream(stream):
        count = len(depths)
        meta = {
            "means2d": torch.full((count, 2), 0.5, dtype=torch.float32, device=device),
            "conics": torch.zeros((count, 3), dtype=torch.float32, device=device),
            "opacities": torch.tensor(opacities, dtype=torch.float32, device=device),
            "depths": torch.tensor(depths, dtype=torch.float32, device=device),
            "isect_offsets": torch.tensor([[[0, count]]], dtype=torch.int32, device=device),
            "flatten_ids": torch.arange(count, dtype=torch.int32, device=device),
            "width": 3,
            "height": 1,
            "tile_size": 2,
        }
        alpha = torch.full((1, 1, 3, 1), final_opacity, dtype=torch.float32, device=device)
        candidate = render_opacity_median_warp(meta, alpha)
        reference = _render_opacity_median(meta, alpha)
        assert torch.equal(candidate, reference)
        assert candidate.tolist() == [[expected, expected, 0.0]]
