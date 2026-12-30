"""Experimental fused opacity median for packed gsplat CUDA metadata."""

import torch
import warp as wp

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


# Match the gsplat 1.5.3 index pass separately from the Torch alpha arithmetic.
# The CUDA index pass uses fused multiply-adds and an approximate exponential.
@wp.func_native(
    """
    const float dx = mean_x - pixel_x;
    const float dy = mean_y - pixel_y;
    const float yy = (conic_z * dy) * dy;
    const float diagonal = __fmaf_rn(conic_x * dx, dx, yy);
    const float sigma = __fmaf_rn(conic_y * dx, dy, 0.5f * diagonal);
    return sigma < 0.0f ? 0.0f : fminf(0.999f, opacity * __expf(-sigma));
    """
)
def _index_alpha(
    mean_x: float,
    mean_y: float,
    pixel_x: float,
    pixel_y: float,
    conic_x: float,
    conic_y: float,
    conic_z: float,
    opacity: float,
) -> float: ...  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]


@wp.kernel
def _opacity_median(
    means: wp.array[wp.vec2],
    conics: wp.array[wp.vec3],
    opacities: wp.array[wp.float32],
    depths: wp.array[wp.float32],
    offsets: wp.array[wp.int32],
    flatten_ids: wp.array[wp.int32],
    final_alpha: wp.array[wp.float32],
    width: int,
    height: int,
    tile_width: int,
    tile_size: int,
    output: wp.array[wp.float32],
):
    tile, lane = wp.tid()
    x = (tile % tile_width) * tile_size + lane % tile_size
    y = (tile // tile_width) * tile_size + lane // tile_size
    if x >= width or y >= height:
        return

    pixel = y * width + x
    px = wp.float32(x) + 0.5
    py = wp.float32(y) + 0.5
    target = wp.float64(0.5) * wp.float64(final_alpha[pixel])
    cutoff = wp.float32(1.0 / 255.0)
    precise = wp.float64(1.0)
    best_depth = wp.float32(wp.inf)

    start = offsets[tile]
    stop = flatten_ids.shape[0]
    if tile + 1 < offsets.shape[0]:
        stop = offsets[tile + 1]
    batch_size = tile_size * tile_size
    for batch in range(start, stop, batch_size):
        index_trans = wp.float32(precise)
        end = wp.min(batch + batch_size, stop)
        for intersection in range(batch, end):
            gaussian = flatten_ids[intersection]
            mean = means[gaussian]
            conic = conics[gaussian]
            opacity = opacities[gaussian]
            index_alpha = _index_alpha(
                mean[0], mean[1], px, py, conic[0], conic[1], conic[2], opacity
            )
            if index_alpha < cutoff:
                continue
            index_trans = index_trans * (1.0 - index_alpha)
            if wp.float64(index_trans) <= wp.float64(0.0001):
                # gsplat excludes this contributor and restarts at the next batch.
                break

            dx = mean[0] - px
            dy = mean[1] - py
            sigma = 0.5 * (conic[0] * (dx * dx) + conic[2] * (dy * dy))
            sigma = sigma + (conic[1] * dx) * dy
            raw_alpha = opacity * wp.exp(-sigma)
            if sigma >= 0.0 and raw_alpha >= cutoff:
                alpha = wp.min(raw_alpha, wp.float32(0.999))
                # The reference accumulates the same product through log prefixes.
                precise = precise * (wp.float64(1.0) - wp.float64(alpha))
                if wp.float64(1.0) - precise >= target:
                    candidate = depths[gaussian]
                    if candidate < best_depth or wp.isnan(candidate):
                        best_depth = candidate

    if wp.isfinite(best_depth):
        output[pixel] = best_depth
    else:
        output[pixel] = 0.0


def render_opacity_median_warp(meta, final_alpha: torch.Tensor) -> torch.Tensor:
    """Launch on the current Torch stream while sharing its tensor storage."""
    wp.init()
    width, height = meta["width"], meta["height"]
    tile_size = meta["tile_size"]
    offsets = meta["isect_offsets"]
    output = torch.empty((height, width), dtype=torch.float32, device=final_alpha.device)
    inputs = [
        wp.from_torch(meta["means2d"], dtype=wp.vec2, requires_grad=False),
        wp.from_torch(meta["conics"], dtype=wp.vec3, requires_grad=False),
        wp.from_torch(meta["opacities"], requires_grad=False),
        wp.from_torch(meta["depths"], requires_grad=False),
        wp.from_torch(offsets.view(-1), requires_grad=False),
        wp.from_torch(meta["flatten_ids"], requires_grad=False),
        wp.from_torch(final_alpha.view(-1), requires_grad=False),
        width,
        height,
        offsets.shape[-1],
        tile_size,
    ]
    wp.launch(
        _opacity_median,
        dim=(offsets.numel(), tile_size * tile_size),
        inputs=inputs,
        outputs=[wp.from_torch(output.view(-1), requires_grad=False)],
        stream=wp.stream_from_torch(torch.cuda.current_stream(final_alpha.device)),
    )
    return output
