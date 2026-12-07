"""Photometric frame preprocessing (bilateral denoise, luminance CLAHE, unsharp mask).

Stages execute in fixed noise-safe order when enabled:
1. Edge-preserving bilateral filter on YCbCr luminance (suppresses JPEG/low-light noise).
2. Contrast Limited Adaptive Histogram Equalization (CLAHE) on luminance with bilinear
   inter-tile interpolation (expands local dynamic range without distorting chrominance).
3. Unsharp masking on the reconstructed RGB frame (accentuates fine edges).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from cctv.config.models import PreprocessingConfig

_BILATERAL_RADIUS = 2
_BILATERAL_SIGMA_SPATIAL = 2.0
_BILATERAL_SIGMA_RANGE = 18.0

_CLAHE_GRID = (8, 8)
_CLAHE_CLIP_LIMIT = 2.0

_UNSHARP_RADIUS = 1.2
_UNSHARP_PERCENT = 110
_UNSHARP_THRESHOLD = 3
_JPEG_QUALITY = 92


def bilateral_denoise_luminance(
    luminance: np.ndarray,
    *,
    radius: int = _BILATERAL_RADIUS,
    sigma_spatial: float = _BILATERAL_SIGMA_SPATIAL,
    sigma_range: float = _BILATERAL_SIGMA_RANGE,
) -> np.ndarray:
    """Apply a 2D edge-preserving bilateral filter to a 2D luminance array in [0, 255]."""
    center = luminance.astype(np.float32, copy=False)
    height, width = center.shape
    padded = np.pad(center, radius, mode="reflect")
    accum = np.zeros_like(center, dtype=np.float32)
    weight_sum = np.zeros_like(center, dtype=np.float32)
    spatial_denom = 2.0 * (sigma_spatial**2)
    range_denom = 2.0 * (sigma_range**2)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            neighbor = padded[radius + dy : radius + dy + height, radius + dx : radius + dx + width]
            w_spatial = float(np.exp(-(dx * dx + dy * dy) / spatial_denom))
            diff = neighbor - center
            w_range = np.exp(-(diff * diff) / range_denom)
            weight = w_spatial * w_range
            accum += weight * neighbor
            weight_sum += weight

    return np.clip(np.rint(accum / np.maximum(weight_sum, 1e-6)), 0.0, 255.0).astype(np.uint8)


def clahe_luminance(
    luminance: np.ndarray,
    *,
    clip_limit: float = _CLAHE_CLIP_LIMIT,
    tile_grid_size: tuple[int, int] = _CLAHE_GRID,
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization to an 8-bit 2D luminance array."""
    src = luminance.astype(np.uint8, copy=False)
    height, width = src.shape
    ny = max(1, min(tile_grid_size[0], height))
    nx = max(1, min(tile_grid_size[1], width))

    pad_h = (ny - height % ny) % ny
    pad_w = (nx - width % nx) % nx
    padded = np.pad(src, ((0, pad_h), (0, pad_w)), mode="reflect")
    hp, wp = padded.shape
    tile_h = hp // ny
    tile_w = wp // nx
    tile_pixels = tile_h * tile_w
    limit = max(1, int(clip_limit * tile_pixels / 256.0))

    luts = np.empty((ny, nx, 256), dtype=np.float32)
    for iy in range(ny):
        for ix in range(nx):
            tile = padded[iy * tile_h : (iy + 1) * tile_h, ix * tile_w : (ix + 1) * tile_w]
            hist = np.bincount(tile.ravel(), minlength=256)
            excess = int(np.maximum(hist - limit, 0).sum())
            hist = np.minimum(hist, limit)
            redist, rem = divmod(excess, 256)
            if redist:
                hist += redist
            if rem:
                step = max(1, 256 // rem)
                indices = np.arange(0, 256, step)[:rem]
                hist[indices] += 1
            cdf = np.cumsum(hist, dtype=np.float32)
            nonzero = cdf[cdf > 0]
            cdf_min = float(nonzero[0]) if nonzero.size else 0.0
            denom = max(float(tile_pixels - cdf_min), 1.0)
            luts[iy, ix] = np.clip((cdf - cdf_min) * (255.0 / denom), 0.0, 255.0)

    ys = (np.arange(hp, dtype=np.float32) + 0.5) / tile_h - 0.5
    xs = (np.arange(wp, dtype=np.float32) + 0.5) / tile_w - 0.5
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, ny - 1)
    y1 = np.clip(y0 + 1, 0, ny - 1)
    wy = np.clip(ys - y0, 0.0, 1.0)[:, None]
    x0 = np.clip(np.floor(xs).astype(np.int32), 0, nx - 1)
    x1 = np.clip(x0 + 1, 0, nx - 1)
    wx = np.clip(xs - x0, 0.0, 1.0)[None, :]

    v00 = luts[y0[:, None], x0[None, :], padded]
    v01 = luts[y0[:, None], x1[None, :], padded]
    v10 = luts[y1[:, None], x0[None, :], padded]
    v11 = luts[y1[:, None], x1[None, :], padded]
    top = v00 * (1.0 - wx) + v01 * wx
    bottom = v10 * (1.0 - wx) + v11 * wx
    interpolated = top * (1.0 - wy) + bottom * wy
    return np.clip(np.rint(interpolated), 0.0, 255.0).astype(np.uint8)[:height, :width]


def preprocess_pil_image(image: Image.Image, config: PreprocessingConfig) -> Image.Image:
    """Return a preprocessed RGB copy of ``image`` according to ``config``."""
    rgb = image.convert("RGB")
    if not config.any_enabled:
        return rgb

    if config.denoise or config.clahe:
        y_chan, cb_chan, cr_chan = rgb.convert("YCbCr").split()
        luminance = np.asarray(y_chan, dtype=np.uint8)
        if config.denoise:
            luminance = bilateral_denoise_luminance(luminance)
        if config.clahe:
            luminance = clahe_luminance(luminance)
        rgb = Image.merge(
            "YCbCr",
            (Image.fromarray(luminance, mode="L"), cb_chan, cr_chan),
        ).convert("RGB")

    if config.sharpen:
        rgb = rgb.filter(
            ImageFilter.UnsharpMask(
                radius=_UNSHARP_RADIUS,
                percent=_UNSHARP_PERCENT,
                threshold=_UNSHARP_THRESHOLD,
            )
        )
    return rgb


def preprocess_image_file(path: str | Path, config: PreprocessingConfig) -> Path:
    """Preprocess ``path`` when enabled and save a sibling JPEG; otherwise return ``path``."""
    source = Path(path)
    if not config.any_enabled:
        return source
    stages = "_".join(config.active_stages())
    target = source.with_name(f"{source.stem}_{stages}{source.suffix or '.jpg'}")
    with Image.open(source) as img:
        processed = preprocess_pil_image(img, config)
    processed.save(target, format="JPEG", quality=_JPEG_QUALITY)
    return target
