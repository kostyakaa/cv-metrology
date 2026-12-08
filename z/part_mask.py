"""Separate a raised part from its support using confirmed height samples."""

import numpy as np


FLOOR_REFERENCE = "уровень пола вне области детали"


def area_region(x, y, area):
    return (np.abs(x)[None, :] <= area[0] / 2) & (np.abs(y)[:, None] <= area[1] / 2)


def fit_floor_plane(height, confirmed, x, y, roi, pitch):
    """Fit Z = a*x + b*y + c in command XY, using measured cells outside the ROI."""
    yy, xx = np.nonzero(confirmed & np.isfinite(height) & ~roi)
    if len(xx) < 24:
        raise ValueError("Вне области детали нужно не менее 24 подтверждённых точек пола")
    xy = np.column_stack((x[xx], y[yy]))
    z = height[yy, xx]
    design = np.column_stack((xy, np.ones(len(z))))
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(z), min(len(z), 4096), replace=False)
    sample, values = design[sample_idx], z[sample_idx]
    tolerance = .35

    best = None
    best_score = (0, -np.inf)
    for _ in range(256):
        indices = rng.choice(len(sample), 3, replace=False)
        try:
            plane = np.linalg.solve(sample[indices], values[indices])
        except np.linalg.LinAlgError:
            continue
        residual = np.abs(sample @ plane - values)
        inliers = residual <= tolerance
        count = int(inliers.sum())
        if count >= best_score[0] and count:
            score = (count, -float(np.median(residual[inliers])))
            if score > best_score:
                best, best_score = plane, score
    if best is None:
        raise ValueError("Точки вне области детали не задают плоскость пола в двух направлениях")

    minimum = max(24, int(np.ceil(.45 * len(z))))
    for _ in range(3):
        inliers = np.abs(design @ best - z) <= tolerance
        if inliers.sum() < minimum:
            raise ValueError("Недостаточно согласованных измерений плоскости пола вне области детали")
        best, _, rank, _ = np.linalg.lstsq(design[inliers], z[inliers], rcond=None)
        if rank < 3:
            raise ValueError("Точки вне области детали не задают плоскость пола в двух направлениях")

    residual = z - design @ best
    inliers = np.abs(residual) <= tolerance
    if inliers.sum() < minimum:
        raise ValueError("Недостаточно согласованных измерений плоскости пола вне области детали")
    support = xy[inliers] - xy[inliers].mean(axis=0)
    _, axes = np.linalg.eigh(support.T @ support)
    transverse, length = np.ptp(support @ axes, axis=0)
    if length < 5 or transverse < 2 * pitch:
        raise ValueError("Измерения пола должны покрывать участок в двух направлениях")
    residual = residual[inliers]
    sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    return dict(floor_plane=best.tolist(), floor_sigma_mm=float(sigma),
                support_cells=int(inliers.sum()), candidate_cells=len(z))


def object_mask(height, confirmed, origin, pitch, meta, cutoff=None, saved_ambiguous=None):
    """Return a selection of measured cells. Heights stay in the original datum."""
    confirmed = confirmed & np.isfinite(height)
    if meta.get("part_only") or ("confirmed_in_part" in meta and "floor_cutoff_mm" in meta):
        if saved_ambiguous is not None and saved_ambiguous.shape != confirmed.shape:
            raise ValueError("Неверная сетка неоднозначной границы пола")
        ambiguous = np.zeros_like(confirmed) if saved_ambiguous is None else confirmed & saved_ambiguous
        return confirmed, ambiguous, {}
    area = np.asarray(meta.get("area_mm"), dtype=float)
    center = np.asarray(meta.get("ref_position"), dtype=float)
    if (area.shape != (2,) or center.shape != (2,)
            or not np.isfinite([area, center]).all() or (area <= 0).any()):
        raise ValueError("Для отделения пола нужна карта с размерами области и опорной позицией")

    rows, cols = height.shape
    x = origin[0] - center[0] + np.arange(cols) * pitch
    y = origin[1] - center[1] + np.arange(rows) * pitch
    roi = area_region(x, y, area)
    info = fit_floor_plane(height, confirmed, x, y, roi, pitch)
    a, b, floor = info["floor_plane"]
    relative = height - (a * x[None, :] + b * y[:, None] + floor)
    sigma = info["floor_sigma_mm"]
    floor_band = float(np.clip(2.5 * sigma, .05, .12))
    minimum = floor_band if cutoff is None else max(floor_band, cutoff)
    part = confirmed & roi & (relative > minimum)
    ambiguous = part & (relative <= 3 * sigma)
    info.update(floor_height_mm=floor, floor_band_mm=floor_band, floor_cutoff_mm=cutoff,
                ambiguous_floor_cells=int(ambiguous.sum()))
    return part, ambiguous, info
