"""Combine complementary stereo with an explicitly selected repeat capture of the same stationary part."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from z.part_mask import area_region


def load(folder):
    with np.load(folder / "area.npz", allow_pickle=False) as arrays:
        grid = dict(arrays)
    return grid, json.loads((folder / "area.json").read_text(encoding="utf-8-sig"))


def grid_xy(grid):
    rows, cols = grid["height_mm"].shape
    pitch = float(grid["cell_mm"])
    return grid["xy_origin"][0] + np.arange(cols) * pitch, grid["xy_origin"][1] + np.arange(rows) * pitch


def floor_height(grid, meta):
    x, y = grid_xy(grid)
    cx, cy = meta["ref_position"]
    a, b, c = meta["floor_zero"]["floor_plane"]
    return a * (x[None, :] - cx) + b * (y[:, None] - cy) + c


def minimum_part_height(part_meta):
    return max(float(part_meta["floor_band_mm"]), float(part_meta.get("floor_cutoff_mm") or 0))


def part_region(grid, meta):
    x, y = grid_xy(grid)
    cx, cy = meta["ref_position"]
    return area_region(x - cx, y - cy, meta["area_mm"])


def same_grid(first, second):
    return (first["height_mm"].shape == second["height_mm"].shape
            and np.isclose(first["cell_mm"], second["cell_mm"])
            and np.allclose(first["xy_origin"], second["xy_origin"], rtol=0, atol=1e-6))


def map_repeat(target, source, source_floor, target_floor):
    """Move measured repeat cells to the nearest target cell in command XY, without interpolation."""
    pitch = float(target["cell_mm"])
    if not np.isclose(source["cell_mm"], pitch, rtol=0, atol=1e-6):
        raise ValueError("Шаг сетки повторного скана отличается")
    reliable = source["confirmed"] & np.isfinite(source["height_mm"])
    if "ambiguous_floor" in source:
        reliable &= ~source["ambiguous_floor"]
    sr, sc = np.nonzero(reliable)
    delta = (np.asarray(source["xy_origin"]) - np.asarray(target["xy_origin"])) / pitch
    row, col = sr + int(np.rint(delta[1])), sc + int(np.rint(delta[0]))
    h, w = target["height_mm"].shape
    inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    row, col, sr, sc = row[inside], col[inside], sr[inside], sc[inside]
    mapped = np.full((h, w), np.nan, np.float32)
    mapped[row, col] = source["height_mm"][sr, sc] - source_floor[sr, sc] + target_floor[row, col]
    return mapped, float(np.linalg.norm((delta - np.rint(delta)) * pitch))


def nearby_measurements(base, meta, nearby, near_meta, floor_band):
    if not same_grid(base, nearby):
        raise ValueError("Несовместимые сетки основного и ближнего проходов")
    for variable in ("normal", "distance", "ref_position"):
        if not np.allclose(meta[variable], near_meta[variable], rtol=0, atol=1e-6):
            raise ValueError("Основной проход и проход по ближним ракурсам должны иметь общий отсчёт")
    height = nearby["height_mm"]
    confirmed = nearby["confirmed"] & (height - floor_height(base, meta) > floor_band)
    direct = (nearby["agreeing_views"] >= 3) & np.isin(nearby["confirmation_method"], (1, 2, 4))
    return height, confirmed, direct


def extend_repeat(base, meta, part, part_meta, nearby, near_meta):
    """Prepare repeat measurements independently of the target scan."""
    heights, confirmed, direct = nearby_measurements(base, meta, nearby, near_meta, minimum_part_height(part_meta))
    layers = base["layer_height_mm"]
    observed = np.isfinite(layers)
    compatible = np.abs(layers - heights) <= float(meta["agreement_mm"])
    clean = ~(observed & ~compatible).any(axis=0)
    extra = part_region(base, meta) & ~part["confirmed"] & confirmed & clean & (direct | compatible.any(axis=0))
    result = dict(part, confirmed=part["confirmed"] | extra, height_mm=np.where(extra, heights, part["height_mm"]))
    return result, extra


def fuse(part, layers, nearby, nearby_confirmed, nearby_direct, repeat, region, tolerance, repeat_can_veto=True):
    """Keep the original measurements and promote only supported proposals in the part ROI."""
    base = np.where(part["confirmed"], part["height_mm"], np.nan)
    near = np.where(nearby_confirmed & region, nearby, np.nan)
    repeat = np.where(region, repeat, np.nan)
    near_present, repeat_present = np.isfinite(near), np.isfinite(repeat)
    compatible = near_present & repeat_present & (np.abs(near - repeat) <= tolerance)
    near_agrees = np.abs(layers - near) <= tolerance
    repeat_agrees = np.abs(layers - repeat) <= tolerance
    observed = np.isfinite(layers)
    has_wide = observed.any(axis=0)
    near_clean = ~(observed & ~near_agrees).any(axis=0)
    repeat_clean = ~(observed & ~repeat_agrees).any(axis=0)
    open_cell = region & ~np.isfinite(base)
    pair = open_cell & compatible & (~has_wide | (near_agrees & repeat_agrees).any(axis=0))
    near_ok = (open_cell & ~pair & near_present & ~repeat_present & near_clean
               & (nearby_direct | near_agrees.any(axis=0)))
    repeat_ok = open_cell & ~pair & repeat_present & ~near_present & repeat_clean

    confirmed_height = base.copy()
    confirmed_height[pair | near_ok] = near[pair | near_ok]
    confirmed_height[repeat_ok] = repeat[repeat_ok]
    provenance = np.zeros(base.shape, np.uint8)
    provenance[np.isfinite(base)] = 1
    provenance[near_ok] = 2
    provenance[pair] = 3
    provenance[repeat_ok & has_wide] = 4
    provenance[repeat_ok & ~has_wide] = 5
    review_required = (np.isfinite(base) & compatible & nearby_direct & repeat_can_veto
                       & (np.abs(base - near) > tolerance) & (np.abs(base - repeat) > tolerance))
    provenance[review_required] = 0
    confirmed_height[review_required] = np.nan

    disagreement = region & (
        (near_present & repeat_present & ~compatible)
        | (np.isfinite(base) & near_present & (np.abs(base - near) > tolerance))
        | (np.isfinite(base) & repeat_present & (np.abs(base - repeat) > tolerance))
        | (open_cell & ~pair & ((near_present & ~near_clean) | (repeat_present & ~repeat_clean))))
    return confirmed_height, provenance, disagreement, review_required


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("base", "part", "nearby", "repeat-base", "repeat-part", "out"):
        parser.add_argument("--" + argument, required=True, type=Path)
    parser.add_argument("--repeat-nearby", type=Path, help="Дополнительная карта ближних ракурсов повторного скана")
    args = parser.parse_args(argv)
    base, meta = load(args.base)
    part, part_meta = load(args.part)
    nearby, near_meta = load(args.nearby)
    repeat_base, repeat_meta = load(args.repeat_base)
    repeat_part, repeat_part_meta = load(args.repeat_part)
    if not (same_grid(base, part) and same_grid(repeat_base, repeat_part)):
        parser.error("Несовместимые сетки")
    try:
        near_height, near_part, nearby_direct = nearby_measurements(
            base, meta, nearby, near_meta, minimum_part_height(part_meta))
        if args.repeat_nearby is not None:
            repeat_near, repeat_near_meta = load(args.repeat_nearby)
            expanded, extra = extend_repeat(repeat_base, repeat_meta, repeat_part, repeat_part_meta,
                                            repeat_near, repeat_near_meta)
        else:
            expanded, extra = repeat_part, np.zeros_like(repeat_part["confirmed"])
    except ValueError as error:
        parser.error(str(error))
    region = part_region(base, meta)
    floor = floor_height(base, meta)
    source_floor = floor_height(repeat_base, repeat_meta)
    repeat, shift = map_repeat(base, repeat_part, source_floor, floor)
    tolerance = float(meta["agreement_mm"])
    common = part["confirmed"] & np.isfinite(repeat)
    diff = np.abs(part["height_mm"][common] - repeat[common])
    overlap = diff.size / max(1, min(int(part["confirmed"].sum()), int(repeat_part["confirmed"].sum())))
    if diff.size < 100 or overlap < .5 or np.median(diff) > tolerance / 2:
        parser.error("По общим измерениям повторный скан не совпадает с основным. Проверьте положение детали")
    repeat_from_nearby = np.zeros_like(region)
    if extra.any():
        extra_grid = dict(expanded, confirmed=extra)
        extra_height, _ = map_repeat(base, extra_grid, source_floor, floor)
        repeat_from_nearby = np.isfinite(extra_height) & ~np.isfinite(repeat)
        repeat[repeat_from_nearby] = extra_height[repeat_from_nearby]
    repeat[repeat - floor <= minimum_part_height(part_meta)] = np.nan
    repeat_from_nearby &= np.isfinite(repeat)
    confirmed_height, provenance, disagreement, review_required = fuse(
        part, base["layer_height_mm"], near_height, near_part, nearby_direct, repeat, region, tolerance,
        repeat_can_veto=~repeat_from_nearby)
    confirmed = provenance > 0
    near_proposal = np.where(nearby["votes"] > 0, nearby["height_mm"], np.nan)
    available = np.where(base["votes"] > 0, base["height_mm"], near_proposal)
    available = np.where(np.isfinite(available), available, repeat)
    height = np.where(confirmed, confirmed_height, np.where(region, available, np.nan))
    votes = np.maximum(base["votes"], nearby["votes"])
    votes = np.where(region, np.maximum(votes, np.isfinite(repeat)), 0)
    conflict = region & ~confirmed & ((votes >= 2) | disagreement | base["conflict"]
                                     | nearby["conflict"] | review_required)
    votes[conflict] = np.maximum(votes[conflict], 2)
    span = np.fmax(base["spread_mm"], nearby["spread_mm"])
    span = np.fmax(span, np.abs(np.where(near_part, near_height, np.nan) - repeat))
    ambiguous_floor = part.get("ambiguous_floor", np.zeros_like(confirmed)) & confirmed
    ambiguous_floor |= ((provenance > 1)
                        & (confirmed_height - floor <= 3 * part_meta["floor_sigma_mm"]))

    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.out / "area.npz", height_mm=height, confirmed=confirmed, confirmed_height_mm=confirmed_height,
        votes=votes, spread_mm=np.where(region, span, np.nan), ambiguous_floor=ambiguous_floor,
        xy_origin=base["xy_origin"], cell_mm=base["cell_mm"], conflict=conflict,
        disagreement=disagreement, review_required=review_required, confirmation_source=provenance,
        repeat_from_nearby=repeat_from_nearby & region,
        base_candidate_mm=np.where(region, base["height_mm"], np.nan),
        nearby_candidate_mm=np.where(region, near_proposal, np.nan), repeat_height_mm=np.where(region, repeat, np.nan))
    report = {
        **{k: meta[k] for k in ("normal", "distance", "ref_position", "area_mm", "area_margin", "table_reference",
                                 "cell_mm", "floor_zero", "agreement_mm")},
        "part_only": True, "confirmed": int(confirmed.sum()), "confirmed_in_part": int(confirmed.sum()),
        "conflicting": int(conflict.sum()), "explicit_unresolved_disagreements": int((conflict & disagreement).sum()),
        "confirmed_disagreements": int((confirmed & disagreement).sum()),
        "removed_from_confirmed_for_review": int(review_required.sum()),
        "ambiguous_floor_cells": int(ambiguous_floor.sum()),
        "sources": {name: str(getattr(args, name)) for name in ("base", "part", "nearby", "repeat_base", "repeat_part")},
        "confirmation_source": {
            "base": int((provenance == 1).sum()), "nearby": int((provenance == 2).sum()),
            "nearby_and_repeat": int((provenance == 3).sum()), "repeat_with_wide_match": int((provenance == 4).sum()),
            "repeat_only": int((provenance == 5).sum()),
        },
        "repeat_check": {"common": int(diff.size), "overlap_fraction": overlap,
                         "median_abs_delta_mm": float(np.median(diff)), "p95_abs_delta_mm": float(np.percentile(diff, 95)),
                         "grid_snap_mm": shift, "additional_native_cells": int(extra.sum())},
    }
    if args.repeat_nearby is not None:
        report["sources"]["repeat_nearby"] = str(args.repeat_nearby)
    (args.out / "area.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    x, y = grid_xy(base)
    with (args.out / "disputed.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x_command_mm", "y_command_mm", "confirmed_height_mm", "wide_candidate_mm",
                         "nearby_candidate_mm", "repeat_height_mm", "wide_votes", "nearby_votes",
                         "confirmation_source", "review_required", "wide_reference_heights_mm"))
        for row, col in zip(*np.nonzero(conflict | disagreement)):
            wide = base["layer_height_mm"][:, row, col]
            writer.writerow((x[col], y[row], confirmed_height[row, col], base["height_mm"][row, col],
                             near_proposal[row, col], repeat[row, col], base["votes"][row, col],
                             nearby["votes"][row, col], provenance[row, col], review_required[row, col],
                             "|".join(f"{z:.4f}" for z in wide[np.isfinite(wide)])))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
