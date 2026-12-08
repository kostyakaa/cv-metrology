"""Recover additional measured heights from the original views of one scan."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.height_replay.fuse_repeats import (
    floor_height, load, minimum_part_height, nearby_measurements, part_region,
)
from scripts.height_replay.joint_archive_pairs import (
    append_branches, map_pairs, remove_occluded_pairs, resolve, resolve_subcell,
)


ROOT = Path(__file__).resolve().parents[2]
SCAN_METADATA_SHA256 = "65242440fe522f5ce2c4692afbfd03fe8525173b4b1b59ab86d3a27c722c9cdb"
DETAIL_REGION = (0.5, 0.75, 10, 9)
SUBCELL_RADIUS_MM = 0.21


class InsufficientControls(ValueError):
    pass


def matches(scan):
    metadata = (scan / "scan.json").read_text(encoding="utf-8-sig")
    return sha256(metadata.encode("utf-8")).hexdigest() == SCAN_METADATA_SHA256


def recover_heights(base, meta, initial, part_meta, nearby, near_meta, observations, errors, offsets, pairs):
    """Use a measured ray from a unique group of disjoint stereo pairs."""
    tolerance = float(meta["agreement_mm"])
    region = part_region(base, meta)
    floor = floor_height(base, meta)
    floor_band = minimum_part_height(part_meta)
    near, near_confirmed, near_direct = nearby_measurements(base, meta, nearby, near_meta, floor_band)
    primary = base["layer_height_mm"]
    relative = observations - floor
    observations = np.where(region & (relative > floor_band), observations, np.nan)
    graph = [{i: tuple(sorted(pair)) for i, pair in enumerate(pairs)}]
    measured = initial["confirmed"].astype(bool)
    height = initial["height_mm"].copy()
    confirmed = measured.copy()
    source = np.full(height.shape, -1, np.int32)
    selected_pairs = np.zeros(observations.shape, bool)
    pair_count = np.zeros(height.shape, np.uint8)
    disputed = np.zeros(height.shape, bool)
    controls = []
    rows, cols = np.indices(height.shape)
    holdout = measured & ~initial["ambiguous_floor"] & ((rows + 3 * cols) % 7 == 0)
    available = np.isfinite(observations).sum(axis=0) >= 3

    for row, col in zip(*np.nonzero(region & available & (~measured | holdout))):
        z = observations[:, row, col]
        error = errors[:, row, col]
        chosen, count = resolve(z, error, graph, tolerance, minimum=4, minimum_archives=1)
        if chosen is None and count >= 4:
            chosen, _ = resolve_subcell(z, error, offsets[:, row, col], graph, SUBCELL_RADIUS_MM,
                                        tolerance, minimum=4, minimum_archives=1)
        if chosen is None and near_confirmed[row, col] and near_direct[row, col]:
            near_height = near[row, col]
            wide = primary[:, row, col]
            if not (np.isfinite(wide) & (np.abs(wide - near_height) > tolerance)).any():
                candidate, _ = resolve(z, error, graph, tolerance, minimum=3, minimum_archives=1)
                if candidate is not None and np.max(np.abs(z[candidate[1]] - near_height)) <= tolerance:
                    chosen = candidate
        if holdout[row, col]:
            if chosen is not None:
                controls.append(abs(z[chosen[0]] - height[row, col]))
            continue
        if chosen is None:
            disputed[row, col] = count >= 3 and np.ptp(z[np.isfinite(z)]) > tolerance
            continue
        index, support, _ = chosen
        height[row, col] = z[index]
        confirmed[row, col] = True
        source[row, col] = index
        selected_pairs[support, row, col] = True
        pair_count[row, col] = len(support)

    errors_mm = np.asarray(controls)
    if errors_mm.size < 30:
        raise InsufficientControls(f"Недостаточно контрольных ячеек для восстановления высот: {errors_mm.size}")
    median = float(np.median(errors_mm))
    within = float(np.mean(errors_mm <= tolerance))
    if median > tolerance / 2 or within < 0.70:
        raise InsufficientControls(f"Восстановление не прошло контроль высот: медиана {median:.3f} мм, в допуске {within:.1%}")

    added = confirmed & ~measured
    ambiguous = initial["ambiguous_floor"] | (added & (height - floor <= 3 * part_meta["floor_sigma_mm"]))
    votes = np.where(region, np.maximum(base["votes"], nearby["votes"]), 0)
    votes[disputed] = np.maximum(2, votes[disputed])
    conflict = region & ~confirmed & ((votes >= 2) | disputed)
    arrays = dict(initial, height_mm=height, confirmed=confirmed, confirmed_height_mm=height.copy(),
                  ambiguous_floor=ambiguous, votes=votes, conflict=conflict,
                  spread_mm=np.where(region, np.fmax(base["spread_mm"], nearby["spread_mm"]), np.nan),
                  recovery_added=added, recovery_pair_count=pair_count, recovery_pair_support=selected_pairs,
                  recovery_source=source, recovery_pair_heights_mm=observations,
                  recovery_ray_offset_mm=offsets, recovery_view_pairs=np.asarray(pairs))
    report = dict(added=int(added.sum()), with_three_pairs=int((pair_count == 3).sum()),
                  with_four_or_more_pairs=int((pair_count >= 4).sum()), control_cells=int(errors_mm.size),
                  control_median_mm=median, control_within_tolerance=within, subcell_radius_mm=SUBCELL_RADIUS_MM)
    return arrays, report


def reconstruct(scan, output, baseline_part, run, thresholds, supplemental, *, sweep):
    cv_dirs = output / "recovery"
    cv_dirs.mkdir()
    meta = json.loads((output / "base" / "area.json").read_text(encoding="utf-8"))
    datum = output / "base-datum.json"
    geometry = ("--area-mm", *meta["area_mm"], "--area-margin", meta["area_margin"],
                "--cell-mm", meta["cell_mm"])
    native = (scan, "--datum-from", datum, *geometry, "--below", sweep["below_mm"], "--above", sweep["max_height_mm"])
    nearby = cv_dirs / "nearby"
    network = cv_dirs / "network"
    distributed = cv_dirs / "distributed"
    focused = cv_dirs / "focused"
    highpass = cv_dirs / "highpass"
    matching = [arg for key, value in thresholds.items() for arg in ("--" + key.replace("_", "-"), value)]
    references = ("--references", sweep["references"]) if "references" in sweep else ()
    passes = (
        ("area_height.py", scan, "--datum-from", datum, "--fusion", "robust", *geometry,
         "--below", sweep["below_mm"], "--max-height", sweep["max_height_mm"],
         "--match-metric", sweep["match_metric"], "--min-map-views", sweep["min_map_views"],
         "--supplemental-references", supplemental, *references, "--view-selection", "nearest", "--map-views", 8,
         *matching, "--out", nearby),
        ("network_height.py", *native, "--multiscale", "--extended", "--textured-ray", "--out", network),
        ("dense_archive_height.py", *native, "--direction", 0, "--window", 7,
         "--rays-per-cell", 7, "--save-branches", "--out", distributed),
        ("dense_archive_height.py", *native, "--direction", 1, "--scale", .75, "--window", 7, "--gamma", .8,
         "--focus-mm", 24, 16, "--rays-per-cell", 9, "--save-branches", "--out", focused),
        ("dense_archive_height.py", *native, "--direction", 1, "--scale", .75, "--window", 9,
         "--highpass-px", 2.5, "--rays-per-cell", 7, "--save-branches", "--out", highpass),
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(run, ROOT / "z" / script, *args) for script, *args in passes]
        for job in jobs:
            job.result()

    pool = cv_dirs / "pooled"
    run(ROOT / "z" / "pool_archive_pairs.py", scan, "--datum-from", datum, *geometry,
        "--maps", network, distributed, highpass, "--out", pool)
    return assemble(scan, output, baseline_part)


def assemble(scan, output, baseline_part):
    """Finish reconstruction from the verified pair passes in this run's output."""
    cv_dirs = output / "recovery"
    base, meta = load(output / "base")
    initial, part_meta = load(baseline_part)
    pool, nearby = cv_dirs / "pooled", cv_dirs / "nearby"
    pooled, pooled_meta = load(pool)
    remove_occluded_pairs(pool, pooled)
    frame_hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(scan.glob("frame_*.png"))}
    for alternative in ("distributed", "focused", "highpass"):
        append_branches(pooled, pooled_meta, cv_dirs / alternative, frame_hashes)
    raw, errors, offsets = map_pairs(pooled, pooled_meta, base, floor_height(base, meta), None, None, 0.)
    near, near_meta = load(nearby)
    arrays, stats = recover_heights(base, meta, initial, part_meta, near, near_meta,
                                   raw, errors, offsets, pooled["view_pairs"])

    part = output / "part-only"
    part.mkdir()
    np.savez_compressed(part / "area.npz", **arrays)
    report = dict(part_meta, confirmed_in_part=int(arrays["confirmed"].sum()), confirmed=int(arrays["confirmed"].sum()),
                  conflicting=int(arrays["conflict"].sum()), ambiguous_floor_cells=int(arrays["ambiguous_floor"].sum()),
                  source=str(scan), source_sha256={"scan.json": sha256((scan / "scan.json").read_bytes()).hexdigest(),
                                                   **frame_hashes},
                  recovery=dict(stats, mode="single-archive", base_part=str(baseline_part),
                                nearby=str(nearby), pair_evidence=str(pool)))
    (part / "area.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Single-archive recovery: {stats['added']} additional measured cells", flush=True)
    return part
