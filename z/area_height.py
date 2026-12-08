"""Multi-reference signed height map in home-session command XY. Works offline and after b."""
import argparse
import copy
import json
import tempfile
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import binned_statistic

from area_consensus import add_detail_consensus, add_supplemental_consensus, robust_consensus
from measure_height import ScanResult, add_height_args, load_scan, replay_args
from part_mask import FLOOR_REFERENCE, area_region, fit_floor_plane
from pose_refinement import stereo_positions


def reference_indices(positions, first, count):
    selected = [first]
    while len(selected) < min(count, len(positions)):
        distances = np.linalg.norm(positions[:, None] - positions[selected], axis=2).min(axis=1)
        distances[selected] = -1
        selected.append(int(np.argmax(distances)))
    return selected


def supplemental_reference_indices(positions, primary, count):
    """Choose nearby positions to complement the broadly spaced primary references."""
    if not count:
        return []
    occupied = {tuple(positions[ref]) for ref in primary}
    distance = np.linalg.norm(positions - positions[primary[0]], axis=1)
    selected = []
    for ref in np.argsort(distance, kind="stable"):
        position = tuple(positions[ref])
        if position not in occupied:
            selected.append(int(ref))
            occupied.add(position)
            if len(selected) == count:
                break
    return selected


def summarize_layers(layers):
    votes = np.isfinite(layers).sum(axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered')
        spread = np.nanmax(layers, axis=0) - np.nanmin(layers, axis=0)
        height = np.nanmedian(layers, axis=0)
    return votes, spread, height


def bin_heights(layer, xy, z, pitch, lo):
    x, y = (np.rint(xy / pitch).astype(int) - lo).T
    h, w = layer.shape
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    cell, index = np.unique(y[valid] * w + x[valid], return_inverse=True)
    if cell.size:
        layer.flat[cell] = binned_statistic(index, z[valid], 'median', bins=np.arange(len(cell)+1)-.5).statistic
    return cell, index, valid


def floor_offset(height, confirmed, lo, pitch, roi):
    """Estimate the substrate plane in the original height datum."""
    if roi is None:
        raise ValueError("--floor-zero требует известной области детали и свободного поля вокруг неё")
    rows, cols = height.shape
    x = (lo[0] + np.arange(cols)) * pitch
    y = (lo[1] + np.arange(rows)) * pitch
    return fit_floor_plane(height, confirmed, x, y, area_region(x, y, roi), pitch)


def validate_datum(datum, ref_position):
    try:
        normal = np.asarray(datum["normal"], dtype=float)
        distance = float(datum["distance"])
        position = np.asarray(datum["ref_position"], dtype=float)
        reference = datum["table_reference"]
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("--datum-from: ожидаются normal, distance, ref_position и table_reference") from error
    if position.shape != (2,) or not np.allclose(position, ref_position, rtol=0, atol=1e-6):
        raise ValueError("--datum-from: ref_position не совпадает с позицией опорного кадра")
    if (normal.shape != (3,) or not np.isfinite(normal).all()
            or normal[2] <= 0 or not np.isclose(np.linalg.norm(normal), 1)):
        raise ValueError("--datum-from: normal должна быть единичной и направленной в сторону сцены (Z > 0)")
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("--datum-from: distance должно быть конечным и положительным")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("--datum-from: table_reference должно содержать описание опоры")
    return normal, distance, reference


def reconstruct(frames, meta, args, out, first_scan=None, tick=None, datum_from=None):
    pos = stereo_positions(frames, meta, args)
    first = meta["ref_index"]
    if datum_from is not None:
        normal, distance, datum = validate_datum(datum_from, pos[first])
    V = np.asarray(meta["V_cam"])
    to_xy = np.linalg.inv(np.column_stack([V, [0, 0, 1]]))[:2]
    guess = meta["guess"]
    n = np.asarray(guess["n"])
    plane = meta.get("global_plane")
    started = time.monotonic()
    pitch = args.cell_mm
    if not np.isfinite(pitch) or pitch <= 0 or not 2 <= args.references <= len(pos):
        raise ValueError("Проверьте --cell-mm и --references")
    if not np.isfinite(args.agree_mm) or args.agree_mm <= 0:
        raise ValueError("Порог согласия должен быть положительным")
    robust = getattr(args, "fusion", "range") == "robust"
    requested_supplemental = getattr(args, "supplemental_references", 0)
    if requested_supplemental < 0 or (requested_supplemental and not robust):
        raise ValueError("--supplemental-references требует неотрицательного числа и --fusion robust")
    primary = reference_indices(pos, first, args.references)
    count = len(primary)
    supplemental = supplemental_reference_indices(pos, primary, requested_supplemental)
    refs = primary + supplemental
    roi = args.area_mm or meta.get("scan_plan", {}).get("area_mm")
    margin = args.area_margin if args.area_mm else meta.get("scan_plan", {}).get("area_margin", 0.)
    if roi and (not np.isfinite([*roi, margin]).all() or min(roi) <= 0 or margin < 0):
        raise ValueError("Неверная область измерения")
    detail_region = getattr(args, "detail_region", None)
    if detail_region is not None:
        dx, dy, width, length = detail_region
        if not np.isfinite(detail_region).all() or min(width, length) <= 0:
            raise ValueError("--detail-region: нужны конечные координаты и положительные размеры")
        if not robust or not roi or first_scan is not None or args.win <= 7 or args.peak_margin <= 0:
            raise ValueError("--detail-region: нужен архив с областью детали, robust, окно больше 7 и проверка второго пика")
        low_detail = np.maximum([dx - width / 2, dy - length / 2], -np.asarray(roi) / 2)
        high_detail = np.minimum([dx + width / 2, dy + length / 2], np.asarray(roi) / 2)
        if np.any(low_detail >= high_detail):
            raise ValueError("--detail-region не пересекается с областью детали")
    detail_tiles = []
    tiles, cameras, offsets = [], [], []
    for i, ref in enumerate(refs):
        offset = V @ (pos[ref] - pos[first])
        if ref == first and first_scan is not None:
            scan = first_scan
        else:
            if ref == first:
                # Match ScanResult in the live path, including the order of its views.
                keep = np.arange(len(pos))
            else:
                keep = np.argsort(np.linalg.norm(pos-pos[ref], axis=1), kind='stable')[:25]
            local_ref = int(np.flatnonzero(keep == ref)[0])
            local_guess = (n, guess["d"] - n @ offset, guess["kind"])
            global_plane = None
            if plane:
                gn = np.asarray(plane["n"])
                global_plane = gn, plane["d"] - gn @ offset
            settings = copy.copy(args)
            settings.fill_planes = False
            if ref != first:
                settings.table_roi = None
            extra = {}
            if detail_region is not None:
                # Include complete bins at the edge of the requested region.
                shift = pos[ref] - pos[first]
                bounds = np.r_[low_detail - pitch / 2 - shift, high_detail + pitch / 2 - shift]
                extra["detail"] = (7, bounds)
            scan = ScanResult([frames[i] for i in keep], pos[keep], local_ref, meta["camera_matrix"],
                              np.array(meta["dist_coeffs"]), meta["model"], V, local_guess,
                              global_plane, settings, tick=tick, **extra)
        if ref == first and datum_from is None:
            normal, distance, datum = scan.n_t.copy(), scan.d_t, scan.ref_kind
        # Express all views in the main reference before applying its datum.
        world = scan.X[scan.valid] + offset
        xy = world @ to_xy.T
        z = distance - world @ normal
        if detail_region is not None:
            detail_world = scan.detail_points + offset
            detail_tiles.append((detail_world @ to_xy.T, distance - detail_world @ normal))
        if robust:
            if i < count:
                depth = np.full(scan.valid.shape, np.nan, np.float32)
                depth[scan.valid] = z
                cameras.append((scan.Ks, depth))
                offsets.append(offset)
            tiles.append((xy, z, scan.score[scan.valid], world if i < count else None))
        else:
            tiles.append((xy, z))
        del scan
    if roi:
        extent = np.asarray(roi) / 2 + margin
        low, high = -extent, extent
    else:
        observed = [tile[0] for tile in tiles if tile[0].size]
        if not observed:
            if not getattr(args, 'allow_floor_fallback', False):
                raise ValueError("Нет измеренных ячеек. Укажите область для отчёта о пустом скане")
            low = high = np.zeros(2)
        else:
            low = np.min([p.min(axis=0) for p in observed], axis=0)
            high = np.max([p.max(axis=0) for p in observed], axis=0)
    lo = np.floor(low / pitch).astype(int)
    w, h = np.ceil(high / pitch).astype(int) - lo + 1
    if int(w)*int(h)*len(refs) > 40_000_000:
        raise ValueError("Слишком мелкая сетка для области")
    layers = np.full((len(refs), h, w), np.nan, np.float32)
    if robust:
        scores = np.full_like(layers,np.nan)
        points = np.full((count, h, w, 3), np.nan, np.float32)
    for i, (layer, tile) in enumerate(zip(layers,tiles)):
        xy, z = tile[:2]
        cell, index, valid = bin_heights(layer, xy, z, pitch, lo)
        if cell.size and robust:
            # Keep a real 3D sample nearest the median for reprojection.
            residual = np.abs(z[valid] - layer.flat[cell[index]])
            order = np.lexsort((-tile[2][valid], residual, index))
            first_sample = np.r_[True, np.diff(index[order]) != 0]
            representative = order[first_sample]
            scores[i].flat[cell] = tile[2][valid][representative]
            if i < count:
                points[i].reshape(-1, 3)[cell] = tile[3][valid][representative]
    votes, spread, height = summarize_layers(layers[:count])
    confirmed = (votes >= 2) & (spread <= args.agree_mm)
    extras = {}
    if robust:
        baseline, old_confirmed = height, confirmed
        height, method, support, rejected = robust_consensus(
            layers[:count], points, cameras, np.asarray(offsets),
            normal, distance, args.agree_mm, height, confirmed)
        confirmed = method > 0
    floor = floor_error = None
    if datum_from is None and getattr(args, "floor_zero", False):
        # Keep the datum anchored to the primary reconstruction.
        try:
            floor = floor_offset(height, confirmed, lo, pitch, roi)
        except ValueError as error:
            if not getattr(args, 'allow_floor_fallback', False):
                raise ValueError(f"Не удалось оценить уровень пола: {error}. Укажите опору через --datum-from.") from error
            floor_error = str(error)
        else:
            a, b, offset = floor["floor_plane"]
            floor.update(previous_height_mm=offset, floor_plane=[a, b, 0.])
            datum = FLOOR_REFERENCE
    if supplemental:
        add_supplemental_consensus(layers, count, args.agree_mm, height, method, support, rejected)
        confirmed = method > 0
        votes, spread, _ = summarize_layers(layers)
    if detail_region is not None:
        narrow = np.full_like(layers, np.nan)
        for layer, (xy, z) in zip(narrow, detail_tiles):
            bin_heights(layer, xy, z, pitch, lo)
        xs, ys = (lo[0] + np.arange(w)) * pitch, (lo[1] + np.arange(h)) * pitch
        columns = (xs >= low_detail[0]) & (xs < high_detail[0])
        rows = (ys >= low_detail[1]) & (ys < high_detail[1])
        region = rows[:, None] & columns[None, :]
        add_detail_consensus(layers, narrow, region, args.agree_mm, height, method, support, rejected)
        confirmed = method > 0
    if robust:
        extras = dict(layer_height_mm=layers, layer_score=scores, reference_indices=refs,
                      baseline_height_mm=baseline, baseline_confirmed=old_confirmed,
                      confirmed_height_mm=np.where(confirmed, height, np.nan),
                      single=(votes == 1) & ~confirmed, conflict=(votes >= 2) & ~confirmed,
                      confirmation_method=method, agreeing_views=support, rejected_observations=rejected)
    if detail_region is not None:
        extras["detail_layer_height_mm"] = narrow
    if floor is not None:
        height = height - offset
        distance -= offset
        for field in ("layer_height_mm", "detail_layer_height_mm", "baseline_height_mm", "confirmed_height_mm"):
            if field in extras:
                extras[field] = extras[field] - offset
    start = pos[first] + lo * pitch
    result = dict(seconds=time.monotonic()-started, references=refs, cell_mm=pitch, xy_origin_command_mm=start.tolist(),
                  ref_position=pos[first].tolist(), area_mm=roi, area_margin=margin,
                  table_reference=datum, normal=normal.tolist(), distance=float(distance),
                  view_selection=getattr(args,"view_selection","diverse"), map_views=args.map_views,
                  agreement_mm=args.agree_mm, cells=int(votes.size),
                  match_metric=getattr(args, "match_metric", "zncc-census"),
                  observed=int((votes > 0).sum()), confirmed=int(confirmed.sum()),
                  conflicting=int(((votes >= 2) & ~confirmed).sum()))
    if floor is not None:
        result["floor_zero"] = floor
    if floor_error is not None:
        result['floor_zero_error'] = floor_error
    if robust:
        result.update(fusion="robust", baseline_confirmed=int(old_confirmed.sum()),
                      majority_confirmed=int((method == 2).sum()), reprojection_confirmed=int((method == 3).sum()),
                      single=int(extras["single"].sum()), rejected_observations=int(rejected.sum()))
    if requested_supplemental:
        result.update(supplemental_references=supplemental, supplemental_confirmed=int((method == 4).sum()))
    if detail_region is not None:
        result["detail"] = dict(window=7, bounds_command_offset_mm=[*low_detail, *high_detail],
                                confirmed=int((method == 5).sum()))
    if args.pose_tag_height is not None and "pose_fit" in meta:
        result["pose_fit"] = meta["pose_fit"]
    if roi:
        xx, yy = np.meshgrid((lo[0]+np.arange(w))*pitch, (lo[1]+np.arange(h))*pitch)
        edge = np.maximum(abs(xx)-roi[0]/2, abs(yy)-roi[1]/2)
        ring = abs(edge) <= pitch*.75
        result["requested_perimeter_band_coverage"] = float(confirmed[ring].mean()) if ring.any() else None
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "area"
        stage.mkdir()
        np.savez_compressed(stage/"area.npz", height_mm=height, votes=votes.astype(np.uint16), spread_mm=spread,
                            confirmed=confirmed, xy_origin=start, cell_mm=pitch, **extras)
        image = np.full((*height.shape, 3), 38, np.uint8)
        image[votes == 1] = [150, 150, 150]
        image[(votes >= 2) & ~confirmed] = [35, 100, 220]
        image[confirmed] = [100, 180, 40]
        if not cv2.imwrite(str(stage/"coverage.png"), image):
            raise OSError("Не удалось сохранить coverage.png")
        (stage/"area.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        stage.rename(out)
    print(out, result)
    return result


def main():
    parser = add_height_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument('folder', type=Path)
    parser.add_argument('--fusion', choices=('range','robust'), default='range',
                        help='Робастное объединение и геометрическая проверка в архивном режиме')
    parser.add_argument('--supplemental-references', type=int, default=0,
                        help='Дополнительные опорные кадры для подтверждения пропущенных ячеек')
    parser.add_argument('--detail-region', type=float, nargs=4, metavar=('DX', 'DY', 'WIDTH', 'HEIGHT'),
                        help='Область повторного поиска окном 7×7 в командных мм относительно опорного кадра')
    parser.add_argument('--datum-from', type=Path, help='area.json с плоскостью сравниваемого скана')
    parser.add_argument('--floor-zero', action='store_true',
                        help='уточнить отсчёт по полу вне области детали, если не задан --datum-from')
    parser.add_argument('--allow-floor-fallback', action='store_true',
                        help='сохранить базовую карту с исходной опорой, если пол оценить невозможно')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out должен быть новым каталогом")
    datum = None
    if args.datum_from is not None:
        try:
            datum = json.loads(args.datum_from.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.exit(1, f"--datum-from: не удалось прочитать {args.datum_from}: {error}\n")
        if not isinstance(datum, dict):
            parser.exit(1, "--datum-from: ожидается JSON-объект с опорной плоскостью\n")
    try:
        frames, meta = load_scan(args.folder)
        reconstruct(frames, meta, replay_args(parser, meta), args.out, datum_from=datum)
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == '__main__':
    main()
