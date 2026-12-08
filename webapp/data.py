"""Read-only archive presentation, with exact source values and bounded file access."""
import csv
import io
import json
import math
import os
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from . import ROOT
from common.registration import navigation_quality
from scan_plane import load_mosaic, mosaic_selection
from z.part_mask import object_mask
from z.plot_3d_npz import knn_height_mask, local_height_outliers

DATA_ROOTS = {'scans', 'mosaics', 'calib', 'bench', 'artifacts'}
ARCHIVE_ROOTS = ('mosaics', 'scans', 'bench', 'artifacts')
NON_AREA_MARKERS = {'mosaic.json': 'mosaic', 'scan.json': 'scan', 'focus.json': 'focus',
                    'replay.json': 'analysis'}
AREA_FIELDS = {'height_mm.npy', 'confirmed.npy', 'xy_origin.npy', 'cell_mm.npy'}


def archive_directory(name):
    return not name.startswith('.') and name not in {'__pycache__', 'node_modules'}


def is_height_archive(path):
    if path.suffix.lower() != '.npz' or not path.is_file():
        return False
    try:
        with ZipFile(path) as arrays:
            return AREA_FIELDS.issubset(arrays.namelist())
    except (OSError, BadZipFile):
        return False


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def resolve(name, root=None):
    root = ROOT if root is None else root
    requested = Path(name)
    if not name or requested.is_absolute() or requested.drive or '\\' in name or '..' in requested.parts:
        raise ValueError('Неверный путь результата')
    path = (root / name).resolve()
    try:
        rel = path.relative_to(root.resolve())
    except ValueError:
        raise ValueError('Путь вне проекта') from None
    if not rel.parts or (rel.parts[0] not in DATA_ROOTS and (
            not all(map(archive_directory, rel.parts[:-1])) or not is_height_archive(path))):
        raise ValueError('Путь вне каталогов измерений')
    if not path.exists():
        raise FileNotFoundError(name)
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def area_metadata(path):
    report = path.parent / 'area.json'
    if report.is_file() and report.resolve().parent == path.parent.resolve():
        return read_json(report)
    return {}


def catalog():
    items = []
    root = ROOT.resolve()
    for folder, directories, filenames in os.walk(root):
        base = Path(folder)
        directories[:] = [name for name in directories if archive_directory(name)
                          and (base / name).resolve().is_relative_to(root)]
        top = next(iter(base.relative_to(root).parts), None)
        for name in filenames:
            path = base / name
            if path.suffix.lower() == '.npz':
                if not path.resolve().is_relative_to(root) or not is_height_archive(path):
                    continue
                identifier = relative(path)
                try:
                    stats = path.stat()
                except FileNotFoundError:
                    continue
                items.append(dict(id=identifier, kind='area', label=identifier,
                                  added_at=getattr(stats, 'st_birthtime', stats.st_mtime)))
            elif top in ARCHIVE_ROOTS and name in NON_AREA_MARKERS and path.resolve().is_relative_to(root):
                identifier = relative(base)
                items.append(dict(id=identifier, kind=NON_AREA_MARKERS[name], label=identifier))
    items.sort(key=lambda item: item['id'], reverse=True)
    root_order = {name: index for index, name in enumerate(ARCHIVE_ROOTS)}
    items.sort(key=lambda item: root_order.get(item['id'].split('/', 1)[0], len(root_order)))
    return items


def mosaic_data(folder):
    folder, meta = load_mosaic(folder)
    valid = cv2.imread(str(folder / 'coverage.png'), 0)
    if valid is None:
        raise ValueError('Не читается покрытие мозаики')
    owners, field = None, None
    reg = meta.get('registration') or {}
    if reg:
        tile_path = (folder / meta['tile_index']).resolve()
        if not tile_path.is_relative_to(folder.resolve()):
            raise ValueError('Карта исходников вне сеанса')
        owners = cv2.imread(str(tile_path), cv2.IMREAD_UNCHANGED)
        if (owners is None or owners.dtype != np.uint16 or owners.shape != valid.shape
                or np.any((owners > 0) != (valid > 0)) or owners.max() > len(meta['records'])):
            raise ValueError('Повреждена карта исходных кадров мозаики')
    grid = reg.get('scale_grid')
    if grid:
        field = np.asarray(grid['values'], np.float32)
    return meta, valid, owners, field


def select_mosaic(folder, u, v):
    meta, valid, owners, field = mosaic_data(folder)
    point = mosaic_selection(meta, valid, owners, field, int(u), int(v))
    if point is None:
        raise ValueError('Точка вне снятой области')
    return point


def measure_mosaic(folder, first, second):
    """Planar ruler in the displayed mosaic frame, never a motion command.

    Owner offsets/local scale belong to inverse camera navigation, not to the
    already rectified plane on which the operator places the ruler.
    """
    meta, valid, owners, field = mosaic_data(folder)
    points = [mosaic_selection(meta, valid, owners, field, *p)
              for p in (first, second)]
    if any(p is None for p in points):
        raise ValueError('Обе точки линейки должны находиться в снятой области')
    delta = points[1][0] - points[0][0]
    return clean(dict(first=dict(xy=points[0][0], pixel=first),
                      second=dict(xy=points[1][0], pixel=second),
                      dx_mm=delta[0], dy_mm=delta[1],
                      distance_mm=float(np.linalg.norm(delta)),
                      pixel_mm=1 / meta['ppm'], frame='mosaic_plane'))


def area_arrays(path):
    with np.load(path, allow_pickle=False) as src:
        height = src['height_mm'].copy()
        confirmed = src['confirmed'].astype(bool) & np.isfinite(height)
        filled = src.get('filled', np.zeros_like(confirmed)).astype(bool)
        model = src.get('model_mm', height).copy()
        votes = src.get('votes', confirmed.astype(np.uint16)).copy()
        spread = src.get('spread_mm', np.full_like(height, np.nan)).copy()
        origin = src['xy_origin'].copy()
        pitch = float(src['cell_mm'])
        ambiguous = src['ambiguous_floor'].astype(bool) if 'ambiguous_floor' in src else None
    if height.ndim != 2 or min(height.shape) == 0 or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError('Неверная сетка карты высот')
    if ambiguous is not None and ambiguous.shape != height.shape:
        raise ValueError('Неверная сетка неоднозначной границы пола')
    return dict(height=height, confirmed=confirmed, filled=filled, model=model, votes=votes,
                spread=spread, origin=origin, pitch=pitch, ambiguous_floor=ambiguous)


def area_point(path, x, y):
    a = area_arrays(path)
    h, w = a['height'].shape
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError('Точка вне карты')
    state = ('confirmed' if a['confirmed'][y, x] else 'filled' if a['filled'][y, x]
             else 'conflict' if a['votes'][y, x] >= 2 else 'single' if a['votes'][y, x] == 1 else 'unknown')
    return clean(dict(xy=(a['origin'] + np.array([x, y]) * a['pitch']), height=a['height'][y, x],
                      model=a['model'][y, x] if a['filled'][y, x] else None, state=state,
                      votes=a['votes'][y, x], spread=a['spread'][y, x], pixel=[x, y]))


def describe(identifier, kind):
    p = resolve(identifier)
    if kind == 'mosaic':
        m, valid, _, _ = mosaic_data(p)
        reg = m.get('registration') or {}
        return clean(dict(kind=kind, id=identifier, image=relative(p / 'mosaic.png'),
                         width=valid.shape[1], height=valid.shape[0], records=len(m['records']),
                         complete=m.get('complete'), coverage=m.get('coverage_fraction'), ppm=m['ppm'],
                         origin=np.min(m['polygon'], axis=0), quality=navigation_quality(m),
                         validation=reg.get('validation', {}), closure=m.get('closure_command_mm'),
                         return_to_start=m.get('return_to_start_mm'), stop_reason=m.get('stop_reason'),
                         correction_applied=reg.get('correction_applied'),
                         trajectory=[r['position'] for r in m['records']],
                         report=relative(p / 'mosaic.json')))
    if kind == 'area':
        a = area_arrays(p)
        z = a['height'][a['confirmed']]
        meta = area_metadata(p)
        return clean(dict(kind=kind, id=identifier, width=a['height'].shape[1], height=a['height'].shape[0],
                         pitch=a['pitch'], origin=a['origin'], meta=meta,
                         minimum=z.min() if z.size else None, maximum=z.max() if z.size else None,
                         confirmed=int(a['confirmed'].sum()), cells=a['height'].size,
                         filled=int(a['filled'].sum()), observed=int((a['votes'] > 0).sum()),
                         conflict=int(((a['votes'] >= 2) & ~a['confirmed']).sum())))
    if kind == 'scan':
        meta = read_json(p / 'scan.json')
        result = read_json(p / 'result.json') if (p / 'result.json').exists() else {}
        image = p / 'heights.png'
        if not image.exists():
            image = p / f"frame_{meta['ref_index']:02d}.png"
        return clean(dict(kind=kind, id=identifier, meta=meta, result=result,
                         image=relative(image), report=relative(p / 'scan.json')))
    if kind == 'analysis':
        return clean(dict(kind=kind, id=identifier, result=read_json(p / 'result.json'),
                          meta=read_json(p / 'replay.json'), image=relative(p / 'heights.png'),
                          report=relative(p / 'result.json')))
    if kind == 'focus':
        return dict(kind=kind, id=identifier, meta=clean(read_json(p / 'focus.json')))
    raise ValueError('Неизвестный вид результата')


def grid_payload(path, part_only=False):
    a = area_arrays(path)
    if part_only:
        meta = area_metadata(path)
        measured = a['height']
        part, ambiguous, info = object_mask(measured, a['confirmed'], a['origin'], a['pitch'], meta,
                                            saved_ambiguous=a['ambiguous_floor'])
        heights = np.where(part, measured, np.nan)
        z = measured[part]
        limits = [z.min(), z.max()] if z.size else [None, None]
        yy, xx = np.nonzero(part)
        bounds = [xx.min(), xx.max(), yy.min(), yy.max()] if z.size else None
        payload = dict(z=heights, state=np.where(part, 4, 0), limits_3d=limits,
                       origin=a['origin'], pitch=a['pitch'], bounds=bounds, part=info)
        if ambiguous.any():
            payload['ambiguous_floor'] = ambiguous
        return clean(payload)
    # Display full grid, never mix filled/uncertain samples with measured samples.
    state = np.zeros(a['height'].shape, np.uint8)
    state[a['votes'] == 1] = 1
    state[(a['votes'] >= 2) & ~a['confirmed']] = 2
    state[a['filled']] = 3
    state[a['confirmed']] = 4
    ambiguous = None
    if a['ambiguous_floor'] is not None:
        ambiguous = a['ambiguous_floor'] & a['confirmed']
    kept = knn_height_mask(a['height'], a['confirmed'], a['pitch'])
    local_outliers = local_height_outliers(a['height'], a['confirmed'])
    if ambiguous is not None:
        kept |= ambiguous
        local_outliers &= ~ambiguous
    state_3d = np.where(kept | (state == 3), state, 0)
    local_outliers &= ~a['filled']

    def limits(mask):
        z = a['height'][a['confirmed'] & mask]
        return [z.min(), z.max()] if z.size else [None, None]

    payload = dict(z=a['height'], model=a['model'], state=state, state_3d=state_3d,
                   local_outliers=np.flatnonzero(local_outliers),
                   limits_3d=limits(kept), limits_3d_local=limits(~local_outliers),
                   limits_3d_combined=limits(kept & ~local_outliers), origin=a['origin'], pitch=a['pitch'])
    if ambiguous is not None and ambiguous.any():
        payload['ambiguous_floor'] = ambiguous
    return clean(payload)


def area_csv(path):
    a = area_arrays(path)
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(['x_command_mm', 'y_command_mm', 'measured_height_mm', 'confirmed', 'votes', 'spread_mm', 'filled', 'model_mm'])
    for y, x in np.ndindex(a['height'].shape):
        writer.writerow(clean([*(a['origin'] + np.array([x, y]) * a['pitch']), a['height'][y, x],
                               bool(a['confirmed'][y, x]), a['votes'][y, x], a['spread'][y, x],
                               bool(a['filled'][y, x]), a['model'][y, x] if a['filled'][y, x] else None]))
    return output.getvalue()
