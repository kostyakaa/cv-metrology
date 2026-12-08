"""Plot a 2.5D mesh directly from an existing cv-metrology area.npz / surfaces.npz.

No camera, stage, scan or height reconstruction is used.

Examples:
    python z/plot_3d_npz.py bench/area-robust-035/area.npz --show
    python z/plot_3d_npz.py bench/area-robust-035/area.npz --mode measured --show
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def knn_height_mask(height, confirmed, cell, k=6, factor=3.0):
    """Keep XYZ samples near the confirmed surface, using its typical neighbour distance."""
    finite = np.isfinite(height)
    anchors = confirmed & finite
    if k == 0 or anchors.sum() <= k:
        return finite

    def points(mask):
        y, x = np.nonzero(mask)
        return np.column_stack((x * cell, y * cell, height[mask]))

    confirmed_points = points(anchors)
    tree = cKDTree(confirmed_points)
    distances = tree.query(confirmed_points, k=k + 1)[0][:, 1:].mean(axis=1)
    threshold = factor * np.median(distances)
    kept = anchors.copy()
    kept[anchors] = distances <= threshold
    uncertain = finite & ~anchors
    if uncertain.any() and kept.sum() >= k:
        supported = cKDTree(points(kept)).query(points(uncertain), k=k)[0]
        kept[uncertain] = supported.mean(axis=1) <= threshold
    return kept


def local_height_outliers(height, confirmed, tolerance=.35):
    """Flag islands of one or two incompatible samples on a measured height grid."""
    finite = np.isfinite(height)
    anchors = confirmed & finite
    result = np.zeros_like(anchors)
    if anchors.sum() < 3:
        return result

    def normalized(mask):
        y, x = np.nonzero(mask)
        return np.column_stack((x / 2, y / 2, height[mask] / tolerance))

    points = normalized(anchors)
    tree = cKDTree(points)
    pairs = tree.query_pairs(1, p=np.inf, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(points), len(points)))
    _, component = connected_components(graph, directed=False)
    stable = np.bincount(component)[component] >= 3
    result[anchors] = ~stable
    if not stable.any():
        return np.zeros_like(anchors)

    # Keep samples consistent with a slope between confirmed neighbours.
    y, x = np.nonzero(result)
    surface = np.pad(np.where(anchors & ~result, height, np.nan), 1, constant_values=np.nan)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        before = surface[y + 1 - dy, x + 1 - dx]
        after = surface[y + 1 + dy, x + 1 + dx]
        consistent = np.abs((before + after) / 2 - height[y, x]) <= tolerance / 2
        result[y, x] &= ~consistent

    uncertain = finite & ~anchors
    if uncertain.any():
        supported = cKDTree(normalized(anchors & ~result))
        result[uncertain] = supported.query_ball_point(normalized(uncertain), 1, p=np.inf, return_length=True) < 2
    return result


def make_triangles(height, allowed, max_z_jump):
    """Mesh existing neighbouring XY grid samples, never interpolate missing pixels."""
    h, w = height.shape
    samples = allowed & np.isfinite(height)
    count = (samples[:-1, :-1].astype(np.uint8) + samples[:-1, 1:]
             + samples[1:, :-1] + samples[1:, 1:])
    y, x = np.nonzero(count >= 3)
    top_left = y * w + x
    corners = np.column_stack((top_left, top_left + 1, top_left + w, top_left + w + 1))
    across = corners[:, [[0, 2, 1], [1, 2, 3]]]
    down = corners[:, [[0, 2, 3], [0, 3, 1]]]
    flat = np.where(samples, height, np.nan).ravel()
    across_ok = samples.ravel()[across].all(axis=2)
    down_ok = samples.ravel()[down].all(axis=2)
    if max_z_jump is not None:
        across_ok &= np.ptp(flat[across], axis=2) <= max_z_jump
        down_ok &= np.ptp(flat[down], axis=2) <= max_z_jump
    z = flat[corners]
    across_count, down_count = across_ok.sum(axis=1), down_ok.sum(axis=1)
    use_down = (down_count > across_count) | (
        (down_count == across_count) & (np.abs(z[:, 0] - z[:, 3]) < np.abs(z[:, 1] - z[:, 2])))
    triangles = np.where(use_down[:, None, None], down, across)
    valid_faces = np.where(use_down[:, None], down_ok, across_ok)
    return triangles[valid_faces]


def render_views(height, valid, triangles, origin, cell, mode, exaggeration):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    y, x = np.nonzero(valid)
    z = height[valid]
    xy = origin + np.column_stack((x, y)) * cell
    points = np.column_stack((xy, z))
    limits = []
    for axis, values in enumerate(points.T):
        span = np.ptp(values)
        pad = max(cell * (.5 if axis == 2 else 1.5), span * .04)
        limits.append((values.min() - pad, values.max() + pad))
    span = np.ptp(limits, axis=1)
    lo, hi = z.min(), z.max()
    norm = Normalize(vmin=lo, vmax=hi if hi > lo else lo + cell)
    cmap = plt.get_cmap("viridis")

    ink, muted, grid = "#172b35", "#4b6471", "#dce6ea"
    fig = plt.figure(figsize=(11, 7.4), facecolor="#f6f9fa")
    layout = fig.add_gridspec(2, 3, height_ratios=(2.6, 1), width_ratios=(1, 1, .035),
                              left=.09, right=.92, bottom=.10, top=.86, hspace=.36, wspace=.44)
    ax = fig.add_subplot(layout[0, :2], projection="3d", proj_type="ortho")
    ax.set_facecolor(fig.get_facecolor())
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.set_major_locator(MaxNLocator(4 if axis is ax.zaxis else 5))
    ax.zaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.tick_params(pad=1, labelsize=8, colors=muted)
    ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2],
           xlabel="X, ком. мм", ylabel="Y, ком. мм", zlabel="Z, мм")
    ax.set_box_aspect((span[0], span[1], span[2] * exaggeration), zoom=1.65)
    ax.view_init(elev=31, azim=-71)
    ax.grid(False)
    if triangles.size:
        flat = np.full(height.size, -1, dtype=int)
        flat[np.flatnonzero(valid)] = np.arange(len(points))
        faces = points[flat[triangles]]
        ax.add_collection3d(Poly3DCollection(faces, facecolors=cmap(norm(faces[:, :, 2].mean(axis=1))),
                                            edgecolors="none", linewidths=0, clip_on=False))
        isolated = np.ones(len(points), dtype=bool)
        isolated[flat[triangles.ravel()]] = False
    else:
        isolated = np.ones(len(points), dtype=bool)
    if isolated.any():
        ax.scatter(*points[isolated].T, c=z[isolated], cmap=cmap, norm=norm, s=6,
                   linewidths=0, depthshade=False, clip_on=False)

    top = fig.add_subplot(layout[1, 0])
    profile = fig.add_subplot(layout[1, 1], sharex=top)
    for panel in (top, profile):
        panel.set_facecolor("white")
        panel.set_axisbelow(True)
        panel.grid(color=grid, linewidth=.6)
        panel.tick_params(labelsize=8, colors=muted)
        panel.set_xlim(limits[0])
        panel.xaxis.set_major_locator(MaxNLocator(6))
        panel.yaxis.set_major_locator(MaxNLocator(4))
        panel.set_xlabel("X, ком. мм", color=muted, fontsize=9)
        for spine in panel.spines.values():
            spine.set_color(grid)
    left, right, bottom, upper = x.min(), x.max() + 1, y.min(), y.max() + 1
    map_slice = np.s_[bottom:upper, left:right]
    top.imshow(np.ma.array(height[map_slice], mask=~valid[map_slice]), cmap=cmap, norm=norm,
               origin="lower", interpolation="nearest", aspect="auto",
               extent=(origin[0] + (left - .5) * cell, origin[0] + (right - .5) * cell,
                       origin[1] + (bottom - .5) * cell, origin[1] + (upper - .5) * cell))
    top.set_ylim(limits[1])
    top.set_ylabel("Y, ком. мм", color=muted, fontsize=9)
    top.set_title("Вид сверху", loc="left", color=ink, fontsize=11)
    profile.scatter(xy[:, 0], z, c=z, cmap=cmap, norm=norm, s=5, linewidths=0)
    profile.set_ylim(limits[2])
    profile.set_ylabel("Z, мм", color=muted, fontsize=9)
    profile.set_title("Профиль X–Z", loc="left", color=ink, fontsize=11)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_subplot(layout[0, 2]))
    bar.set_label("Z, мм", color=ink)
    bar.ax.tick_params(colors=muted, labelsize=9)

    labels = {"confirmed": "Подтверждённые измерения", "measured": "Все измерения", "model": "Рельеф по выбранной модели"}
    fig.text(.09, .944, labels[mode], color=ink, fontsize=20, fontweight="bold")
    details = f"{len(z):,} ячеек  ·  шаг XY {cell:g} ком. мм  ·  Z {lo:.2f}–{hi:.2f} мм".replace(",", " ")
    if exaggeration != 1:
        details += f"  ·  масштаб Z на 3D ×{exaggeration:g}"
    fig.text(.09, .902, details, color=muted, fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Show a 3D surface from an EXISTING NPZ height map, without re-computing heights.")
    parser.add_argument("npz", type=Path, help="Existing area.npz, surfaces.npz or scan directory containing area/area.npz")
    parser.add_argument("--show", action="store_true", help="Open interactive 3D window")
    parser.add_argument("--out", type=Path, help="PNG file (default: artifacts/<scan_folder>_<input>_<mode>_3d.png)")
    parser.add_argument("--mode", choices=("confirmed", "measured", "model"), default="confirmed",
                        help="confirmed: trusted samples only (default); measured: all measured samples, incl. conflicts; "
                             "model: model_mm if present, potentially inferred")
    parser.add_argument("--max-z-jump", type=float, default=3.0,
                        help="Do not join adjacent samples with vertical difference greater than N mm (default: 3); use 0 to disable")
    parser.add_argument("--z-exaggeration", type=float, default=1.0,
                        help="Vertical exaggeration for visualisation only (default: 1)")
    parser.add_argument("--knn-k", type=int, default=6,
                        help="XYZ neighbours for outlier filtering (default: 6; 0 disables filtering)")
    parser.add_argument("--local-filter", action="store_true", help="Hide locally isolated height samples")
    args = parser.parse_args()
    if args.z_exaggeration <= 0 or args.max_z_jump < 0:
        parser.error("--z-exaggeration must be positive and --max-z-jump non-negative")
    if args.knn_k != 0 and args.knn_k < 2:
        parser.error("--knn-k must be 0 or at least 2")
    if args.npz.is_dir():
        args.npz = args.npz / 'area' / 'area.npz'
    if not args.npz.is_file():
        parser.error(f"NPZ file not found: {args.npz}")

    with np.load(args.npz, allow_pickle=False) as d:
        if "xy_origin" not in d and "table_distance" in d and "K" in d:
            parser.error(f"Это карта опорного кадра. Для 3D по области укажите "
                         f'"{args.npz.parent / "area" / "area.npz"}".')
        for field in ("height_mm", "xy_origin", "cell_mm"):
            if field not in d:
                parser.error(f"{args.npz} is missing required field {field!r}")
        raw_height = np.asarray(d["height_mm"], dtype=np.float64)
        origin = np.asarray(d["xy_origin"], dtype=np.float64).reshape(-1)
        cell = float(d["cell_mm"])
        if args.mode == "model" and "model_mm" in d:
            height = np.asarray(d["model_mm"], dtype=np.float64)
        else:
            height = raw_height
        if "confirmed" in d:
            confirmed = np.asarray(d["confirmed"], dtype=bool)
        else:
            confirmed = np.isfinite(raw_height)
        ambiguous = d.get("ambiguous_floor", np.zeros_like(confirmed))
        filled = d.get("filled", np.zeros_like(confirmed))

    if height.ndim != 2 or height.shape != raw_height.shape or confirmed.shape != height.shape:
        parser.error("Height and confirmed grids must be 2D and have the same shape")
    if len(origin) != 2 or not np.all(np.isfinite(origin)) or not np.isfinite(cell) or cell <= 0:
        parser.error("Invalid xy_origin or cell_mm")
    valid = np.isfinite(height)
    if args.mode == "confirmed":
        valid &= confirmed
    knn = knn_height_mask(raw_height, confirmed, cell, k=args.knn_k)
    if args.local_filter:
        knn |= ambiguous
    rejected = valid & np.isfinite(raw_height) & ~knn
    valid &= ~rejected
    if args.local_filter:
        local = local_height_outliers(raw_height, confirmed) & ~(ambiguous | filled) & valid
        valid &= ~local
    if not valid.any():
        parser.error("No valid samples to display")
    triangles = make_triangles(height, valid, args.max_z_jump or None)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = render_views(height, valid, triangles, origin, cell, args.mode, args.z_exaggeration)
    out = args.out or (Path("artifacts") / f"{args.npz.parent.name}_{args.npz.stem}_{args.mode}_3d.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"NPZ: {args.npz}")
    print(f"Режим: {args.mode}; исходных ячеек: {height.size}; показано точек: {valid.sum()}; треугольников: {len(triangles)}")
    print(f"kNN: исключено подтверждённых {np.count_nonzero(rejected & confirmed)}, "
          f"спорных или одиночных {np.count_nonzero(rejected & ~confirmed)}")
    if args.local_filter:
        print(f"Локальный фильтр: скрыто подтверждённых {np.count_nonzero(local & confirmed)}, "
              f"спорных или одиночных {np.count_nonzero(local & ~confirmed)}")
    print(f"Картинка: {out}")
    print("Высоты не пересчитывались. Пропуски не заполнялись.")
    if args.show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()
